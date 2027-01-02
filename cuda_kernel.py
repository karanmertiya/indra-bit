"""Lazy JIT compilation of the fused INT4 GEMV kernel."""
from functools import lru_cache

CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>

// One warp per output row. Each INT4 weight is reused across the small batch.
__global__ __launch_bounds__(256, 4)
void int4_gemv_kernel(
    const uint32_t* __restrict__ w_u32,   // [out_rows, in_f/8]
    const half*     __restrict__ scales,   // [out_rows, n_groups]
    const half*     __restrict__ zeros,    // [out_rows, n_groups]
    const half*     __restrict__ X,        // [batch, in_f]
    half*           __restrict__ Y,        // [batch, out_rows]
    int batch, int in_f, int out_rows, int gs)
{
    extern __shared__ half sX[];
    for (int i = threadIdx.x; i < batch * in_f; i += blockDim.x)
        sX[i] = __ldg(&X[i]);
    __syncthreads();

    int row  = (blockIdx.x * 256 + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= out_rows) return;

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    int u32pr = in_f >> 3;
    int ng    = in_f / gs;
    for (int u = lane; u < u32pr; u += 32) {
        int c0  = u << 3;
        float sc = __half2float(__ldg(&scales[row * ng + c0/gs]));
        float zp = zeros ? __half2float(__ldg(&zeros[row * ng + c0/gs])) : -8.f * sc;
        uint32_t p = __ldg(&w_u32[row * u32pr + u]);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            float w = (float)((p >> (k*4)) & 0xF) * sc + zp;
            #pragma unroll
            for (int b = 0; b < batch; b++)
                acc[b] += w * __half2float(sX[b*in_f + c0+k]);
        }
    }
    #pragma unroll
    for (int b = 0; b < batch; b++) {
        float sum = acc[b];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, off);
        if (lane == 0) Y[b*out_rows + row] = __float2half(sum);
    }
}

torch::Tensor gemv_int4(torch::Tensor wu, torch::Tensor sc, torch::Tensor zp,
                         torch::Tensor X,  int in_f, int out_rows, int gs)
{
    c10::cuda::CUDAGuard guard(X.device());
    TORCH_CHECK(X.dim() == 2 && X.is_contiguous(), "X must be contiguous [batch, in_f]");
    int batch = X.size(0);
    TORCH_CHECK(batch >= 1 && batch <= 4, "batch must be between 1 and 4");
    auto Y   = torch::empty({batch, out_rows}, X.options());
    int  blk = (out_rows * 32 + 255) / 256;
    auto s   = c10::cuda::getCurrentCUDAStream();
    int4_gemv_kernel<<<blk, 256, batch*in_f*sizeof(half), s.stream()>>>(
        (const uint32_t*)wu.data_ptr<int32_t>(),
        (const half*)sc.data_ptr<at::Half>(),
        zp.numel() ? (const half*)zp.data_ptr<at::Half>() : nullptr,
        (const half*)X.data_ptr<at::Half>(),
        (half*)Y.data_ptr<at::Half>(),
        batch, in_f, out_rows, gs);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return Y;
}
'''

@lru_cache(maxsize=1)
def load_kernel():
    from torch.utils.cpp_extension import load_inline
    cpp = '#include <torch/extension.h>\ntorch::Tensor gemv_int4(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int, int, int);'
    return load_inline(name='indra_bit_gemv_v3', cpp_sources=cpp, cuda_sources=CUDA_SOURCE, functions=['gemv_int4'], extra_cuda_cflags=['-O3'], verbose=False)
