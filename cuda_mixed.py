"""Single-launch mixed INT4/FP16 GEMV for one FP16 input vector."""
from functools import lru_cache

CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>

__global__ void mixed_gemv(
    const uint32_t* packed, const half* scales, const half* offsets,
    const half* high, const int64_t* low_idx, const int64_t* high_idx,
    const half* x, half* y, int cols, int nlow, int nhigh, int group) {
    extern __shared__ half sx[];
    for (int i = threadIdx.x; i < cols; i += blockDim.x) sx[i] = x[i];
    __syncthreads();
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (row >= nlow + nhigh) return;
    float acc = 0.f;
    if (row < nlow) {
        for (int u = lane; u < cols / 8; u += 32) {
            int col = u * 8;
            int g = row * (cols / group) + col / group;
            float scale = __half2float(scales[g]);
            float offset = offsets ? __half2float(offsets[g]) : -8.f * scale;
            uint32_t p = packed[row * (cols / 8) + u];
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                acc += (((p >> (4*k)) & 15) * scale + offset) * __half2float(sx[col+k]);
        }
    } else {
        int h = row - nlow;
        for (int col = lane; col < cols; col += 32)
            acc += __half2float(high[h * cols + col]) * __half2float(sx[col]);
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) acc += __shfl_down_sync(0xffffffff, acc, d);
    if (lane == 0) y[row < nlow ? low_idx[row] : high_idx[row-nlow]] = __float2half(acc);
}

torch::Tensor gemv_mixed(torch::Tensor p, torch::Tensor s, torch::Tensor z,
    torch::Tensor h, torch::Tensor li, torch::Tensor hi, torch::Tensor x,
    int64_t cols, int64_t group) {
    c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty({li.numel() + hi.numel()}, x.options());
    int rows = li.numel() + hi.numel();
    auto stream = c10::cuda::getCurrentCUDAStream();
    mixed_gemv<<<(rows + 7)/8, 256, cols*sizeof(half), stream.stream()>>>(
        (const uint32_t*)p.data_ptr<int32_t>(), (const half*)s.data_ptr<at::Half>(),
        z.numel() ? (const half*)z.data_ptr<at::Half>() : nullptr, (const half*)h.data_ptr<at::Half>(),
        li.data_ptr<int64_t>(), hi.data_ptr<int64_t>(), (const half*)x.data_ptr<at::Half>(),
        (half*)y.data_ptr<at::Half>(), cols, li.numel(), hi.numel(), group);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
'''


@lru_cache(maxsize=1)
def load_mixed_kernel():
    from torch.utils.cpp_extension import load_inline
    declaration = ('#include <torch/extension.h>\n'
                   'torch::Tensor gemv_mixed(torch::Tensor, torch::Tensor, torch::Tensor, '
                   'torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t);')
    return load_inline(name='indra_bit_mixed_v3', cpp_sources=declaration,
                       cuda_sources=CUDA_SOURCE, functions=['gemv_mixed'],
                       extra_cuda_cflags=['-O3'], verbose=False)
