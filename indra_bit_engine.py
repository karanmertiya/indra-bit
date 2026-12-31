"""Row-tiered INT4/FP16 linear layers with an optional fused CUDA decoder."""
import argparse
import json
import platform
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def pack_int4(w, group_size=128):
    """Pack eight unsigned nibbles per int32, with FP16 scale and offset."""
    if w.ndim != 2 or group_size <= 0 or group_size % 8 or w.shape[1] % group_size:
        raise ValueError("Expected a matrix with columns divisible by a group size divisible by 8")
    if not torch.isfinite(w).all():
        raise ValueError("Weights must be finite")
    rows, cols = w.shape
    groups = w.float().reshape(rows, cols // group_size, group_size)
    lo = groups.amin(-1, keepdim=True)
    hi = groups.amax(-1, keepdim=True)
    scale = ((hi - lo) / 15).clamp_min(1e-5)
    q = ((groups - lo) / scale).round().clamp(0, 15).to(torch.int32)
    shifts = torch.arange(0, 32, 4, device=w.device, dtype=torch.int32)
    packed = (q.reshape(rows, cols // 8, 8) << shifts).sum(-1).to(torch.int32)
    scales = scale.squeeze(-1).half().contiguous()
    offsets = lo.squeeze(-1).half().contiguous()
    if not torch.isfinite(scales).all() or not torch.isfinite(offsets).all():
        raise ValueError("Quantization metadata overflows FP16")
    return packed.contiguous(), scales, offsets


def unpack_int4(packed, scales, offsets, group_size=128, dtype=torch.float32):
    shifts = torch.arange(0, 32, 4, device=packed.device, dtype=torch.int32)
    q = ((packed.unsqueeze(-1) >> shifts) & 15).reshape(packed.shape[0], -1, group_size)
    return (q.float() * scales.float().unsqueeze(-1) + offsets.float().unsqueeze(-1)).reshape(
        packed.shape[0], -1).to(dtype)


def row_scores(weight, reconstructed, calibration=None, chunk_rows=256):
    """Rank rows by weight MAE or output error on calibration inputs."""
    if calibration is None:
        return (weight.float() - reconstructed).abs().mean(1)
    if calibration.ndim != 2 or calibration.shape[1] != weight.shape[1] or not calibration.shape[0]:
        raise ValueError("Calibration must have shape [tokens, input features]")
    if not torch.isfinite(calibration).all():
        raise ValueError("Calibration must be finite")
    x = calibration.to(device=weight.device, dtype=torch.float32)
    scores = []
    for start in range(0, weight.shape[0], chunk_rows):
        delta = weight[start:start+chunk_rows].float() - reconstructed[start:start+chunk_rows]
        scores.append((delta @ x.T).square().mean(1))
    return torch.cat(scores)


class TieredLinear(nn.Module):
    def __init__(self, weight, fp16_fraction=0.05, group_size=128, bias=None, fused=False,
                 calibration=None, mixed_fused=True):
        super().__init__()
        if not 0 <= fp16_fraction <= 1:
            raise ValueError("fp16_fraction must be between 0 and 1")
        if weight.ndim != 2 or min(weight.shape) == 0:
            raise ValueError("Expected a nonempty matrix")
        self.out_features, self.in_features = weight.shape
        self.group_size, self.fused, self.mixed_fused = group_size, fused, mixed_fused
        packed, scales, offsets = pack_int4(weight.detach(), group_size)
        reconstructed = unpack_int4(packed, scales, offsets, group_size)
        error = row_scores(weight.detach(), reconstructed, calibration)
        order = torch.argsort(error, descending=True, stable=True)
        n = int(round(self.out_features * fp16_fraction))
        high, low = order[:n], order[n:]
        self.register_buffer("fp16_idx", high.contiguous())
        self.register_buffer("int4_idx", low.contiguous())
        self.register_buffer("weight_fp16", weight.detach()[high].half().contiguous())
        self.register_buffer("packed", packed[low].contiguous())
        self.register_buffer("scales", scales[low].contiguous())
        self.register_buffer("offsets", offsets[low].contiguous())
        self.register_buffer("bias", None if bias is None else bias.detach().clone())

    def storage_bytes(self):
        return sum(t.numel() * t.element_size() for t in self.buffers())

    def forward(self, x):
        flat = x.reshape(-1, self.in_features)
        use_fused = (self.fused and x.is_cuda and x.dtype == torch.float16
                     and flat.shape[0] == 1 and self.packed.shape[0] > 0
                     and self.in_features * 2 <= 48 * 1024)
        if use_fused:
            if self.mixed_fused:
                from cuda_mixed import load_mixed_kernel
                out = load_mixed_kernel().gemv_mixed(
                    self.packed, self.scales, self.offsets, self.weight_fp16,
                    self.int4_idx, self.fp16_idx, flat[0].contiguous(),
                    self.in_features, self.group_size).reshape(1, -1)
            else:
                from cuda_kernel import load_kernel
                low = load_kernel().gemv_int4(self.packed, self.scales, self.offsets,
                    flat[0].contiguous(), self.in_features, self.packed.shape[0], self.group_size)
                out = torch.empty((1, self.out_features), device=x.device, dtype=x.dtype)
                out[:, self.int4_idx] = low
                if self.fp16_idx.numel():
                    out[:, self.fp16_idx] = F.linear(flat, self.weight_fp16.to(x.dtype))
        else:
            weight = torch.empty((self.out_features, self.in_features), device=x.device, dtype=x.dtype)
            if self.int4_idx.numel():
                weight[self.int4_idx] = unpack_int4(
                    self.packed, self.scales, self.offsets, self.group_size, x.dtype)
            if self.fp16_idx.numel():
                weight[self.fp16_idx] = self.weight_fp16.to(x.dtype)
            out = F.linear(flat, weight)
        if self.bias is not None:
            out = out + self.bias.to(x.dtype)
        return out.reshape(*x.shape[:-1], self.out_features)


def benchmark(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    w = torch.randn(args.rows, args.cols, device=device, dtype=torch.float16)
    x = torch.randn(1, args.cols, device=device, dtype=torch.float16)
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    def latency(fn):
        for _ in range(3):
            fn()
        sync()
        start = time.perf_counter()
        for _ in range(args.iterations):
            fn()
        sync()
        return (time.perf_counter() - start) * 1000 / args.iterations
    with torch.inference_mode():
        ref = F.linear(x, w)
        baseline_ms = latency(lambda: F.linear(x, w))
        results = []
        for fraction in args.tiers:
            layer = TieredLinear(w, fraction, args.group_size, fused=args.fused)
            out = layer(x)
            results.append({
                "requested_fp16_fraction": fraction,
                "actual_fp16_fraction": layer.fp16_idx.numel() / args.rows,
                "stored_bytes": layer.storage_bytes(),
                "bits_per_weight_including_indices": layer.storage_bytes() * 8 / w.numel(),
                "relative_output_l2": ((out.float()-ref.float()).norm() / ref.float().norm().clamp_min(1e-12)).item(),
                "latency_ms": latency(lambda: layer(x)),
            })
    return {"experiment": "synthetic single linear decode", "seed": args.seed,
        "shape": [args.rows, args.cols], "group_size": args.group_size, "device": str(device),
        "torch_version": torch.__version__, "platform": platform.platform(),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "threads": torch.get_num_threads(), "fused_requested": args.fused,
        "fp16_baseline_bytes": w.numel() * w.element_size(),
        "fp16_baseline_ms": baseline_ms, "results": results}


def markdown_table(report):
    lines = ["# Synthetic linear benchmark", "",
             f"Shape {report['shape']}, group size {report['group_size']}, device {report['device']}, seed {report['seed']}.",
             "", "| FP16 rows | Stored bits/weight | Relative output L2 | Latency (ms) |",
             "|---:|---:|---:|---:|",
             f"| FP16 baseline | 16.00 | 0 | {report['fp16_baseline_ms']:.4f} |"]
    for row in report["results"]:
        lines.append(f"| {row['actual_fp16_fraction']:.2%} | "
                     f"{row['bits_per_weight_including_indices']:.4f} | "
                     f"{row['relative_output_l2']:.6f} | {row['latency_ms']:.4f} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rows", type=int, default=512)
    parser.add_argument("--cols", type=int, default=512)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--tiers", type=float, nargs="+", default=[0, .01, .05, .1])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--fused", action="store_true", help="Use CUDA JIT for eligible single-token inputs")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--table", type=Path, help="Write a Markdown results table")
    args = parser.parse_args()
    if min(args.iterations, args.rows, args.cols, args.threads) < 1:
        parser.error("rows, cols and iterations must be positive")
    torch.set_num_threads(args.threads)
    report = benchmark(args)
    result = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    if args.table:
        args.table.write_text(markdown_table(report), encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
