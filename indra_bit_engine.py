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
    if not offsets.numel():
        offsets = -8 * scales.float()
    return (q.float() * scales.float().unsqueeze(-1) + offsets.float().unsqueeze(-1)).reshape(
        packed.shape[0], -1).to(dtype)


def pack_symmetric_int4(w, group_size=128):
    """Pack signed four-bit groups with an implicit zero point of eight."""
    if w.ndim != 2 or group_size <= 0 or group_size % 8 or w.shape[1] % group_size:
        raise ValueError("Expected a matrix with columns divisible by a group size divisible by 8")
    if not torch.isfinite(w).all():
        raise ValueError("Weights must be finite")
    rows, cols = w.shape
    groups = w.float().reshape(rows, cols // group_size, group_size)
    scales = (groups.abs().amax(-1) / 7).clamp_min(1e-5).half()
    if not torch.isfinite(scales).all():
        raise ValueError("Quantization metadata overflows FP16")
    q = (groups / scales.float().unsqueeze(-1)).round().add(8).clamp(0, 15).to(torch.int32)
    shifts = torch.arange(0, 32, 4, device=w.device, dtype=torch.int32)
    packed = (q.reshape(rows, cols//8, 8) << shifts).sum(-1).to(torch.int32)
    return packed.contiguous(), scales.contiguous(), scales.new_empty((rows, 0))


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


@torch.no_grad()
def pack_calibrated_feedback(weight, calibration, group_size=128, damping=0.01, symmetric=False):
    """Fit group scales to activation energy and carry residuals into the next group.

    Select the original min/max encoding per row when it has lower calibration
    output error. The resulting format is identical to pack_int4.
    """
    baseline = (pack_symmetric_int4 if symmetric else pack_int4)(weight, group_size)
    if (calibration is None or calibration.ndim != 2 or not calibration.shape[0]
            or calibration.shape[1] != weight.shape[1] or not torch.isfinite(calibration).all()):
        raise ValueError("A finite, nonempty calibration matrix matching the input is required")
    if not 0 < damping <= 1:
        raise ValueError("damping must be in (0, 1]")
    w = weight.detach().float()
    x = calibration.to(device=w.device, dtype=torch.float32)
    rows, cols = w.shape
    packed = torch.empty_like(baseline[0])
    scales, offsets = torch.empty_like(baseline[1]), torch.empty_like(baseline[2])
    correction = None
    shifts = torch.arange(0, 32, 4, device=w.device, dtype=torch.int32)
    eye = torch.eye(x.shape[0], device=w.device)
    for start in range(0, cols, group_size):
        group = w[:, start:start+group_size]
        if correction is not None:
            group = group + correction
        xg = x[:, start:start+group_size]
        importance = xg.square().mean(0).clamp_min(1e-8)
        lo, hi = group.amin(1, keepdim=True), group.amax(1, keepdim=True)
        absmean = group.abs().mean(1, keepdim=True)
        best_error = torch.full((rows, 1), float('inf'), device=w.device)
        best_q, best_s, best_o = None, None, None
        # Include min/max and symmetric scales centered on the mean absolute weight.
        if symmetric:
            base_scale = (group.abs().amax(1, keepdim=True)/7).clamp_min(1e-5)
            candidates = [(base_scale, -8 * base_scale)]
        else:
            candidates = [(((hi-lo)/15).clamp_min(1e-5), lo)]
        for multiplier in (1.8, 2.2, 2.6, 3.0):
            scale = (absmean * multiplier / 7).clamp_min(1e-5)
            candidates.append((scale, -8 * scale))
        for scale, offset in candidates:
            scale, offset = scale.half().float(), offset.half().float()
            q = ((group-offset)/scale).round().clamp(0, 15)
            recon = q * scale + offset
            error = ((group-recon).square() * importance).sum(1, keepdim=True)
            better = error < best_error
            if best_q is None:
                best_q, best_s, best_o = q, scale, offset
            else:
                best_q = torch.where(better, q, best_q)
                best_s = torch.where(better, scale, best_s)
                best_o = torch.where(better, offset, best_o)
            best_error = torch.minimum(best_error, error)
        g = start // group_size
        words = (best_q.to(torch.int32).reshape(rows, group_size//8, 8) << shifts).sum(-1)
        packed[:, start//8:(start+group_size)//8] = words.to(torch.int32)
        scales[:, g] = best_s[:, 0].half()
        if not symmetric:
            offsets[:, g] = best_o[:, 0].half()
        correction = None
        if start + group_size < cols:
            xn = x[:, start+group_size:start+2*group_size]
            gram = xn @ xn.T
            ridge = damping * gram.diagonal().mean().clamp_min(1e-8)
            projection = torch.linalg.solve(gram + ridge * eye, xn)
            residual = (group - (best_q * best_s + best_o)) @ xg.T
            correction = residual @ projection
    candidate = (packed, scales, offsets)
    # Compare actual stored encodings using the full calibration inputs.
    old_error = row_scores(w, unpack_int4(*baseline, group_size), x)
    new_error = row_scores(w, unpack_int4(*candidate, group_size), x)
    use_new = new_error < old_error
    return tuple(torch.where(use_new[:, None], new, old)
                 for new, old in zip(candidate, baseline))


@torch.no_grad()
def refit_symmetric_scales(weight, packed, scales, calibration, group_size, damping=0.1,
                           chunk_rows=128):
    """Refit existing group scales by damped output-space least squares.

    Quantized codes stay fixed. Rows whose stored FP16 scales do not improve
    calibration output error retain their original scales.
    """
    if calibration is None or calibration.ndim != 2 or calibration.shape[0] == 0:
        raise ValueError("Nonempty calibration inputs are required")
    if calibration.shape[1] != weight.shape[1] or not 0 < damping <= 1:
        raise ValueError("Invalid calibration width or damping")
    x = calibration.to(device=weight.device, dtype=torch.float32)
    if not torch.isfinite(x).all():
        raise ValueError("Calibration must be finite")
    rows, cols = weight.shape
    groups = cols // group_size
    xg = x.reshape(-1, groups, group_size)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=weight.device)
    eye = torch.eye(groups, device=weight.device)
    result = scales.clone()
    for start in range(0, rows, chunk_rows):
        sl = slice(start, min(start + chunk_rows, rows))
        codes = (((packed[sl].unsqueeze(-1) >> shifts) & 15).float() - 8).reshape(-1, groups, group_size)
        old = scales[sl].float()
        # Each column is one group's contribution at its original scale.
        contributions = torch.einsum('rgk,ngk->rng', codes * old.unsqueeze(-1), xg)
        target = weight[sl].float() @ x.T
        residual = target - contributions.sum(-1)
        a = contributions.transpose(1, 2)
        gram = a @ contributions
        ridge = damping * gram.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
        delta = torch.linalg.solve(gram + ridge[:, None, None] * eye,
                                   (a @ residual.unsqueeze(-1))).squeeze(-1)
        fitted = (old * (1 + delta.clamp(-0.5, 0.5))).half()
        ratio = fitted.float() / old
        new_error = (target - (contributions * ratio[:, None, :]).sum(-1)).square().sum(-1)
        old_error = residual.square().sum(-1)
        use = torch.isfinite(fitted).all(-1) & (new_error < old_error)
        result[sl] = torch.where(use[:, None], fitted, scales[sl])
    return result


class TieredLinear(nn.Module):
    def __init__(self, weight, fp16_fraction=0.05, group_size=128, bias=None, fused=False,
                 calibration=None, mixed_fused=True, quantizer="minmax", cpu_fused=False):
        super().__init__()
        self.cpu_fused = cpu_fused
        if not 0 <= fp16_fraction <= 1:
            raise ValueError("fp16_fraction must be between 0 and 1")
        if weight.ndim != 2 or min(weight.shape) == 0:
            raise ValueError("Expected a nonempty matrix")
        self.out_features, self.in_features = weight.shape
        self.group_size, self.fused, self.mixed_fused = group_size, fused, mixed_fused
        if quantizer in ("calibrated-feedback", "calibrated-symmetric", "calibrated-refit"):
            packed, scales, offsets = pack_calibrated_feedback(weight.detach(), calibration, group_size,
                symmetric=quantizer != "calibrated-feedback")
            if quantizer == "calibrated-refit":
                scales = refit_symmetric_scales(weight.detach(), packed, scales, calibration, group_size)
        elif quantizer == "minmax":
            packed, scales, offsets = pack_int4(weight.detach(), group_size)
        else:
            raise ValueError(f"Unknown quantizer: {quantizer}")
        reconstructed = unpack_int4(packed, scales, offsets, group_size)
        error = row_scores(weight.detach(), reconstructed, calibration)
        order = torch.argsort(error, descending=True, stable=True)
        n = int(round(self.out_features * fp16_fraction))
        high, low = order[:n], order[n:]
        if n == 0:
            low = torch.arange(self.out_features, device=weight.device)
        self.register_buffer("fp16_idx", high.contiguous())
        self.register_buffer("int4_idx", low.contiguous() if n else low.new_empty(0))
        self.register_buffer("weight_fp16", weight.detach()[high].half().contiguous())
        self.register_buffer("packed", packed[low].contiguous())
        self.register_buffer("scales", scales[low].contiguous())
        self.register_buffer("offsets", offsets[low].contiguous() if offsets.numel() else offsets)
        self.register_buffer("bias", None if bias is None else bias.detach().clone())

    def storage_bytes(self):
        return sum(t.numel() * t.element_size() for t in self.buffers())

    def forward(self, x):
        if not x.ndim or x.shape[-1] != self.in_features:
            raise ValueError("Wrong input width")
        flat = x.reshape(-1, self.in_features)
        batch = flat.shape[0]
        batch_kernel_supported = (batch == 1 or not self.fp16_idx.numel() or self.mixed_fused)
        use_fused = (self.fused and x.is_cuda and x.dtype == torch.float16
                     and 1 <= batch <= 4 and batch_kernel_supported
                     and batch * self.in_features * 2 <= 48 * 1024
                     and self.packed.shape[0] > 0)
        if (self.cpu_fused and x.device.type == "cpu" and x.dtype == torch.float32
                and flat.size(0) == 1 and self.packed.size(0) and not x.requires_grad):
            from cpu_kernel import packed_cpu
            out = packed_cpu(self, flat)
        elif use_fused:
            if not self.fp16_idx.numel():
                # With no FP16 rows the packed rows retain their original order.
                from cuda_kernel import load_kernel
                out = load_kernel().gemv_int4(self.packed, self.scales, self.offsets,
                    flat.contiguous(), self.in_features, self.out_features,
                    self.group_size)
            elif self.mixed_fused:
                from cuda_mixed import load_mixed_kernel
                out = load_mixed_kernel().gemv_mixed(
                    self.packed, self.scales, self.offsets, self.weight_fp16,
                    self.int4_idx, self.fp16_idx, flat.contiguous(),
                    self.in_features, self.group_size)
            else:
                from cuda_kernel import load_kernel
                low = load_kernel().gemv_int4(self.packed, self.scales, self.offsets,
                    flat[0].contiguous(), self.in_features, self.packed.shape[0], self.group_size)
                out = torch.empty((1, self.out_features), device=x.device, dtype=x.dtype)
                out[:, self.int4_idx] = low
                if self.fp16_idx.numel():
                    out[:, self.fp16_idx] = F.linear(flat, self.weight_fp16.to(x.dtype))
        else:
            if self.fp16_idx.numel():
                weight = x.new_empty(self.out_features, self.in_features)
            if self.packed.shape[0]:
                low_weight = unpack_int4(self.packed, self.scales, self.offsets, self.group_size, x.dtype)
                if not self.fp16_idx.numel():
                    weight = low_weight
                else:
                    weight[self.int4_idx] = low_weight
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
