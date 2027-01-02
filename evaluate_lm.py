"""Evaluate a Hugging Face causal LM on a user-supplied UTF-8 text corpus."""
import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch
from torch import nn
from indra_bit_engine import TieredLinear


class Progress:
    """Report phase completion and a rate-based estimate for that phase."""
    def __init__(self, label, total):
        self.label, self.total = label, max(1, total)
        self.start = time.monotonic()
        self.last_bucket = 0
        print(f"[{label}] 0% | ETA pending", flush=True)

    def update(self, completed):
        completed = min(completed, self.total)
        percent = 100 * completed / self.total
        bucket = int(percent // 10)
        if bucket <= self.last_bucket and completed < self.total:
            return
        self.last_bucket = bucket
        elapsed = time.monotonic() - self.start
        remaining = elapsed * (self.total - completed) / max(completed, 1)
        print(f"[{self.label}] {percent:.0f}% ({completed}/{self.total}) | "
              f"elapsed {elapsed:.1f}s | phase ETA ~{remaining:.1f}s", flush=True)


def tensor_storage_bytes(model):
    seen = set()
    total = 0
    for t in list(model.parameters()) + list(model.buffers()):
        storage = t.untyped_storage()
        key = (str(t.device), storage.data_ptr())
        if key not in seen:
            seen.add(key)
            total += storage.nbytes()
    return total


def quantize_model(model, fraction, group_size, fused, calibrations=None, mixed_fused=True,
                   quantizer="minmax"):
    count = 0
    eligible = [(name, layer) for name, layer in model.named_modules()
                if name and isinstance(layer, nn.Linear) and not name.endswith("lm_head")
                and layer.in_features % group_size == 0]
    progress = Progress("Quantize layers", len(eligible))
    for name, layer in eligible:
        calibration = None if calibrations is None else calibrations[name]
        replacement = TieredLinear(layer.weight.detach().cpu(), fraction, group_size,
                                   None if layer.bias is None else layer.bias.detach().cpu(), fused,
                                   calibration=calibration, mixed_fused=mixed_fused,
                                   quantizer=quantizer)
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, replacement)
        count += 1
        progress.update(count)
    if not count:
        raise ValueError("No eligible linear layers found")
    return count


@torch.inference_mode()
def collect_calibration(model, tokens, device, group_size=128, context=128, windows=4, samples=32):
    """Collect bounded, evenly spaced input rows from each eligible linear layer."""
    if min(context, windows, samples, group_size) < 1 or len(tokens) < context * windows:
        raise ValueError("Insufficient calibration tokens or invalid calibration settings")
    collected, handles = {}, []
    def hook_for(name):
        def hook(module, inputs):
            x = inputs[0].detach().reshape(-1, module.in_features)
            n = min(samples, x.shape[0])
            indices = torch.linspace(0, x.shape[0]-1, n, device=x.device).long()
            collected.setdefault(name, []).append(x.index_select(0, indices).cpu())
        return hook
    for name, layer in model.named_modules():
        if (name and isinstance(layer, nn.Linear) and not name.endswith("lm_head")
                and layer.in_features % group_size == 0):
            handles.append(layer.register_forward_pre_hook(hook_for(name)))
    progress = Progress("Calibration windows", windows)
    try:
        for i in range(windows):
            ids = tokens[i*context:(i+1)*context].unsqueeze(0).to(device)
            model(input_ids=ids, use_cache=False)
            progress.update(i+1)
    finally:
        for handle in handles:
            handle.remove()
    if len(collected) != len(handles):
        raise RuntimeError("Some eligible layers received no calibration inputs")
    return {name: torch.cat(parts) for name, parts in collected.items()}


@torch.inference_mode()
def evaluate(model, tokens, args, device, label="Evaluation"):
    if tokens.numel() < 2:
        raise ValueError("Perplexity evaluation requires at least two tokens")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    stride = getattr(args, "ppl_stride", None)
    if stride is not None:
        if not 0 < stride < args.context:
            raise ValueError("Sliding-window perplexity requires 0 < stride < context")
        total = tokens.numel()
        windows = max(1, math.ceil(max(0, total-args.context) / stride) + 1)
        progress = Progress(f"{label}: sliding-window perplexity", windows)
        total_nll, scored, window_rows = 0.0, 0, []
        target_start, window_end = 1, min(args.context, total)
        for index in range(windows):
            window_start = max(0, window_end-args.context)
            ids = tokens[window_start:window_end].unsqueeze(0).to(device)
            local_target = max(1, target_start-window_start)
            labels = ids.clone()
            labels[:, :local_target] = -100
            output = model(input_ids=ids, labels=labels, use_cache=False)
            count = int((labels[:, 1:] != -100).sum().item())
            if count:
                nll = output.loss.float().item() * count
                total_nll += nll
                scored += count
                window_rows.append({"start": window_start, "end": window_end,
                                    "scored_tokens": count, "nll": nll})
            progress.update(index+1)
            if window_end >= total:
                break
            target_start = window_end
            window_end = min(target_start+stride, total)
        if scored != max(0, total-1):
            raise RuntimeError(f"Sliding window scored {scored} tokens, expected {max(0, total-1)}")
        perplexity = math.exp(total_nll/scored) if scored else float("nan")
        quality = {"perplexity": perplexity, "scored_tokens": scored,
                   "negative_log_likelihood": total_nll, "windows": window_rows,
                   "context": args.context, "stride": stride}
    else:
        losses = []
        progress = Progress(f"{label}: perplexity", args.chunks)
        for i in range(args.chunks):
            ids = tokens[i*args.context:(i+1)*args.context].unsqueeze(0).to(device)
            loss = model(input_ids=ids, labels=ids, use_cache=False).loss
            losses.append(loss.float().item())
            progress.update(i+1)
        quality = {"perplexity": math.exp(sum(losses)/len(losses)),
                   "scored_tokens": args.chunks*(args.context-1),
                   "context": args.context, "stride": None}

    serving = None
    legacy_decode_samples = None
    if getattr(args, "serving", False):
        serving = benchmark_serving(model, tokens, args, device)
        selected = next(s for s in serving if s["batch_size"] == 1 and
                        s["prompt_tokens"] == args.context)
        decode_seconds = selected["decode_p50_ms"] / 1000
        peak = max(s["peak_cuda_allocated_bytes"] or 0 for s in serving)
    else:
        start = args.chunks * args.context
        prompt = tokens[start:start+args.context].unsqueeze(0).to(device)
        next_ids = tokens[start+args.context:start+args.context+args.decode_steps].to(device)
        def sync():
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        def decode():
            cache = model(input_ids=prompt, use_cache=True).past_key_values
            sync()
            begin = time.perf_counter()
            for token in next_ids:
                cache = model(input_ids=token.reshape(1, 1), past_key_values=cache,
                              use_cache=True).past_key_values
            sync()
            return time.perf_counter() - begin
        progress = Progress(f"{label}: decode warmup and timing", args.repeats + 1)
        decode()
        progress.update(1)
        times = []
        for i in range(args.repeats):
            times.append(decode())
            progress.update(i + 2)
        decode_seconds = statistics.median(times)
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        serving = [{"batch_size": 1, "prompt_tokens": args.context,
                    "decode_p50_ms": decode_seconds*1000,
                    "decode_p95_ms": sorted(times)[min(len(times)-1, math.ceil(.95*len(times))-1)],
                    "decode_tokens_per_second": args.decode_steps/decode_seconds,
                    "peak_cuda_allocated_bytes": peak}]

    return {**quality, "decode_tokens_per_second": args.decode_steps/decode_seconds,
            "decode_seconds": legacy_decode_samples, "decode_median_seconds": decode_seconds,
            "tensor_storage_bytes": tensor_storage_bytes(model),
            "peak_cuda_allocated_bytes": peak, "serving": serving}


def benchmark_serving(model, tokens, args, device):
    """Measure prompt prefill and cached decode across a small serving matrix."""
    contexts = getattr(args, "prompt_lengths", [args.context])
    batches = getattr(args, "batch_sizes", [1])
    repeats = args.repeats
    output_tokens = args.decode_steps
    results = []
    total_steps = len(contexts) * len(batches) * (3 + 2 * repeats)
    progress = Progress("Serving profile", total_steps)
    completed = 0

    def advance():
        nonlocal completed
        completed += 1
        progress.update(completed)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def decode_ids_for(rep):
        positions = (torch.arange(output_tokens) + rep*output_tokens) % tokens.numel()
        return tokens[positions].to(device)

    for context in contexts:
        if context > tokens.numel() or context < 2:
            raise ValueError(f"Prompt length {context} exceeds the token corpus")
        for batch in batches:
            if tokens.numel() < batch*context+output_tokens:
                raise ValueError("Token corpus is too short for the requested serving batch")
            max_start = max(1, tokens.numel()-batch*context-output_tokens+1)

            def prompt_for(rep):
                starts = [(rep*batch*context+j*context) % max_start for j in range(batch)]
                return torch.stack([tokens[s:s+context] for s in starts]).to(device)

            def prefill(prompt):
                return model(input_ids=prompt, use_cache=True).past_key_values

            # Warm both paths before starting the recorded sample window.
            for rep in range(2):
                prefill(prompt_for(rep))
                advance()
            warm_cache = prefill(prompt_for(2))
            warm_ids = decode_ids_for(0)
            for step in range(output_tokens):
                warm_token = warm_ids[step].reshape(1, 1).expand(batch, 1)
                warm_cache = model(input_ids=warm_token, past_key_values=warm_cache,
                                   use_cache=True).past_key_values
            del warm_cache
            advance()
            sync()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            prefill_ms = []
            for rep in range(repeats):
                prompt = prompt_for(rep+2)
                sync()
                start = time.perf_counter()
                cache = prefill(prompt)
                sync()
                prefill_ms.append((time.perf_counter()-start)*1000)
                del cache
                advance()

            decode_ms = []
            for rep in range(repeats):
                prompt = prompt_for(rep+2)
                cache = prefill(prompt)
                decode_ids = decode_ids_for(rep)
                sync()
                begin = time.perf_counter()
                for step in range(output_tokens):
                    token = decode_ids[step].reshape(1, 1).expand(batch, 1)
                    cache = model(input_ids=token, past_key_values=cache,
                                  use_cache=True).past_key_values
                sync()
                decode_ms.append((time.perf_counter()-begin)*1000)
                del cache
                advance()

            peak_allocated = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
            peak_reserved = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
            sorted_prefill, sorted_decode = sorted(prefill_ms), sorted(decode_ms)
            p95_index = min(repeats-1, math.ceil(.95*repeats)-1)
            median_prefill = statistics.median(prefill_ms)
            median_decode = statistics.median(decode_ms)
            results.append({"batch_size": batch, "prompt_tokens": context,
                "output_tokens": output_tokens,
                "prefill_p50_ms": median_prefill,
                "prefill_p95_ms": sorted_prefill[p95_index],
                "prefill_tokens_per_second": batch*context/(median_prefill/1000),
                "decode_p50_ms": median_decode,
                "decode_p95_ms": sorted_decode[p95_index],
                "decode_tokens_per_second": batch*output_tokens/(median_decode/1000),
                "per_request_decode_tokens_per_second": output_tokens/(median_decode/1000),
                "peak_cuda_allocated_bytes": peak_allocated,
                "peak_cuda_reserved_bytes": peak_reserved})
    return results


@torch.inference_mode()
def profile_decode(model, tokens, args, device, output_dir, label):
    """Profile a short decode separately from timed evaluation."""
    if device.type != "cuda":
        raise ValueError("CUDA profiling requires a CUDA device")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prompt = tokens[:args.context].unsqueeze(0).to(device)
    next_ids = tokens[args.context:args.context+min(args.decode_steps, 4)].to(device)
    cache = model(input_ids=prompt, use_cache=True).past_key_values
    torch.cuda.synchronize(device)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA],
                                record_shapes=True, profile_memory=True) as prof:
        for token in next_ids:
            cache = model(input_ids=token.reshape(1, 1), past_key_values=cache,
                          use_cache=True).past_key_values
            prof.step()
        torch.cuda.synchronize(device)
    (output_dir / f"{label}-profile.txt").write_text(
        prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=60), encoding="utf-8")
    prof.export_chrome_trace(str(output_dir / f"{label}-trace.json"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="Hugging Face model ID or local directory")
    p.add_argument("--text-file", required=True, type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--fraction", type=float, default=.05)
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--context", type=int, default=256)
    p.add_argument("--chunks", type=int, default=4)
    p.add_argument("--ppl-stride", type=int,
                   help="Score the full corpus with overlapping context windows")
    p.add_argument("--decode-steps", type=int, default=16)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--serving", action="store_true",
                   help="Measure prefill and cached decode across batches and prompt lengths")
    p.add_argument("--prompt-lengths", type=int, nargs="+", default=[128])
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1])
    p.add_argument("--fused", action="store_true")
    p.add_argument("--legacy-fused", action="store_true", help="Use the two-stage CUDA path")
    p.add_argument("--selection", choices=["weight", "activation"], default="weight")
    p.add_argument("--quantizer", choices=["minmax", "calibrated-feedback", "calibrated-symmetric", "calibrated-refit"], default="minmax")
    p.add_argument("--scale-strength", type=float, default=None,
                   help="Fold searched Llama channel scales with strength in [0, 1]")
    p.add_argument("--calibration-text-file", type=Path)
    p.add_argument("--calibration-windows", type=int, default=4)
    p.add_argument("--calibration-samples", type=int, default=8)
    p.add_argument("--profile-dir", type=Path)
    p.add_argument("--checkpoint-only", type=Path, help="Evaluate a local quantized checkpoint")
    p.add_argument("--checkpoint-method", choices=["awq", "gptq"])
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    if min(args.context-1, args.chunks, args.decode_steps, args.repeats, args.group_size) < 1:
        p.error("context must exceed one and all counts must be positive")
    if args.ppl_stride is not None and not 0 < args.ppl_stride < args.context:
        p.error("ppl-stride must be positive and less than context")
    if any(value < 1 for value in (*args.prompt_lengths, *args.batch_sizes)):
        p.error("Prompt lengths and batch sizes must be positive")
    if not 0 <= args.fraction <= 1 or args.group_size % 8:
        p.error("fraction must be in [0,1] and group size divisible by 8")
    if min(args.calibration_windows, args.calibration_samples) < 1:
        p.error("calibration counts must be positive")
    if bool(args.checkpoint_only) != bool(args.checkpoint_method):
        p.error("checkpoint-only and checkpoint-method must be supplied together")
    if args.selection == "activation" and (not args.calibration_text_file or
            args.calibration_text_file.resolve() == args.text_file.resolve()):
        p.error("activation selection requires a separate calibration text file")
    if args.quantizer != "minmax" and args.selection != "activation":
        p.error("Calibrated quantizers require activation calibration")
    if args.scale_strength is not None and (not 0 <= args.scale_strength <= 1 or
                                            args.quantizer not in ("calibrated-symmetric", "calibrated-refit")):
        p.error("Scale strength requires a symmetric quantizer and must be in [0, 1]")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = torch.device(args.device)
    print("[Load tokenizer and corpus] 0% | ETA pending", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokens = tokenizer(args.text_file.read_text(encoding="utf-8"), add_special_tokens=False,
                       return_tensors="pt").input_ids[0]
    needed = (args.chunks+1)*args.context + args.decode_steps
    if len(tokens) < needed:
        p.error(f"Corpus needs at least {needed} tokens, got {len(tokens)}")
    print("[Load tokenizer and corpus] 100%", flush=True)
    if args.checkpoint_only:
        if device.type != "cuda":
            p.error("Quantized checkpoint evaluation requires CUDA")
        from benchmark_suite import checkpoint_evaluation
        result = checkpoint_evaluation(args.checkpoint_only, args.checkpoint_method,
                                       args.model, tokens, args)
        output = json.dumps(result, indent=2, default=str)
        if args.output:
            args.output.write_text(output + "\n", encoding="utf-8")
        print(output, flush=True)
        return
    print("[Load FP16 model] 0% | ETA pending", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16).eval()
    model.to(device)
    print("[Load FP16 model] 100%", flush=True)
    baseline = evaluate(model, tokens, args, device, "FP16")
    if args.profile_dir:
        profile_decode(model, tokens, args, device, args.profile_dir, "fp16")
    calibrations = None
    scale_records = None
    fold_relative_error = None
    if args.selection == "activation":
        cal_tokens = tokenizer(args.calibration_text_file.read_text(encoding="utf-8"),
                               add_special_tokens=False, return_tensors="pt").input_ids[0]
        calibrations = collect_calibration(model, cal_tokens, device, args.group_size,
                                           args.context, args.calibration_windows,
                                           args.calibration_samples)
        if args.scale_strength is not None:
            from indra_scale import fold_llama_scales
            with torch.inference_mode():
                probe = cal_tokens[:args.context].unsqueeze(0).to(device)
                original = model(input_ids=probe, use_cache=False).logits.float()
            scale_records = fold_llama_scales(model, calibrations, args.group_size, args.scale_strength)
            with torch.inference_mode():
                folded = model(input_ids=probe, use_cache=False).logits.float()
                fold_relative_error = ((folded - original).norm() / original.norm().clamp_min(1e-12)).item()
            print(f"[Fold check] relative logit L2 {fold_relative_error:.6f}", flush=True)
            if not math.isfinite(fold_relative_error) or fold_relative_error > .02:
                raise RuntimeError("Folded model failed the FP16 logit equivalence check")
            del original, folded, probe
    model.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    layers = quantize_model(model, args.fraction, args.group_size, args.fused, calibrations,
                            mixed_fused=not args.legacy_fused, quantizer=args.quantizer)
    model.to(device)
    tiered = evaluate(model, tokens, args, device, "Indra-Bit")
    if args.profile_dir:
        profile_decode(model, tokens, args, device, args.profile_dir, "indra-bit")
    report = {"model": args.model, "device": str(device), "torch": torch.__version__,
              "fraction": args.fraction, "group_size": args.group_size, "context": args.context,
              "chunks": args.chunks, "decode_steps": args.decode_steps, "fused": args.fused,
              "selection": args.selection, "quantizer": args.quantizer,
              "scale_strength": args.scale_strength, "scale_records": scale_records,
              "fold_relative_logit_error": fold_relative_error,
              "legacy_fused": args.legacy_fused,
              "calibration_windows": args.calibration_windows if calibrations else None,
              "calibration_samples_per_window": args.calibration_samples if calibrations else None,
              "replaced_layers": layers, "fp16": baseline, "tiered": tiered}
    output = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
