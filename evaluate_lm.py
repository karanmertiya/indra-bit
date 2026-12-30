"""Evaluate a Hugging Face causal LM on a user-supplied UTF-8 text corpus."""
import argparse
import json
import math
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


def quantize_model(model, fraction, group_size, fused):
    count = 0
    eligible = [(name, layer) for name, layer in model.named_modules()
                if name and isinstance(layer, nn.Linear) and not name.endswith("lm_head")
                and layer.in_features % group_size == 0]
    progress = Progress("Quantize layers", len(eligible))
    for name, layer in eligible:
        replacement = TieredLinear(layer.weight.detach().cpu(), fraction, group_size,
                                   None if layer.bias is None else layer.bias.detach().cpu(), fused)
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, replacement)
        count += 1
        progress.update(count)
    if not count:
        raise ValueError("No eligible linear layers found")
    return count


@torch.inference_mode()
def evaluate(model, tokens, args, device, label="Evaluation"):
    losses = []
    progress = Progress(f"{label}: perplexity", args.chunks)
    for i in range(args.chunks):
        ids = tokens[i*args.context:(i+1)*args.context].unsqueeze(0).to(device)
        loss = model(input_ids=ids, labels=ids, use_cache=False).loss
        losses.append(loss.float().item())
        progress.update(i + 1)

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
    mean = sum(times) / len(times)
    return {"perplexity": math.exp(sum(losses)/len(losses)),
            "scored_tokens": args.chunks * (args.context-1),
            "decode_tokens_per_second": args.decode_steps / mean,
            "decode_seconds": times, "tensor_storage_bytes": tensor_storage_bytes(model)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="Hugging Face model ID or local directory")
    p.add_argument("--text-file", required=True, type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--fraction", type=float, default=.05)
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--context", type=int, default=256)
    p.add_argument("--chunks", type=int, default=4)
    p.add_argument("--decode-steps", type=int, default=16)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--fused", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if min(args.context-1, args.chunks, args.decode_steps, args.repeats, args.group_size) < 1:
        p.error("context must exceed one and all counts must be positive")
    if not 0 <= args.fraction <= 1 or args.group_size % 8:
        p.error("fraction must be in [0,1] and group size divisible by 8")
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
    print("[Load FP16 model] 0% | ETA pending", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16).eval()
    model.to(device)
    print("[Load FP16 model] 100%", flush=True)
    baseline = evaluate(model, tokens, args, device, "FP16")
    model.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    layers = quantize_model(model, args.fraction, args.group_size, args.fused)
    model.to(device)
    tiered = evaluate(model, tokens, args, device, "Indra-Bit")
    report = {"model": args.model, "device": str(device), "torch": torch.__version__,
              "fraction": args.fraction, "group_size": args.group_size, "context": args.context,
              "chunks": args.chunks, "decode_steps": args.decode_steps, "fused": args.fused,
              "replaced_layers": layers, "fp16": baseline, "tiered": tiered}
    output = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
