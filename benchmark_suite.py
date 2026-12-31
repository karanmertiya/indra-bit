"""Run matched TinyLlama-style evaluations from local model and corpus directories."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def checkpoint_evaluation(path, method, base, tokens, args):
    import torch
    import gc
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from evaluate_lm import evaluate
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    base_config = AutoConfig.from_pretrained(base, local_files_only=True)
    for field in ("model_type", "hidden_size", "num_hidden_layers", "vocab_size"):
        if getattr(config, field, None) != getattr(base_config, field, None):
            raise ValueError(f"{method} checkpoint differs in {field}")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    base_tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    if tokenizer.get_vocab() != base_tokenizer.get_vocab():
        raise ValueError(f"{method} tokenizer vocabulary differs from the base")
    attempts = ["triton", "torch"] if method == "gptq" else [None]
    probes = []
    model = None
    for backend in attempts:
        load_config = AutoConfig.from_pretrained(path, local_files_only=True)
        if backend:
            quant = dict(load_config.quantization_config)
            quant.pop("use_exllama", None)
            quant.update(backend=backend, disable_exllama=True)
            load_config.quantization_config = quant
        try:
            model = AutoModelForCausalLM.from_pretrained(path, config=load_config,
                local_files_only=True, torch_dtype=torch.float16, device_map={"": 0}).eval()
            with torch.inference_mode():
                ids = tokens[:args.context].unsqueeze(0).to("cuda")
                loss = model(input_ids=ids, labels=ids, use_cache=False).loss.float().item()
            probes.append({"backend": backend or "autoawq", "loss": loss})
            print(f"[{method} validation] {backend or 'autoawq'} loss={loss:.4f}", flush=True)
            if not __import__('math').isfinite(loss) or loss > 5.0:
                raise ValueError(f"Implausible validation loss {loss:.4f}")
            break
        except Exception as exc:
            print(f"[{method} validation] {backend or 'autoawq'} failed: {exc}", flush=True)
            model = None
            gc.collect()
            torch.cuda.empty_cache()
            if backend == attempts[-1]:
                raise
    config = getattr(model.config, "quantization_config", {})
    if hasattr(config, "to_dict"):
        config = config.to_dict()
    actual = str(config.get("quant_method", "")).lower()
    if method not in actual:
        raise ValueError(f"Expected {method} checkpoint, found {actual!r}")
    return {"checkpoint": str(path), "backend": backend or "autoawq",
            "validation_probes": probes, "quantization_config": config,
            "metrics": evaluate(model, tokens, args, torch.device("cuda"), method)}


def write_summary(results, target):
    first = next(value for name, value in results.items() if name.startswith("indra-"))
    rows = [("FP16", first["fp16"])]
    rows += [(name, value["tiered"]) for name, value in results.items() if name.startswith("indra-")]
    rows += [(name.upper(), results[name]["metrics"]) for name in ("awq", "gptq")
             if "metrics" in results[name]]
    lines = ["# Matched evaluation", "",
             "| Method | Perplexity ↓ | Decode tok/s ↑ | Tensor GB ↓ | Peak CUDA allocated GB ↓ |",
             "|---|---:|---:|---:|---:|"]
    for name, m in rows:
        peak = m["peak_cuda_allocated_bytes"]
        peak_text = f"{peak / 1e9:.3f}" if peak is not None else "n/a"
        lines.append(f"| {name} | {m['perplexity']:.3f} | "
                     f"{m['decode_tokens_per_second']:.2f} | "
                     f"{m['tensor_storage_bytes'] / 1e9:.3f} | {peak_text} |")
    for method in ("awq", "gptq"):
        if "metrics" not in results[method]:
            lines.append(f"\n{method.upper()}: {results[method]['status']}")
    lines.append("\nEach method runs in a separate process. External checkpoint provenance "
                 "and calibration settings require verification. Peak allocation covers "
                 "PyTorch CUDA allocations during evaluation.")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--test-text", type=Path, required=True)
    p.add_argument("--calibration-text", type=Path, required=True)
    p.add_argument("--awq-checkpoint", type=Path)
    p.add_argument("--gptq-checkpoint", type=Path)
    p.add_argument("--output-dir", type=Path, default=Path("comparison-results"))
    p.add_argument("--context", type=int, default=128)
    p.add_argument("--chunks", type=int, default=16)
    p.add_argument("--decode-steps", type=int, default=16)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--fraction", type=float, default=.05)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--scale-experiment", action="store_true")
    p.add_argument("--precision-experiment", action="store_true")
    args = p.parse_args()
    if min(args.context-1, args.chunks, args.decode_steps, args.repeats) < 1:
        p.error("All counts must be positive and context must exceed one")
    if args.test_text.resolve() == args.calibration_text.resolve():
        p.error("Calibration and test files must differ")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).with_name("evaluate_lm.py")
    results = {}
    variants = [
        ("indra-weight-legacy", ["--selection", "weight", "--legacy-fused"]),
        ("indra-weight-mixed", ["--selection", "weight"]),
        ("indra-activation-mixed", ["--selection", "activation",
                                    "--calibration-text-file", str(args.calibration_text)]),
        *[(f"indra-symmetric-g{group}", ["--selection", "activation", "--quantizer",
            "calibrated-symmetric", "--fraction", "0", "--group-size", str(group),
            "--calibration-text-file", str(args.calibration_text)])
          for group in (128, 256)]]
    if args.scale_experiment:
        common = ["--selection", "activation", "--quantizer", "calibrated-symmetric",
                  "--calibration-text-file", str(args.calibration_text),
                  "--calibration-windows", "8", "--fraction", "0"]
        variants = [("indra-symmetric-g256", [*common, "--group-size", "256"]),
                    ("indra-scaled-half-g256", [*common, "--group-size", "256", "--scale-strength", ".5"]),
                    *[(f"indra-refit-{label}-g256", [*common, "--quantizer", "calibrated-refit",
                        "--group-size", "256", "--scale-strength", strength])
                      for label, strength in (("half", ".5"), ("full", "1"))]]
    if args.precision_experiment:
        common = ["--selection", "activation", "--quantizer", "calibrated-symmetric",
                  "--calibration-text-file", str(args.calibration_text),
                  "--calibration-windows", "8", "--group-size", "256", "--scale-strength", ".5"]
        variants = [(f"indra-scaled-{label}-g256", [*common, "--fraction", str(fraction)])
                    for label, fraction in (("all-int4", 0), ("fp16-025pct", .0025), ("fp16-05pct", .005))]
    for name, options in variants:
        out = args.output_dir / f"{name}.json"
        command = [sys.executable, "-u", str(script), "--model", str(args.model),
                   "--text-file", str(args.test_text), "--device", "cuda", "--fused",
                   "--fraction", str(args.fraction), "--context", str(args.context),
                   "--chunks", str(args.chunks), "--decode-steps", str(args.decode_steps),
                   "--repeats", str(args.repeats), "--output", str(out), *options]
        if args.profile and name == "indra-activation-mixed":
            command += ["--profile-dir", str(args.output_dir / "profiles")]
        print(f"[Suite] Starting {name}", flush=True)
        subprocess.run(command, check=True)
        results[name] = json.loads(out.read_text(encoding="utf-8"))

    failed = False
    for method, path in [("awq", args.awq_checkpoint), ("gptq", args.gptq_checkpoint)]:
        if path is None:
            results[method] = {"status": "not run", "reason": "No local checkpoint supplied"}
            continue
        # Separate processes release all GPU allocations between methods.
        out = args.output_dir / f"{method}.json"
        run = subprocess.run([sys.executable, "-u", str(script), "--checkpoint-only", str(path),
            "--checkpoint-method", method, "--model", str(args.model), "--text-file",
            str(args.test_text), "--device", "cuda", "--context", str(args.context),
            "--chunks", str(args.chunks), "--decode-steps", str(args.decode_steps),
            "--repeats", str(args.repeats), "--output", str(out)])
        if run.returncode:
            failed = True
            results[method] = {"status": "failed", "exit_code": run.returncode}
        else:
            results[method] = json.loads(out.read_text(encoding="utf-8"))
    report = {"base_model": str(args.model), "test_text": str(args.test_text),
              "calibration_text": str(args.calibration_text),
              "note": "External checkpoint provenance must be verified by the operator.",
              "results": results}
    target = args.output_dir / "comparison.json"
    target.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    write_summary(results, args.output_dir / "comparison.md")
    print(f"[Suite] 100% | {target}", flush=True)
    if failed:
        raise SystemExit("One or more supplied checkpoints failed; see comparison.json and logs")


if __name__ == "__main__":
    main()
