"""Regenerate the self-contained Kaggle comparison notebook."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
cells = []


def add(kind, source):
    cell = {"id": f"compare-{len(cells):03}", "cell_type": kind, "metadata": {},
            "source": source.splitlines(True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)


add("markdown", """# Indra-Bit comparison
Attach a local FP16 TinyLlama model and WikiText-2 raw data as Kaggle inputs.
Select a GPU with a CUDA toolkit and Ninja. Optionally attach matching AWQ and
GPTQ checkpoints with their tokenizer files and compatible runtime packages.
The validation split is used for calibration and the test split for evaluation.
The suite measures FP16, legacy and single-launch Indra-Bit, and activation-aware
Indra-Bit. Missing external checkpoints are marked as not run.
""")
for name in ("indra_bit_engine.py", "cuda_kernel.py", "cuda_mixed.py",
             "evaluate_lm.py", "benchmark_suite.py", "test_indra_bit.py"):
    add("markdown", f"## {name}\n")
    add("code", f"%%writefile /kaggle/working/{name}\n" + (root / name).read_text(encoding="utf-8"))

add("markdown", "## Check CUDA correctness\n")
add("code", """import os, sys, subprocess, json
from pathlib import Path
import torch
from torch.utils.cpp_extension import CUDA_HOME
import shutil

assert torch.cuda.is_available() and CUDA_HOME and shutil.which('ninja'), 'CUDA toolkit and Ninja required'
os.chdir('/kaggle/working')
env = os.environ.copy()
env.update(INDRA_TEST_FUSED='1', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4')
subprocess.run([sys.executable, '-m', 'pytest', '-q', 'test_indra_bit.py'], env=env, check=True)
""")
add("markdown", """## Run matched evaluations
The checkpoint comparison checks vocabulary and quantization method. Verify
that attached checkpoints derive from the exact same base weights and record
their calibration settings before interpreting results. Profiling runs outside
the timed measurements. Phase estimates appear in the output.
""")
add("code", """root = Path('/kaggle/input')
configs = []
for path in root.rglob('config.json'):
    config = json.loads(path.read_text(encoding='utf-8'))
    if config.get('model_type') == 'llama' and (path.parent / 'tokenizer_config.json').exists():
        configs.append((path.parent, config.get('quantization_config') or {}))
base = [path for path, quant in configs if not quant]
assert len(base) == 1, f'Expected one unquantized Llama model, found {base}'
test = list(root.rglob('wiki.test.raw'))
valid = list(root.rglob('wiki.valid.raw'))
test = [p for p in test if 'wikitext-2-raw' in str(p).lower()]
valid = [p for p in valid if 'wikitext-2-raw' in str(p).lower()]
assert len(test) == len(valid) == 1, 'Attach WikiText-2 raw test and validation splits'
command = [sys.executable, '-u', 'benchmark_suite.py', '--model', str(base[0]),
           '--test-text', str(test[0]), '--calibration-text', str(valid[0]),
           '--output-dir', 'comparison-results', '--profile']
for method in ('awq', 'gptq'):
    matches = [path for path, config in configs
               if method in str(config.get('quant_method', '')).lower()]
    assert len(matches) <= 1, f'Multiple {method} checkpoints: {matches}'
    if matches:
        command += [f'--{method}-checkpoint', str(matches[0])]
    else:
        print(f'{method.upper()} checkpoint absent; comparison will be marked not run', flush=True)
print('[Suite] 0% | starting', flush=True)
with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                      text=True, bufsize=1, env=env) as process:
    for line in process.stdout:
        print(line, end='', flush=True)
    status = process.wait()
if status:
    raise RuntimeError(f'Comparison exited with status {status}')
print('[Suite] 100% | see comparison-results/comparison.json and profiles', flush=True)
""")

notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}}, "cells": cells}
target = root / "notebooks/indra-bit-comparison-kaggle.ipynb"
target.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(target)
