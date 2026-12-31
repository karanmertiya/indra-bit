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
This notebook downloads pinned TinyLlama Chat v1.0 FP16, AWQ and GPTQ
checkpoints from Hugging Face. Attach WikiText-2 raw data as a Kaggle input.
Enable internet and a GPU with a CUDA toolkit and Ninja.
The validation split is used for calibration and the test split for evaluation.
The suite measures FP16, folded channel-scale INT4 with several small FP16
row fractions, AWQ and GPTQ on the same held-out test windows.
AWQ and GPTQ are required for this notebook.
""")
add("code", """import os, sys, subprocess, importlib.metadata
from pathlib import Path

os.environ['MAX_JOBS'] = '2'
os.environ['PYTHONUNBUFFERED'] = '1'
torch_version = importlib.metadata.version('torch')
constraint = Path('/tmp/indra-constraints.txt')
constraint.write_text(f'torch=={torch_version}\\n', encoding='utf-8')
def pip_install(*args):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-build-isolation',
                    '-c', str(constraint), *args], check=True)

print('[Runtime setup] 0% | installing comparison runtimes', flush=True)
pip_install('transformers==4.51.3', 'accelerate==1.6.0', 'optimum==1.24.0',
            'gptqmodel==2.2.0', 'sentencepiece', 'zstandard')
pip_install('--no-deps', 'autoawq==0.2.9')
print('[Runtime setup] 100%', flush=True)
""")
add("code", """from huggingface_hub import snapshot_download

checkpoints = {
    'fp16': ('TinyLlama/TinyLlama-1.1B-Chat-v1.0', 'fe8a4ea1ffedaf415f4da2f062534de366a451e6'),
    'awq': ('TheBloke/TinyLlama-1.1B-Chat-v1.0-AWQ', '2e78382c2b2faaea451c75e11f8df72ddd2d1e39'),
    'gptq': ('TheBloke/TinyLlama-1.1B-Chat-v1.0-GPTQ', '9d4580af0f21bccafd762dcc50d0c7bac6273584'),
}
paths = {}
for index, (name, (repo, revision)) in enumerate(checkpoints.items()):
    print(f'[Checkpoints] {index * 100 // len(checkpoints)}% | downloading {name}', flush=True)
    paths[name] = Path(snapshot_download(repo_id=repo, revision=revision,
        local_dir=f'/tmp/indra-checkpoints/{name}',
        allow_patterns=['*.json', '*.safetensors', 'tokenizer.model']))
print('[Checkpoints] 100%', flush=True)
""")
for name in ("indra_bit_engine.py", "indra_scale.py", "cuda_kernel.py", "cuda_mixed.py",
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
test = list(root.rglob('wiki.test.raw'))
valid = list(root.rglob('wiki.valid.raw'))
test = [p for p in test if 'wikitext-2-raw' in str(p).lower()]
valid = [p for p in valid if 'wikitext-2-raw' in str(p).lower()]
assert len(test) == len(valid) == 1, 'Attach WikiText-2 raw test and validation splits'
command = [sys.executable, '-u', 'benchmark_suite.py', '--model', str(paths['fp16']),
           '--test-text', str(test[0]), '--calibration-text', str(valid[0]),
           '--output-dir', 'comparison-results', '--precision-experiment',
           '--awq-checkpoint', str(paths['awq']), '--gptq-checkpoint', str(paths['gptq'])]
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
