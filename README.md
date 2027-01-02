# Indra-Bit

> **Mixed-precision & packed INT4 quantization engine for PyTorch — custom fused CUDA GEMV + C++ AVX2 decode kernels, channel-scale folding, and row-tiered FP16 retention.**

[![CI](https://github.com/karanmertiya/indra-bit/actions/workflows/ci.yml/badge.svg)](https://github.com/karanmertiya/indra-bit/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)](https://python.org)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org)
[![CUDA](https://img.shields.io/badge/CUDA-Fused%20INT4%20GEMV-76b900?logo=nvidia&logoColor=white)](cuda_kernel.py)

Indra-Bit compresses LLM linear layers to **packed 4-bit weights** (with per-group FP16 scales/offsets and optional FP16 outlier row retention), folds calibration-selected channel scales directly into adjacent projections with **zero runtime overhead**, and decodes on the fly using custom **CUDA** and **AVX2 C++** kernels.

---

## One-Shot T4 Benchmark (TinyLlama-1.1B-Chat)

Controlled one-shot comparison from [`notebooks/indra-bit-one-shot-full-comparison.ipynb`](notebooks/indra-bit-one-shot-full-comparison.ipynb) on the full **WikiText-2** test split, **MBPP** (431 code problems), and matched CUDA decode profiles (`group_size=128`, `16` calibration windows):

| Method | Tensor GB | WikiText-2 PPL (Δ vs FP16) | MBPP Code PPL (Δ vs FP16) | Decode `B1/P128` | Decode `B4/P128` |
|---|---:|---:|---:|---:|---:|
| `fp16` | 2.200 | 14.272 (+0.00%) | 2.400 (+0.00%) | 46.5 tok/s | 179.2 tok/s |
| **`indra_all_int4_g128`** | **0.762** | **14.722 (+3.15%)** | 2.472 (+2.98%) | **45.8 tok/s** | **132.6 tok/s** |
| `awq_calibrated_g128` | 0.766 | 15.518 (+8.73%) | 2.427 (+1.12%) | 23.6 tok/s | 97.9 tok/s |
| `awq_folded_g128` | 0.766 | 20.891 (+46.38%) | **2.422 (+0.93%)** | 24.5 tok/s | 96.2 tok/s |
| `gptq_calibrated_g128` | 0.767 | 19.757 (+38.44%) | 2.493 (+3.86%) | 20.4 tok/s | 77.3 tok/s |
| `gptq_folded_g128` | 0.767 | 14.808 (+3.76%) | 2.479 (+3.27%) | 18.9 tok/s | 71.8 tok/s |

- **Smallest footprint & lowest WikiText-2 PPL among 4-bit methods:** `0.762 GB` (`65.4%` smaller than FP16) and `14.722` PPL.
- **~1.9× faster `B1` decode than AWQ & ~2.3× faster than GPTQ:** `45.8 tok/s` (`98.5%` of FP16 speed) via the fused CUDA INT4 GEMV kernel.
- Full numbers and `B1/P512` / `B4/P512` profiles: [`reports/one-shot-t4-comparison.md`](reports/one-shot-t4-comparison.md).

---

## How It Works

1. **Channel-Scale Folding (`indra_scale.py`)** — Searches per-channel smoothing scales on calibration activations and folds them into RMSNorm, value, and MLP projections so outlier channels are tamed without adding inference ops.
2. **Group-Wise Packed INT4 + Row-Tiered FP16 (`indra_bit_engine.py`)** — Ranks output rows by weight or activation reconstruction error (`--selection weight|activation`), keeps sensitive rows in FP16 (`--fraction`), and packs remaining rows into 4-bit nibbles (`group_size=128` → `4.25 bits/weight`). Supports `calibrated-feedback` and `calibrated-symmetric` quantization.
3. **Fused Inference Kernels (`cuda_kernel.py`, `cuda_mixed.py`, `cpu_int4.cpp`)** —
   - **CUDA:** Lazy-JIT fused INT4 GEMV kernel (plus single-launch mixed-precision FP16+INT4 path) that dequantizes in registers without materializing an FP16 weight matrix.
   - **CPU (AVX2):** C++ extension (`cpu_int4.cpp`) decoding 8 INT4 weights per word (`1,832 µs → 272 µs` on character MLP; see [`reports/cpu.md`](reports/cpu.md)).

---

## Quickstart

### 1. Install & Run Tests

```sh
python -m pip install -r requirements.txt
python -m pytest -q
```

### 2. Single-Layer Benchmark (CPU or CUDA)

```sh
# CPU synthetic benchmark
python indra_bit_engine.py --rows 512 --cols 1024 --iterations 20 --output results.json --table results.md

# CUDA fused GEMV benchmark (requires CUDA PyTorch + nvcc + ninja)
python indra_bit_engine.py --device cuda --fused --rows 4096 --cols 4096 --output results-cuda.json --table results-cuda.md
```

### 3. Evaluate a Hugging Face Language Model

```sh
python evaluate_lm.py \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --text-file /path/to/wiki.test.raw \
  --device cuda \
  --fraction 0.0 \
  --fused \
  --output lm-results.json
```

### 4. Run Controlled Comparison (Indra-Bit vs AWQ vs GPTQ)

```sh
python benchmark_suite.py \
  --model /path/to/fp16-model \
  --test-text /path/to/wiki.test.raw \
  --calibration-text /path/to/wiki.valid.raw \
  --awq-checkpoint /path/to/awq \
  --gptq-checkpoint /path/to/gptq \
  --output-dir comparison-results \
  --profile
```

Or run the full end-to-end Kaggle T4 notebook directly: [`notebooks/indra-bit-one-shot-full-comparison.ipynb`](notebooks/indra-bit-one-shot-full-comparison.ipynb).

---

## Repository Layout

| Path | Description |
|---|---|
| [`indra_bit_engine.py`](indra_bit_engine.py) | `TieredLinear`, INT4 packing/unpacking, calibrated feedback/symmetric quantizers |
| [`indra_scale.py`](indra_scale.py) | Calibration-driven channel-scale folding for Llama-family models |
| [`cuda_kernel.py`](cuda_kernel.py), [`cuda_mixed.py`](cuda_mixed.py) | Fused CUDA INT4 GEMV and single-launch mixed-precision kernels |
| [`cpu_int4.cpp`](cpu_int4.cpp), [`cpu_kernel.py`](cpu_kernel.py) | AVX2 C++ INT4 decode kernel and PyTorch binding |
| [`evaluate_lm.py`](evaluate_lm.py), [`benchmark_suite.py`](benchmark_suite.py) | Full-split perplexity, KV-cache decode profiling, and AWQ/GPTQ comparison suite |
| [`notebooks/`](notebooks/) | Reproducible Kaggle T4 comparison notebooks (including the latest one-shot run) |
| [`reports/`](reports/) | Saved JSON & Markdown benchmark reports (T4, CPU AVX2, symmetric & one-shot) |
| [`hardware/`](hardware/) | Companion RTL / Verilog NPU core implementation ([`hardware/README.md`](hardware/README.md)) |
| [`test_indra_bit.py`](test_indra_bit.py), [`test_cpu.py`](test_cpu.py) | Pytest suite covering packing, quantization, scaling, and CPU/CUDA kernels |
