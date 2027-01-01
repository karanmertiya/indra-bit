# Can packed weights stay packed during single-token inference?

The portable PyTorch path expands an INT4 matrix for every forward pass.
The AVX2 implementation loads one 32-bit word, extracts eight unsigned codes,
applies the FP16 metadata in FP32 registers and accumulates eight products.
A horizontal reduction finishes each output row. Symmetric groups use an
implicit offset of −8 times the scale. Mixed layers still convert their
protected rows to FP32 and scatter both sets of outputs.

## Reproduce

Use Linux x86-64 with g++, AVX2, FMA and F16C. From the repository root run

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install pytest
OMP_NUM_THREADS=1 python -m pytest -q -rs
curl -fL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o /tmp/shakespeare.txt
python cpu_study.py /tmp/shakespeare.txt /tmp/indra.pt --train
```

Omit `--train` to reuse the checkpoint. The script verifies the corpus hash
and writes cpu-results.json. Use `TieredLinear(weight, group_size=64, cpu_fused=True)`
for FP32 CPU inference with a single input vector. The first eligible call compiles
the local C++ file in a temporary directory. Keep the default flag on other CPUs.
Batched inputs, gradients on the input and other dtypes use the portable path.

## Measurement protocol

Tiny Shakespeare is split by byte position before forming windows. The first
900,000 characters train a 16-character context MLP with 32-dimensional embeddings,
two 512-unit GELU layers and a 65-class head. AdamW trains for 2,000 steps with
seed 42 and batch size 256. Every 256th window in the next 50,000 characters
provides 196 calibration contexts. The remaining 165,394 characters give
165,378 next-character targets. All three linear layers use groups of 64.
Embeddings and biases stay FP32. Mixed precision protects 5% of rows per
layer rounded to the nearest row.

Quality uses batched PyTorch reconstruction on the entire test split.
For each mode the first 32 individual predictions are checked against batched
logits before timing 256 single-context forwards. Times include Python dispatch
and exclude compilation, training, sampling and tokenization. The reference
includes the removal of a redundant all-INT4 matrix copy. Bytes count model
tensors including metadata and indices, excluding temporary memory and file
headers. This is a single warm run per mode on a shared CPU. Timings can vary.
Character perplexity is not comparable to token perplexity on WikiText.

## Results on AMD EPYC 9V74, one thread

| Variant | Tensor bytes | Character PPL | Accuracy | Reference p50 µs | Packed p50 µs | Packed p95 µs |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 2,242,948 | 7.070 | 44.64% | 124 | — | — |
| Min/max INT4 | 326,308 | 7.126 | 44.47% | 1,832 | 272 | 391 |
| Symmetric refit | 308,884 | 7.140 | 44.24% | 1,569 | 267 | 375 |
| Refit + 5% FP16 | 358,956 | 7.132 | 44.28% | 2,171 | 353 | 647 |

Choose min/max for the highest observed quantized accuracy. It consumed 85.45%
less tensor storage than FP32 and reduced median latency 6.73× against the
same quantized weights with dense reconstruction. FP32 was still 2.19× faster
than packed min/max. For this small model, use FP32 if latency alone matters.
Refitting saved another 17,424 bytes but did not improve held-out perplexity.
Protecting rows recovered only part of that loss. No result establishes a
transformer speedup or a statistically significant quality ranking.

[Raw observations and environment](cpu.json) · [Benchmark](../cpu_study.py) ·
[Kernel](../cpu_int4.cpp) · [Parity tests](../test_cpu.py)
