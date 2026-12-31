# Symmetric INT4 experiment

Version 5 of the [Kaggle comparison](https://www.kaggle.com/code/karanmertiya/indra-bit-comparison)
completed with a requested T4 GPU. The [raw results](kaggle-symmetric-v5.json)
include timing repeats and checkpoint configuration.

| Method | Perplexity ↓ | Decode tokens/s ↑ | Tensor GB ↓ | Peak CUDA allocated GB ↓ |
|---|---:|---:|---:|---:|
| FP16 | 14.898 | 47.38 | 2.200 | 2.253 |
| Indra-Bit symmetric, group 128 | 16.613 | 42.26 | 0.762 | 0.948 |
| Indra-Bit symmetric, group 256 | 16.609 | 45.18 | 0.754 | 0.940 |
| AWQ, AutoAWQ | 15.625 | 23.60 | 0.766 | 0.822 |
| GPTQ, GPTQModel Triton | 16.054 | 20.51 | 0.767 | 0.822 |

The group-256 variant used no FP16 rows and replaced 154 linear layers.
It stores an implicit zero point and one FP16 scale per group. It uses
activation-weighted scale selection and damped residual feedback during
quantization. The decoder uses the symmetric INT4 CUDA path.

On this run, group 256 had higher decode throughput and smaller tensor storage
than the tested AWQ and GPTQ implementations. Its perplexity and peak CUDA
allocation were worse than both. Tensor storage excludes temporary allocations.
The test used TinyLlama Chat v1.0, 2,032 scored WikiText-2 tokens, and three
timed repeats of 16 decode tokens after warmup at batch size one. The methods
use different kernels and calibration procedures. More models, longer contexts,
and repeated independent runs are needed to establish a general ranking.
