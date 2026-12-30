# Kaggle T4 synthetic benchmark

Source [private Kaggle notebook version 2](https://www.kaggle.com/code/karansinghmertiya/indra-bit-gpu-verification?scriptVersionId=390540206).
The notebook ran on a Tesla T4 with PyTorch 2.11.0+cu130. The fused CUDA
equivalence test passed along with the other seven tests. The benchmark uses
one 4096 × 4096 linear layer, group size 128, and seed 42.

| FP16 rows | Stored bits/weight | Relative output L2 | Latency (ms) |
|---:|---:|---:|---:|
| FP16 baseline | 16.00 | 0 | 0.1380 |
| 0.00% | 4.2656 | 0.102522 | 0.0869 |
| 1.00% | 4.3832 | 0.101810 | 0.1396 |
| 5.00% | 4.8537 | 0.099340 | 0.1384 |
| 10.01% | 5.4418 | 0.096551 | 0.1337 |

These are the displayed results of a single synthetic run. The tiered
measurements include row indices and quantization metadata. Full-model
perplexity and throughput were not measured. The notebook contains the
generated JSON and Markdown reports and the complete test output.
