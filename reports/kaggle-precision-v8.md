# Folded-scale precision trade-off

Version 8 of the [Kaggle comparison](https://www.kaggle.com/code/karanmertiya/indra-bit-comparison)
completed with a requested T4 GPU. The [raw report](kaggle-precision-v8.json)
contains timing repeats, scale-search records and checkpoint configurations.

| Method | Perplexity ↓ | Decode tokens/s ↑ | Tensor GB ↓ | Peak CUDA allocated GB ↓ |
|---|---:|---:|---:|---:|
| FP16 | 14.898 | 46.50 | 2.200 | 2.253 |
| Indra-Bit, all INT4 | 16.522 | 43.31 | 0.754 | 0.940 |
| Indra-Bit, 0.25% FP16 rows | 16.485 | 41.77 | 0.761 | 0.941 |
| Indra-Bit, 0.5% FP16 rows | 16.509 | 42.03 | 0.765 | 0.944 |
| AWQ, AutoAWQ | 15.624 | 22.61 | 0.766 | 0.822 |
| GPTQ, GPTQModel Triton | 16.054 | 20.35 | 0.767 | 0.822 |

The variants use symmetric groups of 256 and half-strength folded channel
scaling. The FP16 fold check measured 0.00116 relative logit L2 error. The
0.25% variant had the lowest measured Indra-Bit perplexity. It was 2.7% above
GPTQ and 5.5% above AWQ, with 1.85 times AWQ's decode throughput and 2.05 times
GPTQ's throughput. Its tensor storage was about 5 MB below AWQ. The all-INT4
variant used less storage and measured faster, with a 0.037 higher perplexity.
The 0.5% variant offered no quality improvement in this run.

The evaluation used 2,032 WikiText-2 scored tokens, a 128-token prompt, and three
timed 16-token decode repeats at batch size one. Peak PyTorch CUDA allocation
remained higher for Indra-Bit than for AWQ or GPTQ. Short timing runs and one
model cannot establish a general ranking. The perplexity differences need
confirmation on longer, independent evaluations.
