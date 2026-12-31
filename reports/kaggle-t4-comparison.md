# TinyLlama comparison on Kaggle

Results from version 3 of the [Kaggle notebook](https://www.kaggle.com/code/karanmertiya/indra-bit-comparison),
which requested a T4 GPU. The [raw report](kaggle-t4-comparison.json) contains
timings and quantization configuration. Open the notebook and select version 3.

| Method | Perplexity ↓ | Decode tokens/s ↑ | Tensor GB ↓ | Peak CUDA allocated GB ↓ |
|---|---:|---:|---:|---:|
| FP16 | 14.898 | 49.29 | 2.200 | 2.253 |
| Indra-Bit, weight selection, legacy | 17.681 | 24.91 | 0.851 | 1.033 |
| Indra-Bit, weight selection, mixed | 17.681 | 42.93 | 0.851 | 1.033 |
| Indra-Bit, activation selection, mixed | 17.332 | 35.22 | 0.851 | 1.033 |
| AWQ, AutoAWQ | 15.625 | 24.03 | 0.766 | 0.822 |
| GPTQ, GPTQModel Triton | 16.054 | 21.59 | 0.767 | 0.822 |

The test used TinyLlama Chat v1.0, 16 WikiText-2 test windows of 128 tokens,
and 2,032 scored tokens. Decode used batch size one, a 128-token prompt,
16 replayed tokens, one warmup and three timed repeats. Indra-Bit retained
5% of eligible rows in FP16 and used groups of 128. The activation variant
calibrated on the validation split. The table uses the FP16 baseline from the
activation run. Tensor storage and peak PyTorch CUDA allocation measure different
things. Peak allocation excludes memory outside PyTorch's allocator.

The mixed weight-selection implementation reduced tensor storage by about 61%
versus FP16 and reached about 87% of its measured decode throughput. AWQ and
GPTQ had lower perplexity and smaller tensors in this experiment. These short,
single-device measurements do not establish a general speed ranking. The
backends and calibration procedures differ. The earlier version 2 GPTQ result
had implausible perplexity and is excluded. Version 3 uses a validation-loss
check and the Triton backend.
