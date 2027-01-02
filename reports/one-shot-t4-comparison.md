# One-Shot Controlled Quantization Comparison (Kaggle T4)

Full-test evaluation of **TinyLlama-1.1B-Chat-v1.0** on **WikiText-2** (test split) and **MBPP** (431 code problems), plus matched CUDA decode throughput across batch sizes (`B1`, `B4`) and prompt lengths (`P128`, `P512`).

- **Notebook:** [`notebooks/indra-bit-one-shot-full-comparison.ipynb`](../notebooks/indra-bit-one-shot-full-comparison.ipynb)
- **Run Mode:** `full` (`EVAL TOKEN LIMIT: None`, `CALIBRATION WINDOWS: 16`)
- **Group Size:** `128`

## Accuracy & Storage

| Method | Status | Tensor GB | WikiText-2 PPL | Δ vs FP16 | MBPP Code PPL | Δ vs FP16 |
|---|---|---:|---:|---:|---:|---:|
| `fp16` | complete | 2.200 | 14.272 | +0.00% | 2.400 | +0.00% |
| `indra_all_int4_g128` | complete | **0.762** | **14.722** | **+3.15%** | 2.472 | +2.98% |
| `awq_calibrated_g128` | complete | 0.766 | 15.518 | +8.73% | 2.427 | +1.12% |
| `awq_folded_g128` | complete | 0.766 | 20.891 | +46.38% | **2.422** | **+0.93%** |
| `gptq_calibrated_g128` | complete | 0.767 | 19.757 | +38.44% | 2.493 | +3.86% |
| `gptq_folded_g128` | complete | 0.767 | 14.808 | +3.76% | 2.479 | +3.27% |

## Decode Throughput (tok/s)

| Method | B1/P128 | B4/P128 | B1/P512 | B4/P512 |
|---|---:|---:|---:|---:|
| `fp16` | 46.5 | 179.2 | 47.2 | 179.6 |
| **`indra_all_int4_g128`** | **45.8** | **132.6** | **45.6** | **114.9** |
| `awq_calibrated_g128` | 23.6 | 97.9 | 24.5 | 95.7 |
| `awq_folded_g128` | 24.5 | 96.2 | 24.1 | 93.4 |
| `gptq_calibrated_g128` | 20.4 | 77.3 | 19.9 | 77.3 |
| `gptq_folded_g128` | 18.9 | 71.8 | 19.6 | 76.8 |

## Key Takeaways

1. **Lowest WikiText-2 perplexity among 4-bit methods:** `indra_all_int4_g128` (`14.722`, +3.15% vs FP16) outperforms both AWQ (`15.518` / `20.891`) and GPTQ (`19.757` / `14.808`) while using the least tensor storage (`0.762 GB`).
2. **~1.9×–2.3× faster single-batch decode than AWQ/GPTQ:** The fused INT4 CUDA GEMV kernel reaches `45.8 tok/s` at `B1/P128` (98.5% of FP16 speed), vs `23.6–24.5 tok/s` for AWQ and `18.9–20.4 tok/s` for GPTQ.
3. **Strong cross-domain retention:** On MBPP code perplexity, `indra_all_int4_g128` (`2.472`) beats both GPTQ variants (`2.493`, `2.479`) and remains within +2.98% of FP16.
