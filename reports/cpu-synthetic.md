# Synthetic linear benchmark

Shape [512, 1024], group size 128, device cpu, seed 42.

| FP16 rows | Stored bits/weight | Relative output L2 | Latency (ms) |
|---:|---:|---:|---:|
| FP16 baseline | 16.00 | 0 | 0.2514 |
| 0.00% | 4.3125 | 0.096393 | 4.0787 |
| 0.98% | 4.4272 | 0.096205 | 4.3857 |
| 5.08% | 4.9092 | 0.095386 | 4.0245 |
| 9.96% | 5.4829 | 0.092142 | 3.8219 |
