# Indra-Bit

Row-tiered mixed-precision linear layers for PyTorch. Each matrix is ranked
by mean absolute reconstruction error. The selected rows retain FP16 weights
and the rest use packed 4-bit values with per-group FP16 scales and offsets.
An optional CUDA extension decodes packed values inside a single-token GEMV.
The dense PyTorch path supports CPU and batched inputs.

## Reproduce the synthetic experiment

Install PyTorch, then run from the repository root

```sh
python -m pip install -r requirements.txt
python indra_bit_engine.py --rows 512 --cols 1024 --iterations 20 --output results.json --table results.md
python -m pytest -q
```

The command produces a JSON report and a Markdown table from the same run.
It measures one linear layer with seeded random weights and a single input.
Latency includes the dense reconstruction path unless `--fused` is enabled.
CPU thread count defaults to one. Timings depend on the machine.

For CUDA, install a CUDA-enabled PyTorch build, a compatible CUDA toolkit
with `nvcc`, and a C++ compiler. Then use

```sh
python indra_bit_engine.py --device cuda --fused --rows 4096 --cols 4096 --output results-cuda.json --table results-cuda.md
```

The extension compiles on first use. Set `INDRA_TEST_FUSED=1` to include the
CUDA equivalence test. The fused path is limited to single-token FP16 inputs
and a shared-memory footprint of at most 48 KiB. Other inputs use the dense path.

## Evaluate a language model

For Kaggle, import `notebooks/indra-bit-lm-kaggle.ipynb`, attach a TinyLlama
1.1B Chat model and the WikiText-2 raw dataset, and select a GPU accelerator.
The notebook prints per-phase completion percentages and estimated time
remaining. It writes `tinyllama-results.json` to `/kaggle/working` on success.
Phase estimates use the observed rate and exclude other phases.

Provide a UTF-8 evaluation corpus and a local model directory or an accessible
Hugging Face model ID

```sh
python evaluate_lm.py --model /path/to/model --text-file /path/to/corpus.txt --device cuda --fraction 0.05 --fused --output lm-results.json
```

The script compares the original FP16 model and the tiered model on identical,
nonoverlapping token windows. Decode timing replays the same token IDs after
prefill, with a KV cache and a warmup. It reports tensor storage, perplexity and
decode throughput. It leaves the output head and incompatible linear layers
unchanged. The corpus must contain enough tokens for the requested windows and
decode steps. Model access and any required licenses are handled by the user.

## Storage accounting

For group size 128, the packed rows use 4 bits per weight plus 32 metadata bits
per group, or 4.25 bits per weight. With fraction `f` of rows in FP16, the
payload is `4.25 × (1 − f) + 16 × f` bits per weight. At 1% this is 4.3675 and
at 5% it is 4.8375 before row indices and other tensors. Reports count the
actual stored tensor bytes, including indices. Whole-model storage also includes
unconverted layers and is distinct from peak runtime VRAM.

## Scope

The [Kaggle T4 synthetic report](reports/t4-synthetic.md) records a successful
fused CUDA equivalence test and measured single-layer latency. The 5% tier
measured 0.1384 ms versus 0.1380 ms for FP16 in that run. Full-model results
remain unverified.

The included synthetic test is a correctness and timing experiment. Historical
Llama-3, GPTQ and AWQ figures have not been independently reproduced in this
repository. Compare methods on the same model, corpus, hardware, batch size and
measurement protocol before making performance claims.
