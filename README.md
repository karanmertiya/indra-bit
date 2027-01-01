# Indra-Bit

Row-tiered mixed-precision linear layers for PyTorch. Each matrix is ranked
by mean absolute reconstruction error. The selected rows retain FP16 weights
and the rest use packed 4-bit values with per-group FP16 scales and offsets.
An optional CUDA extension decodes packed values inside a single-token GEMV.
The dense PyTorch path supports CPU and batched inputs.

## Measured results

- [CPU decode study](reports/cpu.md) — A C++ AVX2 kernel decodes eight
  INT4 weights per word without materializing the low-precision matrix.
  On a trained character MLP, median min/max INT4 latency fell from 1,832 to
  272 µs per forward. Dense FP32 took 124 µs. The study includes held-out
  quality, raw latency samples and commands to retrain from scratch.
- [TinyLlama GPU comparison](reports/kaggle-precision-v8.md) — The earlier
  Kaggle run compares FP16, AWQ, GPTQ and three row budgets. Indra-Bit
  all-INT4 used 0.754 GB of tensors and reached 43.31 tokens/s. AWQ had
  better perplexity and lower peak allocation among those two methods.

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

### Comparison suite

The new comparison notebook is `notebooks/indra-bit-comparison-kaggle.ipynb`.
Attach the FP16 TinyLlama 1.1B Chat model and WikiText-2 raw dataset, then
select a GPU with CUDA toolkit and Ninja. Run all cells. The notebook tests
both CUDA paths, evaluates the legacy and single-launch kernels, and compares
weight-error and activation-error row selection. It uses the validation split
for calibration and the test split for evaluation.

Optionally attach AWQ and GPTQ checkpoints derived from the **same** base
weights, including tokenizer files. Their compatible Transformers backends
and dependencies must already be installed. The suite checks vocabulary and
quantization method, and marks absent checkpoints as not run. Checkpoint
provenance and calibration settings still need independent verification.
Examples of checkpoint sources include [AWQ](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-AWQ)
and [GPTQ](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GPTQ).
Runtime compatibility varies by checkpoint and GPU. AutoAWQ is deprecated,
so use a supported, compatible environment for the selected checkpoints.

```sh
python benchmark_suite.py --model /path/to/fp16-model \
  --test-text /path/to/wiki.test.raw --calibration-text /path/to/wiki.valid.raw \
  --awq-checkpoint /path/to/awq --gptq-checkpoint /path/to/gptq \
  --output-dir comparison-results --profile
```

The checkpoint arguments are optional. Results include perplexity, decode
throughput, tensor storage and peak PyTorch CUDA allocated bytes. The latter
excludes allocations outside PyTorch's allocator. Profiling writes separate
operator tables and Chrome traces for FP16 and activation-aware Indra-Bit.
The summary is written to `comparison-results/comparison.md` alongside JSON.
Profiling is excluded from timed runs. The single-launch kernel is experimental
and needs GPU correctness and performance validation. Batched prefill still
uses dense reconstruction.

Activation-aware scoring ranks rows by squared output error over sampled
validation activations. The default collects eight evenly spaced inputs per
layer in each of four windows. Results depend on the calibration sample.
To regenerate the notebook after source changes, run
`python notebooks/build_comparison.py`.
The existing T4 synthetic report predates the single-launch mixed kernel.

### Kaggle synchronization

The private comparison notebook is connected to the `karanmertiya` Kaggle
account. It downloads pinned TinyLlama FP16, AWQ and GPTQ checkpoints and uses
the attached WikiText-2 raw data. Internet and a CUDA GPU are required. From
PowerShell in the repository, use

```powershell
.\kaggle\sync.ps1 push    # Save a version without running it
.\kaggle\sync.ps1 run     # Save and start a T4 GPU run
.\kaggle\sync.ps1 status  # Check the latest version's status
.\kaggle\sync.ps1 logs    # Read execution logs
.\kaggle\sync.ps1 output  # Download results into .kaggle-results
```

The script uses the authenticated Kaggle CLI. Log in with `kaggle auth login`
if needed. The notebook installs the AWQ and GPTQ runtimes and downloads
revision-pinned public checkpoints. Runtime installation requires a compatible
CUDA toolkit and may take several minutes.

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

See the [Kaggle TinyLlama comparison](reports/kaggle-t4-comparison.md) for the
matched FP16, Indra-Bit, AWQ and GPTQ experiment and its limitations.

### Experimental calibrated feedback

`--quantizer calibrated-feedback --selection activation` fits each INT4 group
using calibration activation energy, tests min/max and mean-absolute-weight
scale candidates, and projects the group's output residual into the next group
with a damped least-squares solve. Each row retains the original min/max
encoding if it has lower calibration output error. The stored format and decode
kernel remain unchanged. This is a local approximation to second-order error
compensation, and the mean-absolute scale candidates are inspired by BitNet's
scaling. It does not implement GPTQ, AWQ or ternary BitNet training.

`--quantizer calibrated-symmetric --selection activation --fraction 0` uses an
implicit zero point of eight and stores one FP16 scale per group. The CUDA path
also supports symmetric groups with retained FP16 rows. The comparison notebook
evaluates group sizes 128 and 256 on held-out WikiText-2. Calibration error can
improve without improving perplexity on unseen data. Quantization time and
calibration memory also increase.

The [completed symmetric comparison](reports/kaggle-symmetric-v5.md) reports
decode speed, tensor storage, perplexity and peak CUDA allocation alongside
AWQ and GPTQ. Group 256 improved decode speed and tensor storage in this run,
while both baselines retained better perplexity and lower peak allocation.

### Folded channel-scale experiment

`--scale-strength 1` searches Llama channel scales on calibration inputs and
folds them into normalization, value and MLP projections. A strength of `0.5`
interpolates toward the identity. The search minimizes a symmetric INT4
reconstruction proxy. The existing calibrated quantizer then packs the weights.
Grouped-query attention shares value scales across repeated heads. Folding adds
no inference operators or stored scale vectors. This path currently requires
unfused Llama projections and compatible group widths.

The `calibrated-refit` quantizer additionally fits the existing FP16 group scales
to output-space residuals with damped least squares. It keeps the packed codes
fixed and retains original scales for rows that fail the calibration check.
The notebook compares unscaled and half-strength scaling with half- and
full-strength scale-refit variants. All use the same validation windows for
calibration and held-out test windows for evaluation. Folding is checked against
the original FP16 model's logits before quantization.

The [precision-budget experiment](reports/kaggle-precision-v8.md) compares
all-INT4 with 0.25% and 0.5% FP16 rows. The 0.25% variant had the lowest
Indra-Bit perplexity in that run. All-INT4 had lower tensor storage and higher
measured decode throughput. Both still trailed AWQ and GPTQ on perplexity and
peak CUDA allocation.

The underlying ideas are described in [AWQ](https://arxiv.org/abs/2306.00978),
[GPTQ](https://arxiv.org/abs/2210.17323) and
[BitNet b1.58](https://arxiv.org/abs/2402.17764).

The included synthetic test is a correctness and timing experiment. Historical
Llama-3, GPTQ and AWQ figures have not been independently reproduced in this
repository. Compare methods on the same model, corpus, hardware, batch size and
measurement protocol before making performance claims.
