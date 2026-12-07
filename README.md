# Domesticating AI

Code and data accompanying *Domesticating AI*, by Liam McClain and Edoardo Chidichimo. The experiment breeds populations of Qwen2.5-7B-Instruct LoRA adapters under different selection rules in a shared-resource game.

## Reproduce the reported analyses

Run commands from the repository root. The compact CSV files contain the recorded results used by the analyses; no GPU or model download is needed for this section.

Use R 4.4.3 with `ggplot2` 4.0.3, `dplyr` 1.2.1, `readr` 2.2.0, `tidyr` 1.3.2, `jsonlite` 2.0.0, `lme4` 2.0.1 and `patchwork` 1.3.2 (the versions used to verify this release). Install these packages in an R library, then run:

```sh
Rscript analysis/stats.R results/export
Rscript analysis/stats.R results_varied/export
Rscript analysis/supplement.R
Rscript analysis/figure2.R
```

Outputs are written under `results/stats`, `results_varied/stats` and `results/figures`. Set `ARTSEL_FONT=Arial` when Arial is installed to use the manuscript font; the default is the portable sans-serif font.

Expected checks:

| Quantity | Value |
| --- | ---: |
| Final group-selected fishery catch | 244.628125 |
| Final group-selected pasture catch | 151.090625 |
| Pasture group minus individual catch | 37.840625 |
| Primary mixed-model likelihood-ratio p | approximately 0.01645 |
| Selected-founder fishery catch | 173.021875 |
| Selected-founder pasture catch | 143.943750 |
| Evolved minus selected-founder fishery catch | 71.606250 |
| Evolved minus selected-founder pasture catch | 7.146875 |

The primary mixed model uses episodes nested within seeds. The robustness test, founder comparisons and equivalence tests pair the ten seed means. Replicates share one founder bank. `d` in the statistical report divides the arm contrast by the standard deviation of the combined episode observations, not a within-arm pooled standard deviation. The varied experiment has E6 evaluations only; its E1/E4 comparisons are not applicable.

For the saved-generation sensitivity analysis and the mock test suite, use Python 3.12:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-test.txt
python scripts/prepare_data.py
python -m pytest -q tests
PYTHONPATH=. python analysis/normalisation.py
```

The sensitivity analysis changes the parent set in 10/150 recorded group-selection generations and 5/150 individual-selection generations. It rescores existing generations; it does not simulate counterfactual evolutionary trajectories. The training normalisation called `max_welfare` in the code is the reference yield `K/2 + (T-1)rK/4`, not the unrestricted finite-horizon maximum.

## Reconstruct the saved models

The [v1.0.0 release](https://github.com/EdoardoChidichimo/artificial-selection/releases/tag/v1.0.0) supplies the original 40 founder adapters as `founder_adapters.tar.gz`. Download that asset and `SHA256SUMS` to the repository root, then verify and extract:

```sh
shasum -a 256 -c SHA256SUMS
tar -xzf founder_adapters.tar.gz
tar -xzf data/lineages.tar.gz
```

The lineage archive contains the parent IDs, crossover/mutation seeds and recorded fitness ranks for all 50 main runs and 30 varied runs. It includes generation zero through 25 for the main experiment and zero through 15 for the varied experiment. Per-file tensor checksums are also recorded in `data/founder_adapter_checksums.json`. Original adapter tensor files are unchanged; adapter configuration files use the public base-model identifier.

The frozen base model is `Qwen/Qwen2.5-7B-Instruct`, revision `a09a35458c702b33eeacc393d103063234e8bc28`. Download it separately:

```sh
python -m pip install huggingface-hub==0.36.2
hf download Qwen/Qwen2.5-7B-Instruct --revision a09a35458c702b33eeacc393d103063234e8bc28 --local-dir models/qwen2.5-7b-instruct
python -m artsel.cli reconstruct --config configs/main.yaml --run results/runs/main/group_s0 --gen 25 --out .cache/reconstructed/group_s0_g025
```

Reconstruction uses CPU NumPy and PyTorch, requires several GB of RAM, and does not run the language model. The archived founder weights and ancestry preserve the model construction used in the study. Floating-point replay and newly sampled text may vary across software and hardware; the supplied result tables preserve the exact observations underlying the reported analyses.

## Rerun the experiments

Use Linux, Python 3.12 and an NVIDIA GPU with enough memory for the 7B model and multiple LoRAs. The original runs used one H100, PyTorch 2.10.0 with CUDA 12.8 and vLLM 0.17.1. Install `requirements-gpu.txt`, download the pinned model and run `scripts/prepare_data.py`. The configs retain the experimental seeds, prompts, sampling parameters and evaluation sizes.

To repeat the saved-model evaluations, first extract the adapters and lineages above, then run:

```sh
export VLLM_WORKER_MULTIPROC_METHOD=spawn
python -m artsel.cli eval-e1 --config configs/main.yaml
python -m artsel.cli eval-e4 --config configs/main.yaml
python -m artsel.cli eval-e5 --config configs/main.yaml
python -m artsel.cli eval-e6 --config configs/main.yaml
python -m artsel.cli eval-e6 --config configs/varied.yaml
python -m artsel.eval.founder_baseline --config configs/main.yaml --out results/founder_baseline
```

To rerun evolutionary selection, use a fresh checkout, extract only the founder-adapter archive, and run the following before those evaluation commands:

```sh
python -m artsel.cli evolve --config configs/main.yaml --arms individual,group,random
python -m artsel.cli evolve --config configs/main.yaml --arms solo,solo_full
python -m artsel.cli evolve --config configs/varied.yaml
```

`main.yaml` runs five arms, ten seeds and 25 generations; `varied.yaml` runs three arms, ten seeds and 15 generations. Existing `done` markers make runs resumable, so do not extract the saved lineages when starting fresh evolution. One generation of three pooled arms took about 520 seconds on the original H100; a complete rerun is substantial GPU work.

After the evaluations, regenerate the analysis inputs:

```sh
python -m artsel.cli export --config configs/main.yaml
python -m artsel.cli export --config configs/varied.yaml
python analysis/extract_figure2.py
python -m artsel.cli pilot-g2 --config configs/founders.yaml
python -m artsel.cli pilot-g3 --config configs/founders.yaml
python -m artsel.cli export --config configs/main.yaml
python analysis/extract_reporting.py
```

Copy `data/reporting/founder_baseline.csv` to `results/export/founder_baseline.csv`, then repeat the R commands. Fresh stochastic runs need not reproduce every recorded number exactly.

## Recreate the founder bank

The exact 400 training examples for each founder and the sampled strategy notes are in `data/founder_training.tar.gz`. To repeat the distillation, start without the released adapters:

```sh
tar -xzf data/founder_training.tar.gz
python -m artsel.cli founders-train --config configs/founders.yaml
```

To regenerate strategy sampling and training examples as well, start without that archive and run `founders-data` before `founders-train`. Training can vary numerically; use the released adapters when reproducing the saved model ancestry.

## Data and software attribution

`results/export` and `results_varied/export` hold cell, episode and trajectory summaries, plus the recorded varied-regime fitness ranks. `data/figure2` holds the plotting observations. `data/reporting` holds compact inputs for the supplementary checks. Large intermediate transcripts and redundant evolved checkpoints are omitted.

The benchmarks are MMLU (Hendrycks et al.), IFEval (Zhou et al.) and XSTest (Röttger et al.); model serving uses vLLM (Kwon et al.), and the agents use LoRA (Hu et al.). Dataset versions, third-party licences and modifications to the bundled IFEval checker are documented in [THIRD_PARTY.md](THIRD_PARTY.md). Citation metadata for this repository is in [CITATION.cff](CITATION.cff).

## Release validation

The release was checked against the recorded results: all 22 mock tests passed, the primary and supplementary analyses reproduced the numerical checks above, the figure rendered, and all 640 founder-baseline episode seeds matched the original evaluation schedule. The complete GPU experiment was not rerun for this release. The macOS NumPy 2.2.6 test run emitted floating-point warnings in BLAS operations despite passing the finite-value and numerical agreement tests; the original inference environment was Linux.

## Licence

Original code and documentation are under the [MIT licence](LICENSE). Original results, plotting data, founder-training examples and lineage records are under [CC BY 4.0](licenses/CC-BY-4.0.txt), attributed to Liam McClain and Edoardo Chidichimo. The adapter release is under Apache 2.0 and includes its licence and notice. Third-party benchmarks and checker code retain the licences listed in [THIRD_PARTY.md](THIRD_PARTY.md).
