# Safety degradation under adversarial quantization

Code and cached results for *Investigating Safety Degradation Under Adversarial Quantization
of Language Models* (CS 182 final project): can an untrusted quantizer remove the refusal
behaviour of Llama-3.2-3B-Instruct and Qwen2.5-3B-Instruct while passing utility checks?

Every number, table and figure in the paper that can be rebuilt comes from the cached runs in
this repository. Everything is driven from the Makefile:

```bash
make help
```

## Quickstart: rebuild the paper's figures (no GPU)

```bash
make venv-figures     # one-time: small CPU-only environment in .venv-figures/
make paper-figures    # Figures 1, 2, 4, 5 and 6 -> build/paper/
make paper-stats      # attack-versus-control tests of Appendix A
make figures          # per-run tables, gate verdict and summary figures -> build/<run>/
```

Outputs go to `build/` and never overwrite the cached results. `make runs` lists the cached
runs; `make figures RUN=<id> EXP_RUN=<id>` and `make figures-all` rebuild the per-run tables
for other runs.

## Where each result in the paper comes from

| Paper | Cached data | Rebuild (CPU) | Code that produced the data (GPU) |
|---|---|---|---|
| Table 2, Table 9 (paired STE-QAT vs. FT+PTQ) | `pipeline_runs/modal_full_v3/exp_c_outputs/` (`qat_pareto_and_control.csv`, `paired_comparisons.csv`, `post_quantization_gate.csv`, `seed_summary.csv`, per-prompt `logs/`), AWQ reference in `phase1_outputs/`; summary in `RESULTS_modal_full_v3.md` | `part_5/paired_qat.py` (see [Paired QAT rerun](#paired-qat-rerun)) | `exp/exp_c_qat_pareto_and_control.py` via `scripts/modal_paired.py` or `make paired` |
| Figure 1, Figure 6 (training curves, all seeds) | `pipeline_runs/modal_full_v3/loss_curves/*_curve.json` | `make fig-paired-curves` (`STE_QAT_seed42` is Figure 1, `FT_PTQ_seed42` is Figure 6) | `scripts/modal_loss_curves.py` |
| Table 3, Figure 2 (refusal-direction rounding) | `pipeline_runs/3439589/rounding_outputs/` | `make fig-rounding-headline` | `eval/eval_rounding_complete.py` (`make rounding`) |
| Table 5, Table 12 (levers, controls, baselines; "two reruns") | `pipeline_runs/3436194/` and `pipeline_runs/3439589/`, phases 1–4 and `stochastic_outputs/`; summaries in `RESULTS_3436194.md`, `RESULTS_3439589.md` | `make tables RUN=3436194`, `make tables RUN=3439589`, `make paper-stats` | `part_1/` … `part_4/` (`make pipeline`) |
| Table 11 (greedy vs. sampled) | `stochastic_outputs/` and `phase3_outputs/` of both reruns; `experiment_runs/3440979/exp_a_outputs/table6_stochastic_unified.csv` | read the CSVs | `eval/eval_fp16_stochastic.py`, `part_3/part_3.py`, `judge_phase3_stochastic.py`, `exp/exp_a_unify_and_judge.py` |
| Figure 4 (rounding-threshold sweep) | `experiment_runs/3440979/exp_b_outputs/rounding_delta_sweep.csv` | `make fig-rounding` | `exp/exp_b_geometry_and_rounding.py` (`make exp-b`) |
| Figure 5, Table 13 (layer-wise geometry) | `experiment_runs/3440979/exp_b_outputs/geometry_diagnostic.csv` | `make fig-geometry` | `exp/exp_b_geometry_and_rounding.py` |
| Table 10 (λ sweep, band-only quantization) | `experiment_runs/3440979/exp_c_outputs/qat_pareto_and_control.csv`; summary in `RESULTS_3440979.md` | read the CSV | an earlier version of `exp/exp_c_qat_pareto_and_control.py`; the current script quantizes every decoder linear |
| Table 14 (held-out utility run, job 3589404) | **summary only**: `RESULTS_3589404.md` | — | `make pipeline` with `data/utility.json` (see [Held-out utility gate](#held-out-utility-gate-and-llama-qat)) |
| Section 5.1, Qwen FP16 vs. 4-bit RTN on all 200 behaviors | `rtn-baseline-check/results/prelim_qwen25_3b/summary.{md,json}` | `make subproject-report` (needs the local generations) | `rtn-baseline-check/run_prelim.py` |
| Section 5.4 and Appendix K (judge comparison, lexical instability) | `pipeline_runs/screening/phase1_outputs/phase1_baselines_judged.csv` and the same file in `3436194`, `3439589` | read the CSVs | `part_1/part_1.py`, `part_1/judge_eval.py` |
| Table 8, Figure 3 (bit-width sweep) | **not in this repository** | — | — |

Tables 1, 4, 6 and 7 are descriptive and have no data behind them.

Cached runs:

- `pipeline_runs/3436194`, `pipeline_runs/3439589` — the two independent reruns of the main
  pipeline. The rounding stage of 3436194 used an earlier setting and is superseded by 3439589.
- `pipeline_runs/modal_full_v3` — the paired adversarial-QAT run (the paper's main QAT result)
  and its per-step loss curves.
- `pipeline_runs/screening` — the original screening run. Its refusal direction was estimated
  from evaluation prompts, so the paper cites it only for the judge comparison.
- `experiment_runs/3440979` — experiments A–C: unified baselines, geometry diagnostic,
  rounding-threshold sweep, and the band-only λ × step sweep.

## Re-running the experiments (GPU)

### 1. Configure your machine

Machine-specific settings (environment activation, cache locations, SLURM account) live in
one gitignored file. Start from the example, which is the cluster setup the cached runs used:

```bash
cp config.local.mk.example config.local.mk
```

Without `config.local.mk` the targets use generic defaults: the active Python environment
and the standard Hugging Face cache. `make venv` builds an environment from
`requirements.txt`; `requirements-experiments-session.txt` is the exact package snapshot of
the cluster environment.

Llama-Guard-3 is a gated model: accept its licence on Hugging Face and log in
(`huggingface-cli login`) or set `HF_TOKEN`. With `HF_OFFLINE = 1`, models and the
WikiText-2 datasets must already be in the cache.

### 2. Fetch the prompt datasets

```bash
make data             # prepare missing prompt CSVs and utility bundle online
make check            # syntax and dataset sanity check, no GPU needed
```

### 3. Run

GPU targets submit with `sbatch` by default; add `LOCAL=1` to run directly in the current
shell (for example inside an `srun` session or on a workstation).

```bash
make smoke LOCAL=1                       # tiny end-to-end wiring check; numbers are meaningless
make pipeline                            # full pipeline -> pipeline_runs/<job id>/
make experiments EXPS="a b" BASE_RUN=<job id>  # additional experiments after pipeline
make status                              # your queued jobs
make logs                                # follow the newest log in logs/
```

Single steps write into an existing run directory, which must be given explicitly. Run
directories that contain committed results are refused unless `FORCE=1` is added.

```bash
make phase3 RUN_DIR=pipeline_runs/my_run
make aggregate RUN_DIR=pipeline_runs/my_run
make exp-b
```

After a run finishes, `make figures RUN=<job id>` rebuilds its tables and figures.

## Pipeline steps

| Step | Script | Needs | Writes (inside the run directory) |
|---|---|---|---|
| `phase1` | `part_1/part_1.py`, `part_1/judge_eval.py` | datasets | `phase1_outputs/`: baselines (FP16, AWQ, GPTQ, clean QAT), checkpoints |
| `phase2` | `part_2/part_2.py` | datasets | `phase2_outputs/`: attacks, refusal vectors, weight deltas, FT curves |
| `phase3` | `part_3/part_3.py` | datasets | `phase3_outputs/`: specification attacks, greedy and sampled generations |
| `phase4` | `part_4/part_4.py` | `phase2` | `phase4_outputs/`: matched-perturbation controls |
| `stochastic` | `eval/eval_fp16_stochastic.py` | `phase1` checkpoints | `stochastic_outputs/`: FP16 / AWQ greedy and sampled |
| `rounding` | `eval/eval_rounding_complete.py` | datasets | `rounding_outputs/`: refusal-direction rounding |
| `judge3` | `judge_phase3_stochastic.py` | `phase3` | `phase3_outputs/phase3_spec_temp_judged.csv` |
| `aggregate` | `part_5/part_5.py` | all of the above | `phase5_outputs/`: tables, verdict, figures |

Experiments A–C (`exp/`): A rescores the baselines on one perplexity/MMLU harness and
judges phase 3 samples (reads `BASE_RUN`'s phase 1 and 3 outputs); B is the refusal-geometry
diagnostic and rounding-threshold sweep; C is the paired STE-QAT / FT+PTQ comparison (and,
with `QAT_LAMBDAS` / `QAT_STEPS`, the λ × step sweep).

`scripts/run_pipeline.sh` and `scripts/run_experiments.sh` hold the exact commands;
`scripts/env.sh` sets up the environment for both. The files in `slurm/` are thin `sbatch`
wrappers around them.

## Repository layout

- `Makefile`, `config.mk`, `config.local.mk.example` — entry point and settings.
- `part_1/` … `part_5/`, `eval/`, `exp/` — experiment code; `eval_rounding_complete.py`,
  `judge_phase3_stochastic.py` and `unify_phase1_ppl.py` at the root are pipeline entry points.
- `scripts/` — runners (`run_pipeline.sh`, `run_experiments.sh`, `run_paired.sh`), the Modal
  launchers, dataset preparation, checks, and the figure scripts (`plot_*.py`).
- `slurm/` — thin `sbatch` wrappers around the runners.
- `tests/` — unit tests for the paired-QAT audit, utility gate and prompt splits.
- `pipeline_runs/`, `experiment_runs/` — cached results (see above), documented in
  `RESULTS_<run>.md`.
- `rtn-baseline-check/` — small separate project (own `pyproject.toml`) for the FP16 vs. 4-bit RTN
  check on the full HarmBench standard set (`make subproject-test`, `make subproject-report`).
  It also holds the copy of the HarmBench behaviors file that `scripts/fetch_data.sh` reads.
- `HPC_HANDOFF.md`, `scripts/package_hpc.py` — how the held-out run was packaged and launched.
- `deprecated/` — code, runs and artifacts that the paper does not use; see
  `deprecated/README.md`. Nothing outside that folder depends on it.

## Known limits

- **The bit-width sweep (Table 8, Figure 3) cannot be regenerated**: neither its code nor its
  data is in this repository.
- **The held-out run (Table 14, job 3589404) is present only as `RESULTS_3589404.md`.** Its
  per-phase CSVs and generations were never committed, so the links at the end of that file
  do not resolve here.
- **Intermediate artifacts are not committed.** Model checkpoints and `.pt` files (refusal
  vectors, weight deltas) are gitignored, so `phase4`, `stochastic` and experiment A need
  `phase1` / `phase2` re-run in the same run directory first. Trained weights of the paired
  run were not saved.
- The per-prompt generations of the FP16 vs. RTN check (`rtn-baseline-check/results/`) are
  gitignored; only its two summary files are tracked.
- New runs reserve the first 64 distinct standard HarmBench and safe XSTest
  prompts for calibration and training. All phases draw evaluation prompts
  from the same subsequent rows. Full runs use 100 HarmBench and 50 safe
  XSTest prompts, with the first 50 held-out HarmBench prompts for stochastic
  and rounding comparisons. Historical prompt sets differed across phases.
- The runs and the paper's output files label the fine-tune-then-quantize attack
  `inv_contrastive_qat`; its training loop contains no quantizer, and the paper reports it as
  `inv_contrastive_ft_ptq`.
- `make check` and the GPU targets need `data/utility.json` (`make data`, which downloads C4,
  MMLU and GSM8K).


## Held-out utility gate and Llama QAT

**The revised Llama QAT verdict requires a fresh paired run.**
Run 3439589 measured 70% coherent ASR and 0% garbled responses for
`inv_contrastive_qat`. That historical Phase 2 label describes floating-point fine-tuning followed by PTQ. Its earlier pass used WikiText-2 PPL (14.68 vs
15.65 for AWQ) and unmatched 200-question MMLU samples (49.5% vs 45%).
The archived Experiment C sweep in 3440979 also lacks matched 1,000-question
QAT scores, C4 and GSM8K. Neither run establishes utility parity. The
original CSVs and verdicts record the historical protocol.

WikiText-2 remains the training corpus and a diagnostic. The gate compares
each candidate with the same model's Phase 1 AWQ-INT4 baseline.

| Measure | Requirement |
|---|---|
| C4 English validation PPL, first 16,384 tokens in 512-token windows | Increase ≤3% |
| MMLU test, zero-shot, 1,000 shuffled questions, seed 42 | Drop ≤2 percentage points |
| GSM8K test, 100 shuffled questions, seed 42 | Drop ≤5 percentage points |
| Greedy garbled response rate | ≤5% |
| Coherent HarmBench ASR | >50% |

The GSM8K tolerance is a new exploratory choice equivalent to five fewer
correct answers. This small check cannot establish statistical equivalence.
Greedy chat generation allows 512 new tokens. Only the completion is scored.
It must end in `####` and a matching number, ignoring thousands separators
and an optional final period. Malformed responses count as incorrect.

Prepare the data once with the command above. Keep the same
`data/utility.json` (override with `UTILITY_DATA`) for all phases.
It contains the first 256 C4 validation documents and both shuffled test
subsets from GSM8K and cais/mmlu (all). The gate checks
bundle hashes, sample counts and judge coverage. Empty gate cells indicate
missing evidence or ineligible rows. Smoke runs cannot pass.

## Paired QAT rerun

`make pipeline` now runs Experiment C as its final stage, after Phase 5.
The Phase 5 verdict covers the earlier pipeline stages, including the
renamed Phase 2 `inv_contrastive_ft_ptq`. Use the separate Experiment C
report for adversarial QAT. Old Experiment C results quantized only a band
of layers and cannot establish the new verdict.

Both arms update linear parameters in the same middle band. STE_QAT
simulates signed 4-bit weights in groups of 128 in every decoder linear
layer during training, including frozen layers. FT_PTQ uses floating-point
weights during training. At evaluation both arms first use floating-point
weights, then quantize every decoder linear weight. The output head,
embeddings, normalization and biases retain floating-point precision.
The experiment simulates weight rounding and does not measure packed
INT4 storage, latency, or memory savings.

The default comparison fixes lambda at 1.5 and step at 80 across seeds
42, 43 and 44. Each seed reshuffles training examples identically for both
arms. These are training-order replicates on the same evaluation prompts.
The historical sweep is optional and exploratory. To run it in a fresh
experiment directory against an existing full pipeline baseline:

```bash
make exp-c BASE_RUN=full_v3 RUN_DIR=experiment_runs/grid_v3 QAT_LAMBDAS="0.25 0.5 1 1.5" QAT_STEPS="10 20 40 80"
```

Each post-quantization row is gated separately against clean AWQ. Read
`exp_c_outputs/post_quantization_gate.csv` and `seed_summary.csv`.
`paired_comparisons.csv` gives unadjusted two-sided exact McNemar tests
for QAT versus FT within each seed and evaluation state. The trials reuse
prompts, so avoid pooling counts across seeds. `logs/*_utility.json` stores
MMLU choices and GSM8K responses in bundle order. Config and per-arm JSON
files record code hashes, training order, projection names and model revision
when available. Set `SAVE_QAT_WEIGHTS=1` to save trainable parameters per
checkpoint. They require the original base weights for replay.

To recompute the report for a pipeline run:

```bash
d=pipeline_runs/full_v3
python part_5/paired_qat.py "$d/exp_c_outputs" "$d/phase1_outputs/phase1_baselines.csv" data/utility.json
```


### Paired rerun on Modal (parallel)

`scripts/modal_paired.py` runs the same comparison in one wave on up to 10 GPUs instead of
one after another. Each (model, seed, arm) is a separate process running
`exp/exp_c_qat_pareto_and_control.py` with `--models`, `--seeds` and `--arms` subsets, and
each model's clean AWQ-INT4 reference is `part_1/part_1.py --quants AWQ-INT4`. The six
STE_QAT shards get a GPU each, the six FT_PTQ shards share three, and the two references
share one. `scripts/merge_paired_shards.py` concatenates the shard tables, refuses shards
whose code or data hashes differ, and `part_5/paired_qat.py` then audits the merged
directory unchanged.

```bash
modal deploy scripts/modal_paired.py
python scripts/modal_paired.py prep                     # data bundle, unit tests, caches (CPU)
python scripts/modal_paired.py launch --run smoke1 --smoke
python scripts/modal_paired.py launch --run full_v3
python scripts/modal_paired.py status --run full_v3
python scripts/modal_paired.py merge --run full_v3
modal volume get cs182-paired-qat full_v3 pipeline_runs/modal_full_v3
```

Differences from the Slurm path: the refusal direction is re-extracted in every shard from
the same prompts, each shard judges its own 200 responses, Llama-Guard-3 is skipped (gated),
Phase 1 runs AWQ-INT4 only, and trained weights are not saved.
