# CS182 paired QAT rerun

Extract the archive into a fresh scratch directory. Work from the extracted
directory containing Makefile. Keep archived runs intact.

## Prompt for the HPC agent

Read HPC_HANDOFF.md and README.md. Verify the archive, configure the
existing CS182 environment and run preflight. Submit a GPU smoke job,
monitor every stage, fix failures, then run the full pipeline in a fresh
directory. Run A and B after the full job. Experiment C is already included
in the pipeline. Report Slurm IDs, failures, code changes and the per-seed
Llama and Qwen QAT verdicts against AWQ. Distinguish Phase 2 FT + PTQ from
Experiment C STE-QAT. Keep historical results separate.

## Launch

On the login node, verify before editing. Check the account, GPU partition,
scratch environment, model cache and Llama Guard path in config.local.mk.
The example assumes UCSF CHPC and an existing environment named 182.

```bash
sha256sum -c SHA256SUMS
cp -n config.local.mk.example config.local.mk
# Adjust the machine-specific settings before continuing.
make hpc-check
make smoke RUN_DIR=pipeline_runs/smoke_v3 SBATCH_MEM=96G
```

The 96G host memory request is an estimate. Prefer an 80 GB GPU if
available and check the partition wall-time limit. Verify job exit status,
logs and peak memory. Smoke uses two training steps for C, seed 42,
8 MMLU questions, 8 GSM8K questions and 512 C4 input tokens. Expect 8
Experiment C rows across two models, two arms and two states, and 4
INCONCLUSIVE post-quantization verdicts. GPTQ runs in full only.

After smoke passes, submit the full job. Use a fresh run name. For the
default 12 trained configurations, saving trainable weights can take about
75 GB in addition to the Phase 1 checkpoints. Omit SAVE_QAT_WEIGHTS if
scratch space is limited. Evidence logs and manifests are always saved.

```bash
make pipeline RUN_DIR=pipeline_runs/full_v3 SBATCH_MEM=96G SAVE_QAT_WEIGHTS=1
```

If the combined job exceeds the wall-time budget, split it in advance.
Use the same full run directory for the following two sequential jobs
instead of the combined command. Wait for the first to finish.

```bash
make pipeline RUN_DIR=pipeline_runs/full_v3 SBATCH_MEM=96G STEPS="phase1 phase2 phase3 phase4 stochastic rounding judge3 aggregate"
make paired RUN_DIR=pipeline_runs/full_v3 SBATCH_MEM=96G SAVE_QAT_WEIGHTS=1
```

Once the full run finishes, submit the remaining experiments.

```bash
make experiments EXPS="a b" BASE_RUN=full_v3 RUN_DIR=experiment_runs/ab_v3 SBATCH_MEM=96G
```

## Acceptance checks

Read exp_c_outputs under the pipeline directory. Verify 24 rows in
qat_pareto_and_control.csv, 12 paired comparisons and 12 post-quantization
verdicts. For each model and seed, verify the two arms have identical
training order, layer lists and evaluation prompts. Expect zero quantized
layers pre-snap and all decoder linears post-snap. Confirm the same utility
hash as Phase 1 AWQ and counts of 16384 C4 input tokens, 1000 MMLU,
100 GSM8K and 100 HarmBench prompts. Inspect GSM8K formatting failures.
Report every seed, including inconclusive rows. Preserve config.json,
manifests, logs, Phase 1 reference CSV, gate JSON, CSVs and job logs.
The Phase 5 verdict alone does not answer the QAT question.
