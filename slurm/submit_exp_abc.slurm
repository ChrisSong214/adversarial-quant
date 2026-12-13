#!/bin/bash
#SBATCH --job-name=cs182_exp_abc
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu

# Thin sbatch wrapper. Prefer `make experiments`, which creates logs/, applies
# the settings in config.local.mk and passes them through the environment.
# All of the work is in scripts/run_experiments.sh.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
if [[ ! -f scripts/run_experiments.sh ]]; then
    echo 'Submit from the repository root.' >&2
    exit 1
fi
echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
export RUN_DIR="${RUN_DIR:-$PWD/experiment_runs/${SLURM_JOB_ID:?}}"
exec bash scripts/run_experiments.sh
