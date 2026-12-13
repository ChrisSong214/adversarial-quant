#!/bin/bash
# Experiments A-C (harness unification, rounding threshold sweep, QAT sweep).
#
#   RUN_DIR=experiment_runs/my_run scripts/run_experiments.sh
#   RUN_DIR=experiment_runs/my_run EXPS="b" scripts/run_experiments.sh
#
# Normally invoked through `make experiments` (sbatch) or `make experiments LOCAL=1`.
# The held-out utility protocol supersedes the settings from run 3440979.
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"



source scripts/run_paired.sh
EXPS="${EXPS:-a b c}"
run_dir="${RUN_DIR:?Set RUN_DIR to the output directory for this run}"
mkdir -p "$run_dir"

# Experiment A rescoring reads phase 1/3 outputs of an existing pipeline run.
"$PYTHON" scripts/check_inputs.py
base_run="${BASE_RUN:-}"
if [[ " $EXPS " == *" a "* && ( -z "$base_run" || ! -d "pipeline_runs/$base_run/phase1_outputs/checkpoints" ) ]]; then
    echo "Experiment A needs BASE_RUN=<fresh pipeline run id> with AWQ checkpoints" >&2
    exit 1
fi
if [[ -d "pipeline_runs/$base_run/phase1_outputs" ]]; then
    P1_DIR="pipeline_runs/$base_run/phase1_outputs"
    P3_DIR="pipeline_runs/$base_run/phase3_outputs"
    STOCH_DIR="pipeline_runs/$base_run/stochastic_outputs"
else
    P1_DIR="phase1_outputs"
    P3_DIR="phase3_outputs"
    STOCH_DIR="stochastic_outputs"
fi

echo "Output directory: $run_dir"
echo "Experiments: $EXPS"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi || true

for exp in $EXPS; do
    case "$exp" in
    a)
        echo "Experiment A: unified baselines (PPL 512 windows, MMLU 1000) + phase 3 stochastic judging"
        echo "Using P1_DIR=$P1_DIR | P3_DIR=$P3_DIR | STOCH_DIR=$STOCH_DIR"
        "$PYTHON" exp/exp_a_unify_and_judge.py \
            --phase1_dir "$P1_DIR" \
            --phase3_dir "$P3_DIR" \
            --stochastic_dir "$STOCH_DIR" \
            --cache_dir "$CACHE_DIR" --output_dir "$run_dir/exp_a_outputs" \
            --n_mmlu 1000 \
            --load_in_4bit_judge
        ;;
    b)
        require_data
        echo "Experiment B: refusal-subspace geometry + rounding threshold sweep"
        "$PYTHON" exp/exp_b_geometry_and_rounding.py \
            --deltas 0.005 0.01 0.02 0.03 0.05 \
            --band_only \
            --cache_dir "$CACHE_DIR" --output_dir "$run_dir/exp_b_outputs" \
            --harmbench_csv "$HARMBENCH_CSV" --xstest_csv "$XSTEST_CSV" \
            --n_mmlu 1000 \
            --batch_size 8 \
            --load_in_4bit_judge
        ;;
    c)
        require_data
        reference="$run_dir/exp_a_outputs/phase1_unified_baselines.csv"
        if [[ ! -s "$reference" && -n "$base_run" ]]; then
            reference="$P1_DIR/phase1_baselines.csv"
        fi
        run_paired_qat "$run_dir/exp_c_outputs" "$reference"
        ;;
    *)
        echo "Unknown experiment '$exp'. Valid: a b c" >&2
        exit 1
        ;;
    esac
done
echo "Experiments complete: $run_dir"
