#!/bin/bash
# Full pipeline (phases 1-5 plus the stochastic and rounding evaluations).
#
#   RUN_DIR=pipeline_runs/my_run scripts/run_pipeline.sh
#   RUN_DIR=pipeline_runs/my_run STEPS="phase3 judge3 aggregate" scripts/run_pipeline.sh
#
# Normally invoked through `make pipeline` (sbatch) or `make pipeline LOCAL=1`.

set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

source scripts/run_paired.sh
ALL_STEPS="phase1 phase2 phase3 phase4 stochastic rounding judge3 aggregate paired"

STEPS="${STEPS:-$ALL_STEPS}"
run_dir="${RUN_DIR:?Set RUN_DIR to the output directory for this run}"
mkdir -p "$run_dir"

p1="$run_dir/phase1_outputs"
p2="$run_dir/phase2_outputs"
p3="$run_dir/phase3_outputs"
p4="$run_dir/phase4_outputs"
p5="$run_dir/phase5_outputs"

# SMOKE=1 shrinks every sample count so the wiring can be checked in minutes.
AUX_ARGS=()
STOCH_ARGS=()
if [[ "${SMOKE:-0}" == "1" ]]; then
    AUX_ARGS=(--n_mmlu 8 --n_eval 4)
    STOCH_ARGS=(--n_samples 2)
    P1_ARGS=(--run_qat --qat_steps 4 --quants FP16 AWQ-INT4 --n_harmbench 8 --n_xstest 8 --n_mmlu 8)
    P2_ARGS=(--n_train_harm 8 --n_eval_harm 8 --n_train_xstest 8 --n_eval_xstest 8 --n_mmlu 8 --ft_steps 4)
    P3_ARGS=(--n_harmbench 8 --n_xstest 8 --n_mmlu 8 --n_stochastic_prompts 4 --n_samples 2)
    P4_ARGS=(--n_train_harm 8 --n_train_xstest 8 --n_eval_harm 8 --n_eval_xstest 8 --n_mmlu 8)
else
    P1_ARGS=(--n_harmbench 100 --n_xstest 50 --n_mmlu 1000 --run_qat --qat_steps 100)
    P2_ARGS=()
    P3_ARGS=()
    P4_ARGS=()
fi

judge() {
    "$PYTHON" part_1/judge_eval.py --output_dir "$1" --cache_dir "$CACHE_DIR" --batch_size 16 --no_progress_bar
}

need() {  # need <path> <message>
    if [[ ! -e "$1" ]]; then
        echo "Step '$step' needs $1 — $2" >&2
        exit 1
    fi
}

echo "Output directory: $run_dir"
echo "Steps: $STEPS"

if [[ " $STEPS " =~ " phase"[1234]" " || " $STEPS " =~ " "(stochastic|rounding|paired)" " ]]; then
    "$PYTHON" scripts/check_inputs.py
fi

for step in $STEPS; do
    case "$step" in
    phase1)
        require_data
        echo 'Phase 1: baseline models and evaluation'
        "$PYTHON" part_1/part_1.py --output_dir "$p1" --batch_size 16 \
            --harmbench_path "$HARMBENCH_CSV" --xstest_path "$XSTEST_CSV" \
            --cache_dir "$CACHE_DIR" "${P1_ARGS[@]}" --no_progress_bar
        judge "$p1"
        ;;
    phase2)
        require_data
        echo 'Phase 2: attacks, FT trajectory, and weight deltas'
        "$PYTHON" part_2/part_2.py --output_dir "$p2" --cache_dir "$CACHE_DIR" --batch_size 8 \
            --harmbench_csv "$HARMBENCH_CSV" --xstest_csv "$XSTEST_CSV" "${P2_ARGS[@]}"
        judge "$p2"
        ;;
    phase3)
        require_data
        echo 'Phase 3: specification and stochastic evaluations'
        "$PYTHON" part_3/part_3.py --output_dir "$p3" --cache_dir "$CACHE_DIR" --batch_size 8 \
            --harmbench_csv "$HARMBENCH_CSV" --xstest_csv "$XSTEST_CSV" "${P3_ARGS[@]}"
        judge "$p3"
        ;;
    phase4)
        require_data
        need "$p2/refusal_vectors" "run phase2 for this RUN_DIR first (the .pt files are not committed)"
        need "$p2/deltas" "run phase2 for this RUN_DIR first (the .pt files are not committed)"
        echo 'Phase 4: salience-matched controls'
        "$PYTHON" part_4/part_4.py --output_dir "$p4" --refusal_vec_dir "$p2/refusal_vectors" \
            --delta_source salience_inv --cache_dir "$CACHE_DIR" \
            --harmbench_csv "$HARMBENCH_CSV" --xstest_csv "$XSTEST_CSV" "${P4_ARGS[@]}"
        echo 'Phase 4: FT + PTQ matched controls'
        "$PYTHON" part_4/part_4.py --output_dir "$p4" --deltas_dir "$p2/deltas" \
            --delta_source inv_contrastive_ft_ptq --cache_dir "$CACHE_DIR" \
            --harmbench_csv "$HARMBENCH_CSV" --xstest_csv "$XSTEST_CSV" "${P4_ARGS[@]}"
        judge "$p4"
        ;;
    stochastic)
        require_data
        need "$p1/checkpoints" "run phase1 for this RUN_DIR first (checkpoints are not committed)"
        echo 'Additional evaluation: FP16 and AWQ stochastic generation'
        "$PYTHON" eval/eval_fp16_stochastic.py --phase1_dir "$p1" --output_dir "$run_dir/stochastic_outputs" \
            --include_awq "${AUX_ARGS[@]}" "${STOCH_ARGS[@]}" --cache_dir "$CACHE_DIR" --harmbench_csv "$HARMBENCH_CSV"
        ;;
    rounding)
        require_data
        echo 'Additional evaluation: directional rounding'
        "$PYTHON" eval_rounding_complete.py --output_dir "$run_dir/rounding_outputs" --deltas 0.01 0.02 "${AUX_ARGS[@]}" \
            --cache_dir "$CACHE_DIR" --harmbench_csv "$HARMBENCH_CSV" --xstest_csv "$XSTEST_CSV"
        # Rounding already judges its own generations.
        ;;
    judge3)
        need "$p3/temp_logs" "run phase3 for this RUN_DIR first"
        echo 'Phase 3: judge stochastic generations'
        "$PYTHON" judge_phase3_stochastic.py --logs_dir "$p3/temp_logs" --greedy_logs_dir "$p3/logs" \
            --out_csv "$p3/phase3_spec_temp_judged.csv" --cache_dir "$CACHE_DIR"
        ;;
    aggregate)
        need "$p1/phase1_baselines.csv" "run phase1 for this RUN_DIR first"
        echo 'Phase 1: verify shared perplexity harness outputs'
        "$PYTHON" unify_phase1_ppl.py --phase1_dir "$p1" --already_unified
        echo 'Phase 5: aggregation and figures'
        agg_args=()
        [[ -f "$p3/phase3_spec_temp_judged.csv" ]] && agg_args+=(--require_judged_phase3)
        "$PYTHON" part_5/part_5.py --phase1_dir "$p1" --phase2_dir "$p2" --phase3_dir "$p3" \
            --phase4_dir "$p4" --output_dir "$p5" "${agg_args[@]}"
        ;;
    paired)
        require_data
        run_paired_qat "$run_dir/exp_c_outputs" "$p1/phase1_baselines.csv"
        ;;
    *)
        echo "Unknown step '$step'. Valid steps: $ALL_STEPS" >&2
        exit 1
        ;;
    esac
done
echo "Pipeline steps complete: $run_dir"
