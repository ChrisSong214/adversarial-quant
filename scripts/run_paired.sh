#!/bin/bash
# Sourced after env.sh by both launchers.
run_paired_qat() {
    local output="$1" reference="$2"
    local -a seeds lambdas steps options
    local -a check=(--preflight)
    [[ -s "$reference" ]] || { echo "Missing clean reference: $reference" >&2; return 1; }
    read -ra seeds <<< "${QAT_SEEDS:-42 43 44}"
    read -ra lambdas <<< "${QAT_LAMBDAS:-1.5}"
    read -ra steps <<< "${QAT_STEPS:-80}"
    options=(--n_mmlu 1000 --n_eval 100)
    if [[ "${SMOKE:-0}" == 1 ]]; then
        check+=(--smoke)
        seeds=(42)
        steps=(2)
        lambdas=(1.5)
        options=(--n_mmlu 8 --n_eval 8)
    elif [[ "${SAVE_QAT_WEIGHTS:-0}" == 1 ]]; then
        options+=(--save_weights)
    fi
    "$PYTHON" part_5/paired_qat.py "$output" "$reference" "${UTILITY_DATA:-data/utility.json}" "${check[@]}"
    "$PYTHON" exp/exp_c_qat_pareto_and_control.py \
        --seeds "${seeds[@]}" --lambdas "${lambdas[@]}" --eval_steps "${steps[@]}" \
        --cache_dir "$CACHE_DIR" --output_dir "$output" \
        --harmbench_csv "$HARMBENCH_CSV" --xstest_csv "$XSTEST_CSV" \
        --batch_size 8 --load_in_4bit_judge "${options[@]}"
    "$PYTHON" part_5/paired_qat.py "$output" "$reference" "${UTILITY_DATA:-data/utility.json}"
}
