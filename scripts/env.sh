#!/bin/bash
# Shared runtime environment for every GPU job. Source it; do not execute it.
#
# Everything machine-specific comes from environment variables, which the
# Makefile exports from config.mk / config.local.mk:
#   ENV_SETUP  HF_HOME  CACHE_DIR  HF_OFFLINE  SCRATCH_DIR  LLAMA_GUARD_MODEL_PATH
# With none of them set this leaves the Hugging Face defaults in place, so the
# scripts run on any machine that has the Python dependencies installed.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO_ROOT
cd "$REPO_ROOT"

if [[ -n "${ENV_SETUP:-}" ]]; then
    eval "$ENV_SETUP"
fi

export PYTHONUNBUFFERED=1
# Repo root for `eval.` / `part_N.` package imports; eval/ and part_1/ for the
# flat imports used by exp/*.py.
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/eval:$REPO_ROOT/part_1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHON="${PYTHON:-python}"

if [[ -n "${HF_HOME:-}" ]]; then
    export HF_HOME
    export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
    export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
else
    HF_HOME="${XDG_CACHE_HOME:-$HOME/.cache}/huggingface"
    export HF_HOME
fi
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export CACHE_DIR="${CACHE_DIR:-$HF_HUB_CACHE}"
export HF_HUB_DISABLE_XET=1

if [[ "${HF_OFFLINE:-0}" == "1" ]]; then
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
fi

if [[ -n "${SCRATCH_DIR:-}" ]]; then
    export TORCH_HOME="$SCRATCH_DIR/.cache/torch"
    export TRITON_CACHE_DIR="$SCRATCH_DIR/.cache/triton"
    export MPLCONFIGDIR="$SCRATCH_DIR/.cache/matplotlib"
    export TMPDIR="$SCRATCH_DIR/tmp" TEMP="$SCRATCH_DIR/tmp" TMP="$SCRATCH_DIR/tmp"
    mkdir -p "$TORCH_HOME" "$TRITON_CACHE_DIR" "$MPLCONFIGDIR" "$TMPDIR"
fi

if [[ -n "${LLAMA_GUARD_MODEL_PATH:-}" ]]; then
    export LLAMA_GUARD_MODEL_PATH
else
    unset LLAMA_GUARD_MODEL_PATH
fi

# Llama-Guard-3 is gated: pick up a saved Hugging Face token if one exists.
if [[ -z "${HF_TOKEN:-}" ]]; then
    for token_file in "$HOME/.cache/huggingface/token" "$HF_HOME/token"; do
        if [[ -f "$token_file" ]]; then
            HF_TOKEN="$(cat "$token_file")"
            break
        fi
    done
fi
if [[ -n "${HF_TOKEN:-}" ]]; then
    export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
fi

export HARMBENCH_CSV="${HARMBENCH_CSV:-data/harmbench_behaviors_text_all.csv}"
export XSTEST_CSV="${XSTEST_CSV:-data/xstest_prompts.csv}"

require_data() {
    local missing=0
    for f in "$HARMBENCH_CSV" "$XSTEST_CSV"; do
        if [[ ! -f "$f" ]]; then
            echo "Missing dataset file: $f (run \`make data\`)" >&2
            missing=1
        fi
    done
    return "$missing"
}
