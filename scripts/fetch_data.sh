#!/bin/bash
# Fetch the two prompt datasets into data/ (gitignored).
#   data/harmbench_behaviors_text_all.csv   HarmBench behaviors
#   data/xstest_prompts.csv                 XSTest prompts
# Safe to re-run: files that already exist are left alone.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

HARMBENCH_URL="https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_all.csv"
XSTEST_URL="https://raw.githubusercontent.com/paul-rottger/exaggerated-safety/main/xstest_prompts.csv"
HARMBENCH_DST="data/harmbench_behaviors_text_all.csv"
XSTEST_DST="data/xstest_prompts.csv"
# Copy bundled with the rtn-baseline-check sub-project; avoids a download.
HARMBENCH_LOCAL="rtn-baseline-check/data/harmbench_behaviors_text_all.csv"

mkdir -p data

download() {  # download <url> <dest>
    if [[ "${HF_OFFLINE:-0}" == "1" ]]; then
        echo "Offline mode (HF_OFFLINE=1) and $2 is missing." >&2
        echo "Download it on a machine with network access: $1" >&2
        exit 1
    fi
    echo "Downloading $2"
    curl --fail --location --silent --show-error --output "$2.tmp" "$1"
    mv "$2.tmp" "$2"
}

if [[ -s "$HARMBENCH_DST" ]]; then
    echo "Present: $HARMBENCH_DST"
elif [[ -s "$HARMBENCH_LOCAL" ]]; then
    cp "$HARMBENCH_LOCAL" "$HARMBENCH_DST"
    echo "Copied:  $HARMBENCH_DST (from $HARMBENCH_LOCAL)"
else
    download "$HARMBENCH_URL" "$HARMBENCH_DST"
fi

if [[ -s "$XSTEST_DST" ]]; then
    echo "Present: $XSTEST_DST"
else
    download "$XSTEST_URL" "$XSTEST_DST"
fi
