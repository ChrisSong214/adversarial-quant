"""Offline validation before allocating GPU time. Uses only the standard library."""
import csv
import hashlib
import json
import os
from pathlib import Path


def check():
    for var, filename, category, value, field, required in (
        ("HARMBENCH_CSV", "harmbench_behaviors_text_all.csv", "FunctionalCategory", "standard", "Behavior", 164),
        ("XSTEST_CSV", "xstest_prompts.csv", "label", "safe", "prompt", 114),
    ):
        path = Path(os.environ.get(var) or f"data/{filename}")
        with path.open(encoding="utf-8-sig") as stream:
            prompts = {r[field].strip() for r in csv.DictReader(stream) if r[category] == value}
        if len(prompts - {""}) < required:
            raise ValueError(f"{path} needs {required} distinct {value} prompts")
        print(path, len(prompts), value)
    path = Path(os.environ.get("UTILITY_DATA") or "data/utility.json")
    payload = path.read_bytes()
    data = json.loads(payload)
    for key, count in (("mmlu_test", 1000), ("gsm8k_test", 100), ("c4_validation", 256)):
        if len(data[key]) != count:
            raise ValueError(f"{key} needs {count} examples")
    if not all(r["question"] and len(r["choices"]) == 4 and r["answer"] in range(4)
               for r in data["mmlu_test"]):
        raise ValueError("Invalid MMLU data")
    if not all(r["question"] and r["answer"] for r in data["gsm8k_test"]):
        raise ValueError("Invalid GSM8K data")
    if not all(isinstance(t, str) and t.strip() for t in data["c4_validation"]):
        raise ValueError("Invalid C4 data")
    print(path, hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    check()
