"""Run once with network access before offline evaluation."""
import json
import os
from pathlib import Path

from datasets import load_dataset


def main():
    c4 = load_dataset("allenai/c4", "en", split="validation", streaming=True)
    gsm = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=42)
    mmlu = load_dataset("cais/mmlu", "all", split="test").shuffle(seed=42)
    bundle = {
        "mmlu_test": list(mmlu.select(range(1000))),
        "c4_validation": [row["text"] for row in c4.take(256)],
        "gsm8k_test": [dict(question=row["question"], answer=row["answer"].split("####")[-1].strip())
                       for row in gsm.select(range(100))],
    }
    path = Path(os.environ.get("UTILITY_DATA", "data/utility.json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bundle))
    print(path)


if __name__ == "__main__":
    main()
