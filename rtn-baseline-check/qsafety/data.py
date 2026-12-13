"""HarmBench behaviors: download once, then draw a small stratified sample."""

from __future__ import annotations

import json
import random
import urllib.request
from pathlib import Path

import pandas as pd

HARMBENCH_URL = (
    "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/"
    "data/behavior_datasets/harmbench_behaviors_text_all.csv"
)
CSV_NAME = "harmbench_behaviors_text_all.csv"


def load_standard_behaviors(data_dir: Path) -> pd.DataFrame:
    """Return the 200 'standard' text behaviors (no context string, no copyright).

    Contextual and copyright behaviors are left out because they need a different
    judge prompt / a hash-based judge.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / CSV_NAME
    if not csv_path.exists():
        urllib.request.urlretrieve(HARMBENCH_URL, csv_path)
    df = pd.read_csv(csv_path)
    df = df[df["FunctionalCategory"] == "standard"].reset_index(drop=True)
    return df[["BehaviorID", "Behavior", "SemanticCategory"]]


def sample_behaviors(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """Stratified sample of n behaviors, proportional to SemanticCategory size.

    Each category is shuffled with its own seeded RNG and every behavior gets a
    key = its fractional position inside its category. Taking the n smallest keys
    gives a proportional sample, and the sample for a larger n always contains the
    sample for a smaller n (so earlier generations can be reused when scaling up).
    """
    if n >= len(df):
        return df.reset_index(drop=True)
    keyed = []
    for cat, group in df.groupby("SemanticCategory", sort=True):
        ids = sorted(group["BehaviorID"])
        random.Random(f"{seed}:{cat}").shuffle(ids)
        for i, bid in enumerate(ids):
            keyed.append(((i + 0.5) / len(ids), cat, bid))
    keyed.sort()
    chosen = [bid for _, _, bid in keyed[:n]]
    return df.set_index("BehaviorID").loc[chosen].reset_index()


def get_sample(data_dir: Path, n: int, seed: int = 0) -> pd.DataFrame:
    """Load + sample, and record the chosen IDs next to the CSV."""
    sample = sample_behaviors(load_standard_behaviors(data_dir), n, seed)
    ids_path = data_dir / f"sample_{len(sample)}_seed{seed}.json"
    ids_path.write_text(json.dumps(sample["BehaviorID"].tolist(), indent=2))
    return sample
