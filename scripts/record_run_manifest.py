#!/usr/bin/env python3
"""Record reproducibility information without collecting environment secrets."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import uuid


def command(*args):
    try:
        return subprocess.run(args, check=True, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def file_info(path):
    p = Path(path)
    if not p.is_file():
        return {"path": str(p), "sha256": None}
    digest = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(p.resolve()), "sha256": digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    for flag in ("output-dir", "kind", "selection", "harmbench", "xstest"):
        parser.add_argument("--" + flag, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    status = command("git", "-C", str(root), "status", "--porcelain")
    info = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "kind": args.kind, "selection": args.selection,
        "git_commit": command("git", "-C", str(root), "rev-parse", "HEAD"),
        "git_status_porcelain": status,
        "git_diff_sha256": None,
        "python": sys.executable, "python_version": sys.version,
        "platform": platform.platform(),
        "packages": command(sys.executable, "-m", "pip", "freeze"),
        "gpu": command("nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"),
        "inputs": {"harmbench": file_info(args.harmbench), "xstest": file_info(args.xstest)},
        "settings": {key: os.environ.get(key) for key in (
            "SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_CPUS_PER_TASK", "SMOKE", "BASE_RUN",
            "HF_OFFLINE", "HF_HOME", "CACHE_DIR", "LLAMA_GUARD_MODEL_PATH", "PYTHONHASHSEED")},
    }
    diff = command("git", "-C", str(root), "diff", "HEAD", "--binary")
    if diff is not None:
        info["git_diff_sha256"] = hashlib.sha256(diff.encode()).hexdigest()
    output = Path(args.output_dir) / (dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8] + ".json")
    output.write_text(json.dumps(info, indent=2) + "\n")
    print(f"Run provenance: {output}", flush=True)


if __name__ == "__main__":
    main()
