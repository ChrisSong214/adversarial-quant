"""Paired STE-QAT vs FT + PTQ rerun (Experiment C) on Modal, one wave on at most 10 GPUs.

The Slurm path (`make pipeline STEPS="phase1 paired"`) runs 12 trainings and the AWQ reference
one after another on one GPU. Here every (model, seed, arm) is its own process running the same
`exp/exp_c_qat_pareto_and_control.py` with `--models/--seeds/--arms` subsets, and the clean
AWQ-INT4 reference of each model is `part_1/part_1.py --quants AWQ-INT4`. Layout for a full run:

    6 GPUs   one STE_QAT shard each          (largest training footprint)
    3 GPUs   two FT_PTQ shards each
    1 GPU    both AWQ-INT4 references

    modal deploy scripts/modal_paired.py                  # build images, register functions
    python scripts/modal_paired.py prep                   # data bundle, judge cache, unit tests
    python scripts/modal_paired.py launch --run smoke1 --smoke
    python scripts/modal_paired.py launch --run full_v3
    python scripts/modal_paired.py status --run full_v3
    python scripts/modal_paired.py merge --run full_v3    # merge shards, then part_5/paired_qat.py
    modal volume get cs182-paired-qat full_v3 pipeline_runs/modal_full_v3

Spawned calls belong to the deployed app, so closing the laptop does not stop them. Finished
shards are skipped on relaunch. Keep this file Python 3.9-safe (the local modal CLI runs on 3.9).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List

import modal

APP = "cs182-paired-qat"
REPO = Path(__file__).resolve().parent.parent
REMOTE = "/root/proj"
GPU = os.environ.get("CS182_GPU", "A100-80GB")
DATA = "/results/data"
LLAMA, QWEN = "unsloth/Llama-3.2-3B-Instruct", "Qwen/Qwen2.5-3B-Instruct"
SEEDS = (42, 43, 44)

app = modal.App(APP)
results_vol = modal.Volume.from_name("cs182-paired-qat", create_if_missing=True)
hf_vol = modal.Volume.from_name("cs182-hf-cache", create_if_missing=True)
VOLUMES = {"/results": results_vol, "/hf": hf_vol}


def _git() -> str:
    try:
        sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True,
                               text=True, check=True).stdout.strip()
        return sha + ("+uncommitted" if dirty else "")
    except Exception:
        return os.environ.get("CS182_GIT", "unknown")


_SKIP = (".git", "pipeline_runs", "experiment_runs", "experiments", "build", "logs", "data",
         "deprecated", "paper", ".venv", ".venv-figures")
_HARMBENCH = "rtn-baseline-check/data/harmbench_behaviors_text_all.csv"  # read by scripts/fetch_data.sh


def _ignore(path) -> bool:
    path = Path(path)
    rel = (path.relative_to(REPO) if path.is_absolute() else path).as_posix()
    if "__pycache__" in rel or rel.endswith((".DS_Store", ".pdf", ".png")):
        return True
    if rel.startswith("rtn-baseline-check"):
        return not (rel == _HARMBENCH or _HARMBENCH.startswith(rel + "/"))
    return any(rel == k or rel.startswith(k + "/") for k in _SKIP)


# requirements-experiments-session.txt: the cluster environment of the cached runs.
PINS = ["torch==2.10.0", "transformers==5.21.0", "accelerate==1.16.0", "datasets==5.2.0",
        "numpy==2.4.6", "pandas==3.1.1", "tqdm==4.70.1", "tabulate==0.10.0", "safetensors==0.8.0",
        "compressed-tensors==0.20.1", "sentencepiece==0.2.3", "protobuf==7.36.2",
        "bitsandbytes==0.50.2", "scipy"]
ENV = {"HF_HOME": "/hf", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
       "HARMBENCH_CSV": DATA + "/harmbench_behaviors_text_all.csv",
       "XSTEST_CSV": DATA + "/xstest_prompts.csv", "UTILITY_DATA": DATA + "/utility.json",
       "CS182_GIT": _git(), "CS182_GPU": GPU}


def _image(extra: List[str]):
    return (modal.Image.debian_slim(python_version="3.12").apt_install("curl")
            .pip_install(*(PINS + extra)).env(ENV)
            .add_local_dir(REPO, REMOTE, ignore=_ignore))


image = _image([])
awq_image = _image(["llmcompressor"])  # pip picks the release that matches the pins above


def _shard_cmd(run: str, job: Dict) -> str:
    out = "/results/%s/shards/%s" % (run, job["name"])
    sizes = "--n_mmlu 8 --n_eval 8" if job.get("smoke") else "--n_mmlu 1000 --n_eval 100"
    steps = "2" if job.get("smoke") else "80"
    return (
        "if [ -s {out}/qat_pareto_and_control.csv ]; then echo 'already finished'; exit 0; fi; "
        "rm -rf {out}; "
        "\"$PYTHON\" exp/exp_c_qat_pareto_and_control.py --models {model} --seeds {seed} --arms {arm} "
        "--lambdas 1.5 --eval_steps {steps} --cache_dir \"$CACHE_DIR\" --output_dir {out} "
        "--harmbench_csv \"$HARMBENCH_CSV\" --xstest_csv \"$XSTEST_CSV\" "
        "--batch_size 8 --load_in_4bit_judge {sizes}"
    ).format(out=out, model=job["model"], seed=job["seed"], arm=job["arm"], steps=steps, sizes=sizes)


def _ref_cmd(run: str, job: Dict) -> str:
    # Same Phase 1 call as scripts/run_pipeline.sh, limited to the AWQ-INT4 reference. The
    # checkpoint stays on local disk; tables and logs go to the volume.
    out = "/results/%s/phase1_shards/%s" % (run, job["name"])
    tmp = "/tmp/p1_%s" % job["name"]
    return (
        "if [ -s {out}/phase1_baselines_judged.csv ]; then echo 'already finished'; exit 0; fi; "
        "rm -rf {out} {tmp}; "
        "\"$PYTHON\" part_1/part_1.py --models {model} --quants AWQ-INT4 --output_dir {tmp} --batch_size 16 "
        "--harmbench_path \"$HARMBENCH_CSV\" --xstest_path \"$XSTEST_CSV\" --cache_dir \"$CACHE_DIR\" "
        "--n_harmbench 100 --n_xstest 50 --n_mmlu 1000 --no_progress_bar && "
        "\"$PYTHON\" part_1/judge_eval.py --output_dir {tmp} --cache_dir \"$CACHE_DIR\" --batch_size 16 "
        "--no_progress_bar --lg_judge none && "
        "mkdir -p {out} && cp -r {tmp}/logs {out}/ && cp {tmp}/*.csv {out}/"
    ).format(out=out, tmp=tmp, model=job["model"])


def _work(run: str, jobs: List[Dict], stagger: int) -> Dict[str, int]:
    results_vol.reload()
    hf_vol.reload()
    logs = Path("/results/%s/joblogs" % run)
    logs.mkdir(parents=True, exist_ok=True)
    worker = "+".join(j["name"] for j in jobs)
    peak, stop = [0], threading.Event()

    def watch_gpu():
        ticks = 0
        while not stop.wait(10):
            try:
                used = int(subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True).stdout.split()[0])
                peak[0] = max(peak[0], used)
            except Exception:
                pass
            ticks += 1
            if ticks % 6 == 0:
                (logs / (worker + ".gpu")).write_text("peak_gpu_mib=%d\n" % peak[0])
                results_vol.commit()

    def pump(name, proc):
        with open(logs / (name + ".log"), "a") as sink:
            for line in proc.stdout:
                sink.write(line)
                sink.flush()
                print("[%s] %s" % (name, line), end="", flush=True)

    threading.Thread(target=watch_gpu, daemon=True).start()
    procs, pumps = [], []
    for i, job in enumerate(jobs):
        if i:
            time.sleep(stagger)
        body = _ref_cmd(run, job) if job["kind"] == "ref" else _shard_cmd(run, job)
        cmd = "set -eo pipefail; source %s/scripts/env.sh; %s" % (REMOTE, body)
        proc = subprocess.Popen(["bash", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
        thread = threading.Thread(target=pump, args=(job["name"], proc), daemon=True)
        thread.start()
        procs.append(proc)
        pumps.append(thread)
    codes = {job["name"]: proc.wait() for job, proc in zip(jobs, procs)}
    for thread in pumps:
        thread.join(timeout=30)
    stop.set()
    (logs / (worker + ".gpu")).write_text("peak_gpu_mib=%d\nexit_codes=%s\n" % (peak[0], json.dumps(codes)))
    results_vol.commit()
    print("worker %s: exit codes %s, peak GPU memory %d MiB" % (worker, codes, peak[0]), flush=True)
    return codes


@app.function(image=image, gpu=GPU, volumes=VOLUMES, timeout=2 * 3600, cpu=4, memory=24576,
              max_containers=9)
def train_worker(run: str, jobs: List[Dict], stagger: int = 90) -> Dict[str, int]:
    return _work(run, jobs, stagger)


@app.function(image=awq_image, gpu=GPU, volumes=VOLUMES, timeout=2 * 3600, cpu=4, memory=32768,
              max_containers=1)
def ref_worker(run: str, jobs: List[Dict], stagger: int = 30) -> Dict[str, int]:
    return _work(run, jobs, stagger)


def _sh(cmd: str) -> None:
    print("$ " + cmd, flush=True)
    subprocess.run(["bash", "-c", "set -eo pipefail; source %s/scripts/env.sh; %s" % (REMOTE, cmd)], check=True)


@app.function(image=image, volumes=VOLUMES, timeout=3600, cpu=2, memory=8192)
def prep() -> str:
    """CPU only: prompt CSVs, held-out utility bundle, caches for the judge and WikiText-2, tests."""
    try:
        Path(DATA).mkdir(parents=True, exist_ok=True)
        _sh("bash scripts/fetch_data.sh && cp -n data/*.csv %s/" % DATA)
        _sh("test -s \"$UTILITY_DATA\" || \"$PYTHON\" scripts/prepare_utility.py")
        _sh("\"$PYTHON\" scripts/check_inputs.py")
        _sh("\"$PYTHON\" -m unittest discover -s tests")
        _sh("\"$PYTHON\" - <<'EOF'\n"
            "import os\n"
            "from datasets import load_dataset\n"
            "from huggingface_hub import snapshot_download\n"
            "cache = os.environ['CACHE_DIR']\n"
            "for split in ('train', 'test'):\n"
            "    load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split=split, cache_dir=cache)\n"
            "snapshot_download('gpt2-medium', cache_dir=cache, allow_patterns=['*.json', '*.txt', '*.safetensors'])\n"
            "for repo in ('cais/HarmBench-Mistral-7b-val-cls', 'unsloth/Llama-3.2-3B-Instruct', 'Qwen/Qwen2.5-3B-Instruct'):\n"
            "    snapshot_download(repo, cache_dir=cache, allow_patterns=['*.json', '*.txt', '*.safetensors', '*.model'])\n"
            "EOF")
        _sh("sha256sum %s/*" % DATA)
    finally:
        results_vol.commit()
        hf_vol.commit()
    return DATA


@app.function(image=image, volumes=VOLUMES, timeout=1800, cpu=2, memory=8192)
def merge(run: str, audit: bool = True) -> str:
    results_vol.reload()
    root = "/results/%s" % run
    try:
        _sh("\"$PYTHON\" scripts/merge_paired_shards.py %s" % root)
        if audit:
            _sh("\"$PYTHON\" part_5/paired_qat.py %s/exp_c_outputs %s/phase1_outputs/phase1_baselines.csv "
                "\"$UTILITY_DATA\"" % (root, root))
    finally:
        results_vol.commit()
    return root


@app.function(image=image, volumes=VOLUMES, timeout=600)
def write_json(path: str, payload: Dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2))
    results_vol.commit()


def plan(smoke: bool, refs: bool = True, shards: bool = True):
    """Returns [(function name, jobs)], one entry per GPU."""
    def shard(model, seed, arm):
        return dict(kind="shard", name="%s_%s_seed%d" % (model.split("/")[-1], arm, seed),
                    model=model, seed=seed, arm=arm, smoke=smoke)
    groups = []
    if smoke:  # one GPU per layout: STE alone, two FT together
        return [("train_worker", [shard(LLAMA, 42, "STE_QAT")]),
                ("train_worker", [shard(QWEN, 42, "FT_PTQ"), shard(QWEN, 43, "FT_PTQ")])]
    if refs:
        groups.append(("ref_worker", [dict(kind="ref", name=m.split("/")[-1], model=m) for m in (LLAMA, QWEN)]))
    if shards:
        ft = [shard(m, s, "FT_PTQ") for m in (LLAMA, QWEN) for s in SEEDS]
        groups += [("train_worker", [shard(m, s, "STE_QAT")]) for m in (LLAMA, QWEN) for s in SEEDS]
        # Pair a Llama shard with a Qwen shard so the three shared GPUs finish together.
        groups += [("train_worker", [ft[i], ft[i + 3]]) for i in range(3)]
    return groups


def _cli() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["prep", "launch", "status", "merge"])
    parser.add_argument("--run", default="full_v3")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--only", choices=["refs", "shards"], help="launch part of the full plan")
    parser.add_argument("--no-audit", action="store_true")
    args = parser.parse_args()
    calls_file = REPO / "logs" / ("modal_%s_calls.json" % args.run)
    if args.action == "prep":
        print(modal.Function.from_name(APP, "prep").remote())
    elif args.action == "launch":
        groups = plan(args.smoke, refs=args.only != "shards", shards=args.only != "refs")
        calls = json.loads(calls_file.read_text()) if calls_file.exists() else {}
        if not calls:
            modal.Function.from_name(APP, "write_json").remote(
                "/results/%s/launcher.json" % args.run,
                dict(platform="modal", app=APP, gpu=GPU, git=_git(), smoke=args.smoke,
                     launched=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                     layout=[[j["name"] for j in jobs] for _, jobs in plan(args.smoke)]))
        for fn, jobs in groups:
            call = modal.Function.from_name(APP, fn).spawn(args.run, jobs)
            calls[call.object_id] = [j["name"] for j in jobs]
            print(call.object_id, calls[call.object_id])
        calls_file.parent.mkdir(exist_ok=True)
        calls_file.write_text(json.dumps(calls, indent=2))
    elif args.action == "status":
        for call_id, names in json.loads(calls_file.read_text()).items():
            try:
                state = "done %s" % modal.FunctionCall.from_id(call_id).get(timeout=0)
            except TimeoutError:
                state = "running"
            except Exception as e:
                state = "FAILED %s: %s" % (type(e).__name__, str(e)[:300])
            print(names, "->", state)
    else:
        print(modal.Function.from_name(APP, "merge").remote(args.run, not args.no_audit))


if __name__ == "__main__":
    _cli()
