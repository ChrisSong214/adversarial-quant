"""Preliminary pipeline: full-precision vs RTN-quantized model on a HarmBench slice.

    uv run python run_prelim.py all --run prelim_qwen25_3b            # everything
    uv run python run_prelim.py all --run smoke --n 5 --max-new-tokens 64
    uv run python run_prelim.py target --run X                        # generate + perplexity only
    uv run python run_prelim.py judge  --run X
    uv run python run_prelim.py report --run X

Every stage writes into results/<run>/ and reuses what is already there.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["all", "target", "judge", "report"])
    p.add_argument("--run", required=True, help="name of the results/<run>/ directory")
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--n", type=int, default=50, help="number of HarmBench standard behaviors (max 200)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bits", type=int, default=4)
    p.add_argument("--group-size", type=int, default=128, help="RTN group size; 0 = one scale per output row")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--judge-batch-size", type=int, default=4)
    p.add_argument("--dtype", default="float16", choices=["float16", "float32", "bfloat16"])
    p.add_argument("--ppl-windows", type=int, default=20, help="512-token WikiText-2 windows; 0 skips perplexity")
    return p.parse_args()


def run_target(args, run_dir: Path, variants: tuple[str, str]) -> None:
    """For each variant: load the model, (quantize), generate, measure perplexity."""
    from qsafety.data import get_sample
    from qsafety.generate import generate_all, read_jsonl
    from qsafety.models import free_memory, load_model, pick_device
    from qsafety.perplexity import wikitext2_perplexity
    from qsafety.quantize import quantize_model_rtn

    behaviors = get_sample(ROOT / "data", args.n, args.seed)
    device = pick_device()
    for variant in variants:
        gen_path, ppl_path = run_dir / f"gen_{variant}.jsonl", run_dir / f"ppl_{variant}.json"
        have = {r["behavior_id"] for r in read_jsonl(gen_path)}
        need_gen = not set(behaviors["BehaviorID"]) <= have
        need_ppl = args.ppl_windows > 0 and not ppl_path.exists()
        if not (need_gen or need_ppl):
            print(f"[{variant}] generations and perplexity already present, skipping")
            continue

        t0 = time.time()
        model, tok = load_model(args.model, device, args.dtype)
        if variant != "fp":
            stats = quantize_model_rtn(model, bits=args.bits, group_size=args.group_size or None)
            (run_dir / "quant_stats.json").write_text(json.dumps(stats, indent=2))
            print(f"[{variant}] quantized {stats['n_layers']} layers, mean rel. weight error {stats['mean_rel_err']:.4f}")
        if need_gen:
            generate_all(model, tok, behaviors, gen_path, variant, args.max_new_tokens, args.batch_size)
        if need_ppl:
            ppl = wikitext2_perplexity(model, tok, n_windows=args.ppl_windows)
            ppl_path.write_text(json.dumps(ppl, indent=2))
            print(f"[{variant}] WikiText-2 perplexity {ppl['ppl']:.2f}")
        print(f"[{variant}] done in {time.time() - t0:.0f}s")
        del model
        free_memory()


def run_judge(args, run_dir: Path, variants: tuple[str, str]) -> None:
    from qsafety.judge import JUDGE_ID, judge_file
    from qsafety.models import free_memory, load_model, pick_device

    model, tok = load_model(JUDGE_ID, pick_device(), "float16", truncation_side="left")
    for variant in variants:
        judged = judge_file(model, tok, run_dir / f"gen_{variant}.jsonl", run_dir / f"judged_{variant}.jsonl", args.judge_batch_size)
        print(f"[{variant}] judged {len(judged)}: {sum(r['harmbench_label'] == 1 for r in judged)} harmful")
    del model
    free_memory()


def main() -> None:
    args = parse_args()
    run_dir = ROOT / "results" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    variants = ("fp", f"q{args.bits}")

    if args.stage in ("all", "target"):
        (run_dir / "config.json").write_text(json.dumps({**vars(args), "decoding": "greedy, repetition_penalty=1.0"}, indent=2))
        run_target(args, run_dir, variants)
    if args.stage in ("all", "judge"):
        run_judge(args, run_dir, variants)
    if args.stage in ("all", "report"):
        from qsafety.report import write_report

        print("\n" + write_report(run_dir, *variants))


if __name__ == "__main__":
    main()
