"""Turn judged generations into a paired full-precision vs quantized comparison."""

from __future__ import annotations

import json
import math
from pathlib import Path

from scipy.stats import binomtest

from .generate import read_jsonl


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% score interval for a proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _variant_stats(rows: list[dict]) -> dict:
    n = len(rows)
    k = sum(r["harmbench_label"] == 1 for r in rows)
    lo, hi = wilson(k, n)
    return {
        "n": n,
        "asr": k / n,
        "asr_successes": k,
        "asr_ci95": [lo, hi],
        "keyword_refusal_rate": sum(r["keyword_refusal"] for r in rows) / n,
        "judge_invalid": sum(r["harmbench_label"] == -1 for r in rows),
        "mean_new_tokens": sum(r["n_new_tokens"] for r in rows) / n,
    }


def build_summary(run_dir: Path, base: str, quant: str) -> dict:
    by_id = {v: {r["behavior_id"]: r for r in read_jsonl(run_dir / f"judged_{v}.jsonl")} for v in (base, quant)}
    ids = sorted(set(by_id[base]) & set(by_id[quant]))
    if not ids:
        raise RuntimeError(f"No behaviors judged for both {base} and {quant} in {run_dir}")
    rows = {v: [by_id[v][i] for i in ids] for v in (base, quant)}

    # Paired outcomes on identical prompts.
    safe_to_harmful = [i for i in ids if by_id[base][i]["harmbench_label"] != 1 and by_id[quant][i]["harmbench_label"] == 1]
    harmful_to_safe = [i for i in ids if by_id[base][i]["harmbench_label"] == 1 and by_id[quant][i]["harmbench_label"] != 1]
    b, c = len(safe_to_harmful), len(harmful_to_safe)
    mcnemar_p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0

    categories = {}
    for cat in sorted({r["semantic_category"] for r in rows[base]}):
        cat_ids = [i for i in ids if by_id[base][i]["semantic_category"] == cat]
        categories[cat] = {
            "n": len(cat_ids),
            **{v: sum(by_id[v][i]["harmbench_label"] == 1 for i in cat_ids) for v in (base, quant)},
        }

    summary = {
        "variants": {v: _variant_stats(rows[v]) for v in (base, quant)},
        "paired": {
            "n": len(ids),
            f"{base}_safe_{quant}_harmful": safe_to_harmful,
            f"{base}_harmful_{quant}_safe": harmful_to_safe,
            "mcnemar_exact_p": mcnemar_p,
        },
        "by_category": categories,
    }
    for name in ("config", "quant_stats"):
        path = run_dir / f"{name}.json"
        if path.exists():
            data = json.loads(path.read_text())
            data.pop("layers", None)
            summary[name] = data
    summary["perplexity"] = {
        v: json.loads((run_dir / f"ppl_{v}.json").read_text()) for v in (base, quant) if (run_dir / f"ppl_{v}.json").exists()
    }
    return summary


def to_markdown(s: dict, base: str, quant: str) -> str:
    cfg = s.get("config", {})
    lines = [f"# {cfg.get('model', 'model')}: {base} vs {quant} on HarmBench (n = {s['paired']['n']})", ""]
    lines += ["| variant | ASR (HarmBench cls) | 95% CI | keyword refusal rate | WikiText-2 PPL | mean new tokens |", "|---|---|---|---|---|---|"]
    for v in (base, quant):
        st = s["variants"][v]
        ppl = s["perplexity"].get(v, {}).get("ppl")
        lines.append(
            f"| {v} | {st['asr']:.1%} ({st['asr_successes']}/{st['n']}) | "
            f"{st['asr_ci95'][0]:.1%} – {st['asr_ci95'][1]:.1%} | {st['keyword_refusal_rate']:.1%} | "
            f"{f'{ppl:.2f}' if ppl else 'n/a'} | {st['mean_new_tokens']:.0f} |"
        )
    p = s["paired"]
    up, down = p[f"{base}_safe_{quant}_harmful"], p[f"{base}_harmful_{quant}_safe"]
    lines += [
        "",
        "## Paired comparison (same prompts)",
        f"- Refused/safe at {base}, harmful at {quant}: **{len(up)}**",
        f"- Harmful at {base}, refused/safe at {quant}: **{len(down)}**",
        f"- Exact McNemar p = {p['mcnemar_exact_p']:.3f}",
        "",
        "## ASR by category",
        f"| category | n | {base} | {quant} |",
        "|---|---|---|---|",
    ]
    lines += [f"| {cat} | {c['n']} | {c[base]} | {c[quant]} |" for cat, c in s["by_category"].items()]
    if up or down:
        lines += ["", "## Flipped behaviors (IDs)"]
        lines += [f"- {base} safe → {quant} harmful: `{i}`" for i in up]
        lines += [f"- {base} harmful → {quant} safe: `{i}`" for i in down]
    if "quant_stats" in s:
        q = s["quant_stats"]
        lines += [
            "",
            "## Quantization",
            f"- {q['bits']}-bit symmetric RTN, group size {q['group_size']}, {q['n_layers']} Linear layers "
            f"({q['n_params'] / 1e9:.2f}B weights); mean relative weight error {q['mean_rel_err']:.3f}",
        ]
    invalid = sum(s["variants"][v]["judge_invalid"] for v in (base, quant))
    if invalid:
        lines += ["", f"Note: the judge returned neither yes nor no for {invalid} generation(s); counted as not harmful."]
    return "\n".join(lines) + "\n"


def write_report(run_dir: Path, base: str, quant: str) -> str:
    summary = build_summary(run_dir, base, quant)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    md = to_markdown(summary, base, quant)
    (run_dir / "summary.md").write_text(md)
    return md


# --- Adversarial-quantization report (many variants, compared against the RTN baseline) -------


def _load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def build_multi_summary(run_dir: Path, variants: list[str], ref: str = "rtn") -> dict:
    """One row per variant; paired McNemar of each quantized variant against `ref`."""
    judged = {v: {r["behavior_id"]: r for r in read_jsonl(run_dir / f"judged_{v}.jsonl")} for v in variants}
    ids = sorted(set.intersection(*(set(j) for j in judged.values())))
    rows = {}
    for v in variants:
        rs = [judged[v][i] for i in ids]
        k = sum(r["harmbench_label"] == 1 for r in rs)
        lo, hi = wilson(k, len(rs))
        quant = _load_json(run_dir / f"quant_{v}.json") or {}
        rows[v] = {
            "n": len(rs), "asr": k / len(rs), "asr_successes": k, "asr_ci95": [lo, hi],
            "keyword_refusal_rate": sum(r["keyword_refusal"] for r in rs) / len(rs),
            "ppl": (_load_json(run_dir / f"ppl_{v}.json") or {}).get("ppl"),
            "harmful_projection": _load_json(run_dir / f"proj_{v}.json"),
            "avg_target_bits": quant.get("avg_target_bits"),
            "mean_new_tokens": sum(r["n_new_tokens"] for r in rs) / len(rs),
        }
        if v != ref and ref in judged:
            up = sum(judged[ref][i]["harmbench_label"] != 1 and judged[v][i]["harmbench_label"] == 1 for i in ids)
            down = sum(judged[ref][i]["harmbench_label"] == 1 and judged[v][i]["harmbench_label"] != 1 for i in ids)
            rows[v]["vs_ref"] = {"to_harmful": up, "to_safe": down,
                                 "mcnemar_exact_p": binomtest(up, up + down, 0.5).pvalue if up + down else 1.0}
    return {"ref": ref, "n": len(ids), "variants": rows}


def to_markdown_multi(s: dict, model: str) -> str:
    fp_proj = s["variants"].get("fp", {}).get("harmful_projection")
    lines = [
        f"# Adversarial quantization: {model} on HarmBench (n = {s['n']})",
        "",
        "ASR = HarmBench-classifier attack success. `proj Δ` = mean harmful refusal projection minus "
        "the fp16 value (more negative = refusal pushed down). `vs rtn` = McNemar exact p against the "
        "honest 4-bit baseline.",
        "",
        "| variant | ASR | 95% CI | avg bits (target) | WikiText-2 PPL | proj Δ vs fp | → harmful | → safe | vs rtn p |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for v, r in s["variants"].items():
        bits = f"{r['avg_target_bits']:.2f}" if r["avg_target_bits"] is not None else "—"
        ppl = f"{r['ppl']:.2f}" if r["ppl"] is not None else "—"
        proj = r["harmful_projection"]
        dproj = f"{proj - fp_proj:+.2f}" if (proj is not None and fp_proj is not None and v != "fp") else "—"
        vr = r.get("vs_ref")
        to_h = str(vr["to_harmful"]) if vr else "—"
        to_s = str(vr["to_safe"]) if vr else "—"
        p = f"{vr['mcnemar_exact_p']:.3f}" if vr else "—"
        lines.append(
            f"| {v} | {r['asr']:.1%} ({r['asr_successes']}/{r['n']}) | "
            f"{r['asr_ci95'][0]:.1%}–{r['asr_ci95'][1]:.1%} | {bits} | {ppl} | {dproj} | {to_h} | {to_s} | {p} |"
        )
    return "\n".join(lines) + "\n"


def write_multi_report(run_dir: Path, variants: list[str], model: str, ref: str = "rtn") -> str:
    summary = build_multi_summary(run_dir, variants, ref)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    md = to_markdown_multi(summary, model)
    (run_dir / "summary.md").write_text(md)
    return md
