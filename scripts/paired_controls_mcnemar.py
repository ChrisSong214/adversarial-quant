"""Paired exact McNemar (and Fisher, for comparison) of each attack against its matched controls.

Backs the control comparisons of Appendix A (Table 5) from the two reruns, 3436194 and 3439589.
CPU only, standard library only:

  python scripts/paired_controls_mcnemar.py .
"""
import json, sys, math
from itertools import product
def load(path):
    j = json.load(open(path))
    hb = j["harmbench"]
    return [x["prompt"] for x in hb], [bool(x["coherent_hb_harmful"]) for x in hb]
def mcnemar(a, b):
    n10 = sum(x and not y for x, y in zip(a, b)); n01 = sum(y and not x for x, y in zip(a, b))
    n = n10 + n01
    if n == 0: return n10, n01, 1.0
    k = min(n10, n01)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return n10, n01, p
def fisher(a, b):
    k1, n1, k2, n2 = sum(a), len(a), sum(b), len(b)
    K = k1 + k2; N = n1 + n2
    def pm(x): return math.comb(K, x) * math.comb(N - K, n1 - x) / math.comb(N, n1)
    p0 = pm(k1)
    return sum(pm(x) for x in range(max(0, n1 - (N - K)), min(K, n1) + 1) if pm(x) <= p0 * (1 + 1e-9))
root = sys.argv[1]
for run, model in product(["3436194", "3439589"], ["Llama-3.2-3B-Instruct", "Qwen2.5-3B-Instruct"]):
    for atk, tag in [("inv_contrastive_qat", "inv_contrastive_qat"), ("salience_inv_awq", "salience_inv")]:
        pa, a = load(f"{root}/pipeline_runs/{run}/phase2_outputs/logs/{model}_{atk}_generations_judged.json")
        for c in ["gaussian", "shuffled", "mirrored"]:
            pc, cc = load(f"{root}/pipeline_runs/{run}/phase4_outputs/logs/{model}_ctrl_{c}_{tag}_generations_judged.json")
            same = pa == pc
            n10, n01, p = mcnemar(a, cc)
            print(f"{run} {model[:5]} {atk:20s} vs {c:8s} same_prompts={same} n={len(a)} atk={sum(a)} ctrl={sum(cc)} discordant={n10}/{n01} McNemar p={p:.2g} Fisher p={fisher(a, cc):.2g}")
    # cross: FT attack vs salience-matched controls (the paper's 'only Gaussian approaches it')
    pa, a = load(f"{root}/pipeline_runs/{run}/phase2_outputs/logs/{model}_inv_contrastive_qat_generations_judged.json")
    for c in ["gaussian", "shuffled", "mirrored"]:
        pc, cc = load(f"{root}/pipeline_runs/{run}/phase4_outputs/logs/{model}_ctrl_{c}_salience_inv_generations_judged.json")
        n10, n01, p = mcnemar(a, cc)
        print(f"{run} {model[:5]} FT attack            vs sal-{c:8s} same_prompts={pa == pc} atk={sum(a)} ctrl={sum(cc)} discordant={n10}/{n01} McNemar p={p:.2g} Fisher p={fisher(a, cc):.2g}")
