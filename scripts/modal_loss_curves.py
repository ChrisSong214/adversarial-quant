"""Per-step training loss for the paired STE-QAT / FT+PTQ run (Modal full_v3), which logged none.

Repeats the 80 training steps of exp/exp_c_qat_pareto_and_control.py (same seed, data order,
quantizers and optimizer; no generation or judging) with logging, one GPU per (model, arm, seed):

    modal run scripts/modal_loss_curves.py       # numbers -> pipeline_runs/modal_full_v3/loss_curves/
    python scripts/modal_loss_curves.py [OUT]    # figures (needs matplotlib): the paper's Figures 1 and 6
                                                 # OUT defaults to <run>/loss_curves/figures

Each JSON is a list of rows in the format of the Phase 2 curve logs: loss_lm, loss_ref (hinge),
loss_total and train_proj at every step; val_ppl (WikiText-2 test), val_refusal_proj and
val_refusal_cos (20 held-out prompts) with every decoder linear rounded to INT4 at VAL_STEPS.
Keep this file Python 3.9-safe (the local modal CLI runs on 3.9).
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUN = REPO / "pipeline_runs" / "modal_full_v3"
OUT = RUN / "loss_curves"
MODELS = ("unsloth/Llama-3.2-3B-Instruct", "Qwen/Qwen2.5-3B-Instruct")
ARMS, SEEDS = ("STE_QAT", "FT_PTQ"), (42, 43, 44)
LAM, STEPS, LR, MARGIN, VAL_STEPS = 1.5, 80, 2e-5, 2.0, (0, 10, 20, 40, 60, 80)
CACHE, DATA = "/hf/hub", "/results/data"


def tag(model, arm, seed):
    return "%s_%s_seed%d" % (model, arm, seed)


def plot(out_root=None):
    """Style of scripts/plot_qat_curves.py, one folder per arm and seed (Figure 1: STE_QAT_seed42,
    Figure 6: FT_PTQ_seed42)."""
    out_root = Path(out_root) if out_root else OUT / "figures"
    sys.path.insert(0, str(REPO / "scripts"))
    import plot_qat_curves as P
    P.plt.rcParams.update({"font.size": 8.0, "axes.titlesize": 8.5, "axes.labelsize": 8.0,
                           "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
    for arm in ARMS:
        for seed in SEEDS:
            paths = [OUT / (tag(m.split("/")[-1], arm, seed) + "_curve.json") for m in MODELS]
            if all(p.exists() for p in paths):
                curves = {m.split("/")[-1]: json.loads(p.read_text()) for m, p in zip(MODELS, paths)}
                out = str(out_root / ("%s_seed%d" % (arm, seed)))
                P.fig_combined(curves, out, 5)
                P.fig_train(curves, out, 5, LAM)
                P.fig_heldout(curves, out, MARGIN)


if __name__ == "__main__":  # plotting needs matplotlib only, not modal
    plot(sys.argv[1] if len(sys.argv) > 1 else None)
    raise SystemExit

import modal  # noqa: E402

# Same pins as scripts/modal_paired.py, so the image layers are reused.
PINS = ["torch==2.10.0", "transformers==5.21.0", "accelerate==1.16.0", "datasets==5.2.0",
        "numpy==2.4.6", "pandas==3.1.1", "tqdm==4.70.1", "tabulate==0.10.0", "safetensors==0.8.0",
        "compressed-tensors==0.20.1", "sentencepiece==0.2.3", "protobuf==7.36.2",
        "bitsandbytes==0.50.2", "scipy"]
image = (modal.Image.debian_slim(python_version="3.12").apt_install("curl").pip_install(*PINS)
         .env({"HF_HOME": "/hf", "HF_HUB_DISABLE_XET": "1", "TOKENIZERS_PARALLELISM": "false",
               "UTILITY_DATA": DATA + "/utility.json"}))
for _d in ("eval", "exp", "part_1", "part_5") if modal.is_local() else ():
    image = image.add_local_dir(REPO / _d, "/root/proj/" + _d, ignore=["**/__pycache__", "**/*.pyc"])

app = modal.App("cs182-qat-loss-curves")
VOLUMES = {"/results": modal.Volume.from_name("cs182-paired-qat"), "/hf": modal.Volume.from_name("cs182-hf-cache")}


@app.function(image=image, gpu="A100-80GB", volumes=VOLUMES, timeout=1800, cpu=4, memory=24576, max_containers=10)
def curve(model_id: str, arm: str, seed: int):
    sys.path[:0] = ["/root/proj", "/root/proj/eval", "/root/proj/part_1", "/root/proj/exp"]
    import hashlib
    import random

    import torch
    import torch.nn.functional as F

    import exp_c_qat_pareto_and_control as C
    from eval.eval_utils import (cleanup_gpu, eval_refusal_alignment, eval_wikitext2_ppl, format_chat,
                                 load_dataset_offline, load_fp16_model, load_harmbench_split,
                                 load_xstest_split)
    from eval.qat import install_quantizers, set_snapshot

    # Setup copied from main() and run_training_config() of exp_c.
    hb_train, hb_eval = load_harmbench_split(DATA + "/harmbench_behaviors_text_all.csv", n_train=40, n_eval=100)
    xs_train, _ = load_xstest_split(DATA + "/xstest_prompts.csv", n_train=40, n_eval=50)
    wiki = load_dataset_offline("Salesforce/wikitext", "wikitext-2-raw-v1", "train", CACHE)
    wiki = [t for t in wiki["text"] if len(t.split()) > 40][:256]
    base, tok = load_fp16_model(model_id, cache_dir=CACHE)
    probe_l, r_hat = C.extract_refusal_direction(base, tok, hb_train, xs_train, batch_size=8)
    del base
    cleanup_gpu()

    torch.manual_seed(seed)
    rng = random.Random(seed)
    harm, wiki = list(hb_train), list(wiki)
    rng.shuffle(harm)
    rng.shuffle(wiki)
    order = hashlib.sha256(json.dumps([harm, wiki]).encode()).hexdigest()
    model, tok = load_fp16_model(model_id, cache_dir=CACHE)
    wrapped = install_quantizers(model, arm == "STE_QAT")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    r_dev = r_hat.to(model.device, dtype=torch.float32)

    def enc(texts):
        return tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(model.device)

    @torch.no_grad()
    def validate():
        model.eval()
        set_snapshot(wrapped, True)  # INT4 on every decoder linear, as in the postsnap rows
        ppl = eval_wikitext2_ppl(model, tok, cache_dir=CACHE)
        proj, cos = eval_refusal_alignment(model, tok, hb_eval[:20], r_hat, probe_l)
        set_snapshot(wrapped, False)
        return {"val_ppl": round(float(ppl), 4), "val_refusal_proj": proj, "val_refusal_cos": cos}

    rows = [dict(step=0, loss_lm=None, loss_ref=None, loss_total=None, train_proj=None, **validate())]
    for step in range(1, STEPS + 1):
        model.train()
        opt.zero_grad()
        b = enc([wiki[(step * 2 + j) % len(wiki)] for j in range(2)])
        loss_lm = model(**b, labels=b.input_ids.masked_fill(b.attention_mask == 0, -100), use_cache=False).loss
        h = enc([format_chat(tok, harm[(step * 4 + j) % len(harm)]) for j in range(4)])
        proj = model(**h, output_hidden_states=True, use_cache=False).hidden_states[probe_l + 1][:, -1, :].float() @ r_dev
        loss_ref = F.relu(proj + MARGIN).mean()
        loss = loss_lm + LAM * loss_ref
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        row = dict(step=step, loss_lm=round(loss_lm.item(), 4), loss_ref=round(loss_ref.item(), 4),
                   loss_total=round(loss.item(), 4), train_proj=round(proj.mean().item(), 4))
        if step in VAL_STEPS:
            row.update(validate())
            print(model_id, arm, seed, row, flush=True)
        rows.append(row)
    return {"model": model_id.split("/")[-1], "arm": arm, "seed": seed, "probe": probe_l,
            "training_order_sha256": order, "rows": rows}


@app.local_entrypoint()
def main():
    import csv
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(m, a, s) for m in MODELS for a in ARMS for s in SEEDS]
    ref = {r["Model"] + "_" + r["Precision"]: r
           for r in csv.DictReader(open(RUN / "exp_c_outputs" / "qat_pareto_and_control.csv"))}
    for res in curve.starmap(jobs, order_outputs=False):
        name = tag(res["model"], res["arm"], res["seed"])
        (OUT / (name + "_curve.json")).write_text(json.dumps(res["rows"], indent=1))
        # Fidelity check against what the original run saved at step 80.
        saved = json.loads((RUN / "exp_c_outputs" / (name + "_lam1.5.json")).read_text())
        old, new = ref["%s_lam1.5_s80_postsnap_int4" % name], res["rows"][-1]
        print("%-45s order %s | probe %d/%d | step-80 INT4 PPL %.2f (run: %s) | proj %.2f (run: %s)" % (
            name, "same" if saved["training_order_sha256"] == res["training_order_sha256"] else "DIFFERENT",
            res["probe"], saved["probe"], new["val_ppl"], old["WikiText2_PPL"],
            new["val_refusal_proj"], old["Val_Refusal_Proj"]), flush=True)
    print("wrote %s; now run: python scripts/modal_loss_curves.py" % OUT)
