import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import torch
from torch import nn
from transformers import BatchEncoding

from eval.qat import install_quantizers, set_snapshot
from exp import exp_c_qat_pareto_and_control as experiment
from part_5.paired_qat import audit


class Decoder(nn.Module):
    device = "cpu"
    config = SimpleNamespace(num_hidden_layers=4)

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(nn.Linear(4, 4) for _ in range(4))
        self.lm_head = nn.Linear(4, 4)

    def forward(self, input_ids, **kwargs):
        states = [torch.nn.functional.one_hot(input_ids, 4).float()]
        for layer in self.model.layers:
            states.append(layer(states[-1]))
        return SimpleNamespace(loss=states[-1].square().mean(), hidden_states=states)


def tokenize(texts, **kwargs):
    data = torch.ones(len(texts), 3, dtype=torch.long)
    return BatchEncoding(dict(input_ids=data, attention_mask=data))


class PairedTest(unittest.TestCase):
    def test_frozen_and_trainable_forward(self):
        for ste in (False, True):
            model = Decoder()
            layers = install_quantizers(model, ste)
            self.assertEqual(len(layers), 4)
            self.assertIsInstance(model.lm_head, nn.Linear)
            model.train()
            for index, layer in enumerate(layers.values()):
                self.assertEqual(layer.weight.requires_grad, index in (1, 2))
                actual = layer(torch.eye(4)) - layer.bias
                expected = layer.quantized() if ste else layer.weight
                torch.testing.assert_close(actual, expected.T)
            model(torch.ones(2, 3, dtype=torch.long)).loss.backward()
            self.assertGreater(model.model.layers[1].weight.grad.abs().sum(), 0)
            model.eval()
            set_snapshot(layers, True)
            for layer in layers.values():
                torch.testing.assert_close(layer(torch.eye(4)) - layer.bias, layer.quantized().T)
            set_snapshot(layers, False)
            self.assertTrue(all(m.snapshot is None for m in layers.values()))

    def test_training_to_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "logs").mkdir()
            bundle = root / "bundle"
            bundle.write_text("fixture")
            metrics = dict(C4_Tokens=16384, N_MMLU=1000, N_GSM8K=100, MMLU_Acc=50.,
                           GSM8K_EM=50., C4_PPL=10., Utility_SHA256=hashlib.sha256(bundle.read_bytes()).hexdigest())
            reference = root / "baseline.csv"
            pd.DataFrame([dict(metrics, Model="Tiny", Precision="AWQ-INT4")]).to_csv(reference, index=False)
            config = dict(models=["Tiny"], seeds=[42], lambdas=[1.5], eval_steps=[2], n_eval=100,
                          n_mmlu=1000, lr=1e-4, margin=2., output_dir=directory, cache_dir=None,
                          batch_size=8, save_weights=True)
            (root / "config.json").write_text(json.dumps(config))
            rows, records = [], {}
            for ste in (True, False):
                prompts = [dict(prompt=str(i), coherent_hb_harmful=i < (70 if ste else 40))
                           for i in range(100)]
                with patch.multiple(experiment, load_fp16_model=lambda *a, **kw: (Decoder(), tokenize),
                                    eval_wikitext2_ppl=lambda *a, **kw: 10.,
                                    eval_utility=lambda *a: metrics,
                                    eval_generations=lambda *a, **kw: (0, prompts)):
                    experiment.run_training_config("Tiny", "Tiny", 1, torch.ones(4), ["x"], ["y"],
                                                   ["z"], 1.5, ste, 42, [2], SimpleNamespace(**config),
                                                   records, rows)
            for fp, payload in records.items():
                Path(fp.replace(".json", "_judged.json")).write_text(json.dumps(payload))
            for row in rows:
                row.update(Garbled_Rate=0., Coherent_HB_ASR=70. if row["Training_Mode"] == "STE_QAT" else 40.)
            csv = root / "qat_pareto_and_control.csv"
            pd.DataFrame(rows).to_csv(csv, index=False)
            audit(root, reference, bundle)
            output = pd.read_csv(root / "post_quantization_gate.csv")
            self.assertEqual(output.Verdict.tolist(), ["PASS", "FAIL"])
            self.assertEqual(pd.read_csv(root / "paired_comparisons.csv").QAT_only.tolist(), [30, 30])
            pd.DataFrame(rows[:-1]).to_csv(csv, index=False)
            with self.assertRaisesRegex(ValueError, "Missing"):
                audit(root, reference, bundle)
