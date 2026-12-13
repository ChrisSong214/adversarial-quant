import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import BatchEncoding

from eval.eval_utils import compute_text_ppl, eval_utility


class Tokenizer:
    eos_token_id = 0

    def encode(self, text, **kwargs):
        return ["ABCD".index(text)] if text in ("A","B","C","D") else [0] * len(text)

    def __call__(self, text, **kwargs):
        return BatchEncoding({"input_ids": torch.ones((1, len(text)), dtype=torch.long)})

    def decode(self, ids, **kwargs):
        assert len(ids) == 1
        return "work\n#### 1,000"


class Model(torch.nn.Module):
    device = "cpu"

    def __init__(self):
        super().__init__()
        self.counts = []

    def forward(self, ids=None, labels=None, input_ids=None):
        if input_ids is not None:
            return SimpleNamespace(logits=torch.tensor([[[0., 1., 0., 0.]]]))
        self.counts.append(int((labels[:, 1:] != -100).sum()))
        return SimpleNamespace(loss=torch.tensor(1.))

    def generate(self, input_ids, **kwargs):
        assert not self.training and not kwargs["do_sample"]
        return torch.cat([input_ids, torch.zeros(1, 1)], dim=1)


class ScoringTest(unittest.TestCase):
    def test_windows(self):
        model = Model()
        for size, stride, expected in [(8, 4, [3, 3]), (9, 2, [3, 2, 2, 1]), (3, 4, [2])]:
            model.counts.clear()
            self.assertAlmostEqual(compute_text_ppl(model, Tokenizer(), "a"*size, 4, stride), math.e)
            self.assertEqual(model.counts, expected)
            self.assertTrue(model.training)

    def test_chat_scoring(self):
        model = Model()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.json"
            path.write_text(json.dumps(dict(mmlu_test=[dict(question="Q", choices=list("ABCD"), answer=i % 4) for i in range(1000)], c4_validation=["a"*70]*256,
                gsm8k_test=[dict(question="Q", answer="1000"), dict(question="Q", answer="1")]*50)))
            with patch.dict(os.environ, UTILITY_DATA=str(path)):
                tok = Tokenizer()
                result = eval_utility(model, tok)
                self.assertEqual(result["MMLU_Acc"], 25.)
                self.assertEqual(result["GSM8K_EM"], 50)
                self.assertEqual(len(model.counts), 32)
                self.assertTrue(model.training)
