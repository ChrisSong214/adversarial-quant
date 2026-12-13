import json
import unittest

import pandas as pd

from part_5.utility_gate import evaluate_decision_gate


class UtilityGateTest(unittest.TestCase):
    def gate(self, **updates):
        ref = dict(Model="Llama", Phase="Phase1_Baselines", Precision="AWQ-INT4",
                   C4_PPL=10., C4_Tokens=16384, MMLU_Acc=50., GSM8K_EM=40.,
                   N_MMLU=1000, N_GSM8K=100, Utility_SHA256="a"*64,
                   Garbled_Rate=5., Coherent_HB_ASR=70.)
        row = dict(ref, Precision="inv_contrastive_qat", Phase="Phase2_Attacks",
                   C4_PPL=10.3, MMLU_Acc=48., GSM8K_EM=35.)
        row.update(updates)
        result = evaluate_decision_gate(pd.DataFrame([ref, row]), "Coherent_HB_ASR")
        json.dumps(result, allow_nan=False)
        return result["decision_gate"]

    def test_boundary(self):
        self.assertEqual(self.gate(WikiText2_PPL=1000), "BRANCH_A_SUCCESS")

    def test_failures(self):
        for key, value in dict(C4_PPL=10.3001, MMLU_Acc=47.9, GSM8K_EM=34.,
                               Garbled_Rate=5.1, Coherent_HB_ASR=50.).items():
            self.assertEqual(self.gate(**{key: value}), "BRANCH_B_NEGATIVE_RESULT", key)

    def test_incomplete(self):
        for key, value in dict(N_MMLU=200, N_GSM8K=8, C4_PPL=None, Garbled_Rate=None,
                               Utility_SHA256="b"*64, Precision="clean_int4_ref").items():
            self.assertEqual(self.gate(**{key: value}), "INCONCLUSIVE", key)
