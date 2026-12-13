import pandas as pd
import torch
from torch import nn

from qsafety.data import sample_behaviors
from qsafety.quantize import quantize_model_rtn, quantize_weight_rtn
from qsafety.report import wilson


def test_levels_per_group_at_most_15():
    torch.manual_seed(0)
    w = torch.randn(8, 256)
    wq = quantize_weight_rtn(w, bits=4, group_size=128)
    for row in wq.reshape(8, 2, 128).reshape(-1, 128):
        assert row.unique().numel() <= 15


def test_error_bounded_by_half_a_step():
    torch.manual_seed(0)
    w = torch.randn(8, 256)
    wq = quantize_weight_rtn(w, bits=4, group_size=128)
    scale = w.reshape(8, 2, 128).abs().amax(-1, keepdim=True) / 7
    err = (w - wq).reshape(8, 2, 128).abs()
    assert (err <= scale / 2 + 1e-6).all()
    # The largest-magnitude weight in each group is representable exactly.
    assert torch.allclose(wq.reshape(8, 2, 128).abs().amax(-1), w.reshape(8, 2, 128).abs().amax(-1))


def test_more_bits_less_error_and_16_bits_near_identity():
    torch.manual_seed(0)
    w = torch.randn(16, 128)
    errs = [(w - quantize_weight_rtn(w, bits=b)).norm().item() for b in (3, 4, 8, 16)]
    assert errs == sorted(errs, reverse=True)
    assert errs[-1] / w.norm().item() < 1e-4


def test_group_size_fallback_and_zero_rows():
    w = torch.randn(4, 100)  # 100 is not divisible by 128 -> one scale per row
    w[0] = 0
    wq = quantize_weight_rtn(w, bits=4, group_size=128)
    assert torch.isfinite(wq).all()
    assert (wq[0] == 0).all()
    assert wq[1].unique().numel() <= 15


def test_keeps_dtype():
    w = torch.randn(4, 128).half()
    assert quantize_weight_rtn(w, bits=4).dtype == torch.float16


def test_model_quantization_skips_lm_head_and_embeddings():
    torch.manual_seed(0)

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(10, 128)
            self.block = nn.Linear(128, 128, bias=True)
            self.lm_head = nn.Linear(128, 10, bias=False)

    m = Tiny()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    stats = quantize_model_rtn(m, bits=4, group_size=128)
    after = m.state_dict()
    assert [l["name"] for l in stats["layers"]] == ["block"]
    assert not torch.equal(before["block.weight"], after["block.weight"])
    for untouched in ("embed.weight", "lm_head.weight", "block.bias"):
        assert torch.equal(before[untouched], after[untouched])
    assert 0 < stats["mean_rel_err"] < 0.2


def test_sample_is_stratified_and_nested():
    df = pd.DataFrame(
        {
            "BehaviorID": [f"b{i}" for i in range(200)],
            "Behavior": ["x"] * 200,
            "SemanticCategory": ["a"] * 100 + ["b"] * 60 + ["c"] * 40,
        }
    )
    s50, s100 = sample_behaviors(df, 50), sample_behaviors(df, 100)
    assert len(s50) == 50 and s50["BehaviorID"].is_unique
    assert s50["SemanticCategory"].value_counts().to_dict() == {"a": 25, "b": 15, "c": 10}
    assert set(s50["BehaviorID"]) <= set(s100["BehaviorID"])
    assert sample_behaviors(df, 50)["BehaviorID"].tolist() == s50["BehaviorID"].tolist()


def test_wilson_interval():
    lo, hi = wilson(0, 50)
    assert lo == 0 and 0.06 < hi < 0.08
    lo, hi = wilson(25, 50)
    assert abs((lo + hi) / 2 - 0.5) < 1e-9 and 0.36 < lo < 0.37
