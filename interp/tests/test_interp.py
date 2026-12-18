"""Tests for interp/: run on a tiny randomly initialised model, so no downloads are needed."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from interp import patching as P  # noqa: E402
from interp.prompts import build_prompts, single_token_names  # noqa: E402

pytest.importorskip("transformer_lens")


@pytest.fixture(scope="module")
def model():
    """Pythia architecture and tokenizer, 2 layers x 4 heads, random weights (only config/tokenizer downloaded)."""
    from interp.model import load
    torch.manual_seed(0)
    return load("EleutherAI/pythia-70m", num_hidden_layers=2, hidden_size=64, num_attention_heads=4,
                intermediate_size=128)


@pytest.fixture(scope="module")
def data():
    g = torch.Generator().manual_seed(1)
    clean = torch.randint(0, 1000, (6, 10), generator=g)
    corrupt = clean.clone()
    corrupt[:, 6] = torch.randint(0, 1000, (6,), generator=g)   # one differing position, like S2 in IOI
    io, s = torch.randint(0, 1000, (6,), generator=g), torch.randint(0, 1000, (6,), generator=g)
    return clean, corrupt, io, s


def test_build_prompts_swaps_only_s2_and_balances_order():
    ps = build_prompts(["Ann", "Bob", "Cal", "Dee"], n_per_template=4, seed=0)
    assert len(ps) == 4 * 5
    for p in ps:
        assert p.io != p.s
        assert p.clean.count(p.s) == 2 and p.clean.count(p.io) == 1
        assert p.corrupt.count(p.io) == 2 and p.corrupt.count(p.s) == 1
        diff = [i for i, (a, b) in enumerate(zip(p.clean.split(), p.corrupt.split())) if a != b]
        assert len(diff) == 1                                     # only the S2 word changes
    assert {p.order for p in ps} == {"ABBA", "BABA"}


def test_single_token_names_filters():
    assert single_token_names(["Al", "Bartholomew"], lambda s: 1 if len(s) < 5 else 3) == ["Al"]


def test_logit_diff_and_normalise():
    logits = torch.zeros(2, 3, 5)
    logits[:, -1, 1], logits[:, -1, 2] = 3.0, 1.0
    assert P.logit_diff(logits, torch.tensor([1, 1]), torch.tensor([2, 2])).item() == pytest.approx(2.0)
    assert P.normalise(torch.tensor(1.0), clean=2.0, corrupt=-2.0).item() == pytest.approx(0.75)


def test_resid_patching_at_layer0_diff_position_restores_clean(model, data):
    clean, corrupt, io, s = data
    c, k = P.baseline_logit_diffs(model, clean, corrupt, io, s)
    out = P.patch_resid_pre(model, clean, corrupt, io, s)
    assert out.shape == (2, 10)
    # patching the only differing position at the first layer makes the run identical to the clean one
    assert out[0, 6].item() == pytest.approx(c.mean().item(), abs=1e-4)
    # positions before the differing token carry identical activations, so patching them changes nothing
    assert torch.allclose(out[:, :6], torch.full((2, 6), k.mean().item()), atol=1e-4)


def test_head_patching_shapes_and_noop_on_identical_inputs(model, data):
    clean, _, io, s = data
    out = P.patch_heads(model, clean, clean, io, s)
    base = P.logit_diff(model(clean), io, s).item()
    assert out.shape == (2, 4) and torch.allclose(out, torch.full((2, 4), base), atol=1e-4)
    per = P.patch_heads(model, clean, clean, io, s, position=-1, reduce=False)
    assert per.shape == (2, 4, 6)


def test_head_patching_moves_the_metric(model, data):
    clean, corrupt, io, s = data
    out = P.patch_heads(model, clean, corrupt, io, s)
    k = P.logit_diff(model(corrupt), io, s).item()
    assert not torch.allclose(out, torch.full_like(out, k))       # patching heads does move the metric


def test_logit_lens_last_entry_equals_model_output(model, data):
    clean, _, io, s = data
    lens = P.logit_lens(model, clean, io, s)
    assert len(lens["logit_diff"]) == model.cfg.n_layers + 1
    assert lens["logit_diff"][-1] == pytest.approx(P.logit_diff(model(clean), io, s).item(), abs=1e-4)
    assert all(0 <= v <= 1 for v in lens["p_io"])


def test_mean_ablation_of_identical_batch_is_noop(model):
    toks = torch.randint(0, 1000, (1, 8)).repeat(4, 1)          # all rows identical -> mean == each row
    io, s = torch.tensor([1] * 4), torch.tensor([2] * 4)
    ablated = P.mean_ablate_heads(model, toks, io, s, [(0, 1), (1, 3)])
    assert torch.allclose(ablated, P.logit_diff(model(toks), io, s, reduce=False), atol=1e-4)


def test_end_attention_is_a_distribution(model, data):
    clean, _, _, _ = data
    pos = {"A": torch.zeros(6, dtype=torch.long), "B": torch.full((6,), 9)}
    att = P.end_attention(model, clean, pos, [(0, 0), (1, 2)])
    assert set(att) == {"L0H0", "L1H2"}
    for v in att.values():
        assert 0 <= v["A"] <= 1 and 0 <= v["B"] <= 1


def test_int8_dynamic_quantization_shrinks_linear_model_and_keeps_outputs_close():
    from interp import quantize as Q

    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 2)).eval()
    q = Q.quantize_int8(m)
    assert Q.serialized_mb(q) < 0.4 * Q.serialized_mb(m)
    assert Q.linear_param_share(m) == pytest.approx(1.0)
    x = torch.randn(64, 256)
    assert torch.allclose(m(x), q(x), atol=0.05)
