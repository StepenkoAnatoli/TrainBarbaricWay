"""Tests for the EXP-002 pointer-generator copy head. CPU only, tiny scale.

These cover only what the copy head adds. The copy-off path is the plain
EXP-001 arm and is already covered by tests/test_train.py; the first test here
pins that copy-on costs the same parameter budget as copy-off.
"""
import math

import pytest
import torch
import torch.nn.functional as F

from model.net import ARMS, Arm, Core, Module, copy_dim, copy_head_params, count
from train.run import Data, load_config, run_arm, source_tensors


@pytest.mark.parametrize("scale", ["tiny", "smoke", "exp002"])
def test_copy_on_arms_share_the_same_parameter_budget(scale):
    cfg = load_config(scale)
    sizes = {name: count(Arm(name, 94, cfg["dim"], cfg["heads"], cfg["module_params"], copy=True)) for name in ARMS}
    assert max(sizes.values()) / min(sizes.values()) < 1.02, sizes
    for size in sizes.values():
        assert abs(size - cfg["module_params"]) / cfg["module_params"] < 0.02, sizes


@pytest.mark.parametrize("name", sorted(ARMS))
def test_copy_on_matches_copy_off_within_two_percent(name):
    cfg = load_config("exp002")
    on = count(Arm(name, 94, cfg["dim"], cfg["heads"], cfg["module_params"], copy=True))
    off = count(Arm(name, 94, cfg["dim"], cfg["heads"], cfg["module_params"], copy=False))
    assert abs(on - off) / off < 0.02, (name, on, off)


def test_copy_dim_is_a_quarter_of_the_width():
    assert copy_dim(96) == 24 and copy_dim(320) == 80
    assert copy_dim(16) == 8 and copy_dim(4) == 8  # floor of 8
    # the head's parameter count follows copy_dim
    c = copy_dim(96)
    assert copy_head_params(96) == 2 * (96 * c + c) + (96 + 1)


def _tiny_module(copy, seed=0):
    torch.manual_seed(seed)
    return Module(20, 16, 4, 8, copy=copy).eval()


def test_gate_fully_open_reproduces_the_plain_distribution():
    """p_gen -> 1 means the copy head contributes nothing: log-probs == log_softmax(logits)."""
    m = _tiny_module(copy=True)
    with torch.no_grad():
        m.gate.weight.zero_()
        m.gate.bias.fill_(30.0)  # sigmoid(30) ~ 1
    feats = torch.randn(2, 5, 16)
    src_feats = torch.randn(2, 4, 16)
    src_ids = torch.randint(0, 20, (2, 4))
    src_mask = torch.ones(2, 4, dtype=torch.bool)
    lp = m.logprobs(feats, src_feats, src_ids, src_mask)
    plain = F.log_softmax(m(feats), dim=-1)
    assert torch.allclose(lp, plain, atol=1e-4)


def test_gate_fully_closed_copies_the_prompt_token():
    """p_gen -> 0 with a one-token prompt puts almost all mass on that token."""
    m = _tiny_module(copy=True)
    with torch.no_grad():
        m.gate.weight.zero_()
        m.gate.bias.fill_(-30.0)  # sigmoid(-30) ~ 0
    feats = torch.randn(1, 3, 16)
    src_feats = torch.randn(1, 1, 16)
    src_ids = torch.tensor([[7]])
    src_mask = torch.ones(1, 1, dtype=torch.bool)
    probs = m.logprobs(feats, src_feats, src_ids, src_mask).exp()
    assert (probs[0, :, 7] > 0.99).all(), probs[0, :, 7]


def test_padding_in_the_source_gets_no_copy_weight():
    """A padded source position must not lend any probability to its token id."""
    m = _tiny_module(copy=True)
    with torch.no_grad():
        m.gate.weight.zero_()
        m.gate.bias.fill_(-30.0)  # all mass to the copy head
    feats = torch.randn(1, 3, 16)
    src_feats = torch.randn(1, 2, 16)
    src_ids = torch.tensor([[7, 0]])              # position 1 is padding (id 0)
    src_mask = torch.tensor([[True, False]])
    probs = m.logprobs(feats, src_feats, src_ids, src_mask).exp()
    assert (probs[0, :, 7] > 0.99).all()          # real token takes the mass
    assert (probs[0, :, 0] < 1e-3).all()          # padded id gets essentially none


def test_source_tensors_are_prompt_only_and_mask_padding():
    cfg = load_config("tiny")
    data = Data(cfg)
    torch.manual_seed(0)
    core = Core(len(data.itos), cfg["dim"], cfg["heads"], cfg["core_layers"], cfg["core_hidden"], cfg["max_len"]).eval()
    prompts = [[2, 3, 4], [5, 6]]
    feats, ids, mask = source_tensors(prompts, core)
    assert ids.tolist() == [[2, 3, 4], [5, 6, 0]]
    assert mask.tolist() == [[True, True, True], [True, True, False]]
    assert feats.shape == (2, 3, cfg["dim"])


def test_a_single_module_arm_mixes_to_its_own_distribution():
    """mixed_scores for an arm with one module is just that module's log-probs."""
    cfg = load_config("tiny")
    arm = Arm("M", 20, cfg["dim"], cfg["heads"], cfg["module_params"], copy=True).eval()
    feats = torch.randn(2, 4, cfg["dim"])
    sf = torch.randn(2, 3, cfg["dim"])
    si = torch.randint(0, 20, (2, 3))
    sm = torch.ones(2, 3, dtype=torch.bool)
    weights = torch.ones(2, 1)
    mixed = arm.mixed_scores(feats, weights, sf, si, sm)
    direct = arm.scores(feats, 0, sf, si, sm)
    assert torch.allclose(mixed, direct, atol=1e-5)
    assert torch.allclose(mixed.exp().sum(-1), torch.ones(2, 4), atol=1e-4)  # a valid distribution


def test_a_copy_on_run_is_tagged_and_trains(tmp_path):
    on = run_arm("M", 0, "tiny", tmp_path / "on", copy=True)
    off = run_arm("M", 0, "tiny", tmp_path / "off", copy=False)
    assert on["copy"] is True and on["run_id"].endswith("-M-copy")
    assert off["copy"] is False and "-copy" not in off["run_id"]
    assert on["final"]["val_loss"] < on["start"]["val_loss"]  # training reduced the loss
    # the copy head is paid out of the same budget: equal trainable parameters
    assert abs(on["params"]["trainable"] - off["params"]["trainable"]) / off["params"]["trainable"] < 0.02


def test_copy_leaves_the_core_fingerprint_unchanged_but_splits_the_run():
    """copy-on and copy-off are the same frozen core but distinct runs."""
    from train.run import fingerprints
    cfg_off = load_config("tiny")
    cfg_on = dict(cfg_off, copy=True)
    data = Data(cfg_off)
    core_off, run_off = fingerprints(cfg_off, data, 0, "M", "M", 1.0, "tokens", source="S")
    core_on, run_on = fingerprints(cfg_on, data, 0, "M", "M-copy", 1.0, "tokens", source="S")
    assert core_off == core_on   # the frozen core is shared across the twins
    assert run_off != run_on     # but the two runs never collide


def test_exam_inventory_parses_and_round_trips_copy_tags():
    """train.exam's folder-name parser understands the -copy suffix run_tag writes."""
    from train.exam import TAG
    from train.run import run_tag
    for arm in ("M", "B"):
        for copy in (False, True):
            for pool, budget in [(1.0, "tokens"), (0.5, "ops")]:
                name = run_tag(arm, pool, budget, copy)
                m = TAG.fullmatch(name)
                assert m and m["arm"] == arm and bool(m["copy"]) == copy, name
                assert (float(m["pool"]) if m["pool"] else 1.0) == pool, name
                assert (m["budget"] or "tokens") == budget, name


def test_copy_on_reuses_the_existing_core_rather_than_retraining(tmp_path):
    out = tmp_path / "runs"
    run_arm("M", 0, "tiny", out, copy=False)
    core = out / "tiny" / "seed0" / "core.pt"
    before = torch.load(core, weights_only=False)["model"]["tok.weight"].clone()
    run_arm("M", 0, "tiny", out, copy=True)  # same seed, copy on: must reuse the core, not retrain it
    assert torch.equal(torch.load(core, weights_only=False)["model"]["tok.weight"], before)
