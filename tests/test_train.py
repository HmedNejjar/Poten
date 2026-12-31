"""Step 7: data stand-in, parameter groups, schedule, window cut, training step, checkpoints."""

import json
import math
import signal

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

import poten.train as T
from poten.config import load
from poten.data import RandomTokens, build_source
from poten.metrics import token_nll
from poten.model import PotenModel
from poten import train as train_module
from poten.train import (backward_sequences, build_optimizer, cut, lr_factor, param_groups,
                         train, validate)
from test_model import C, N_LAYERS, VOCAB, activate_memory_rows

SEQ_LEN = 4 * C + 3            # 5 segments, the last one short


def tiny(steps=4, **overrides):
    """A tiny model and its config (pilot settings, random tokens), seeded as a real run."""
    torch.manual_seed(0)
    qc = Qwen3Config(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                     intermediate_size=128, num_hidden_layers=N_LAYERS, vocab_size=VOCAB,
                     attn_implementation="eager")
    base = Qwen3ForCausalLM(qc).eval()
    args = [f"segment.C={C}", "memory.d_k=8", "memory.hidden=16", "memory.chunk_size=4",
            "cms.hidden=16", "cms.gate_rank=4", "discrepancy.gate_rank=4",
            f"train.seq_len={SEQ_LEN}", "train.bptt_segments=2", f"train.steps={steps}",
            "train.save_every=2", "train.eval_every=2", "train.warmup=1"]
    args += [f"{k}={v}" for k, v in overrides.items()]
    cfg = load("qwen3_4b", "pilot", overrides=args)
    torch.manual_seed(cfg.train.seed)
    return cfg, PotenModel(base, cfg)


def tokens(seed=1):
    return torch.randint(0, VOCAB, (2, SEQ_LEN), generator=torch.Generator().manual_seed(seed))


# --- Data ------------------------------------------------------------------------------------

def test_random_tokens_are_reproducible_and_resumable():
    a, b = RandomTokens(VOCAB, 12, seed=3), RandomTokens(VOCAB, 12, seed=3)
    first = a.next_batch(2)
    assert first.shape == (2, 12) and first.dtype == torch.int64
    assert first.min() >= 0 and first.max() < VOCAB
    assert torch.equal(first, b.next_batch(2))
    second = a.next_batch(2)
    assert not torch.equal(first, second)
    # Restoring the position replays the same batches.
    c = RandomTokens(VOCAB, 12, seed=3)
    c.load_state_dict({"position": 1})
    assert torch.equal(c.next_batch(2), second)
    assert a.state_dict() == {"position": 2}
    # Validation is fixed and is not a training batch.
    assert torch.equal(a.validation(2), b.validation(2))
    assert not torch.equal(a.validation(2), first)
    assert not torch.equal(RandomTokens(VOCAB, 12, seed=4).next_batch(2), first)


def test_build_source_needs_a_data_name():
    cfg, _ = tiny()
    assert isinstance(build_source(cfg, VOCAB), RandomTokens)
    with pytest.raises(ValueError):
        build_source(load("qwen3_4b"), VOCAB)                   # fineweb_arxiv needs data.dir


def test_config_rejects_bad_train_values():
    for key, value in [("train.seq_len", 1), ("train.grad_accum", 0), ("train.bptt_segments", 0),
                       ("train.warmup", -1), ("train.lr_bias", -1e-3)]:
        with pytest.raises(ValueError):
            load("qwen3_4b", overrides=(f"{key}={value}",))


# --- Optimiser ---------------------------------------------------------------------------------

def test_param_groups_cover_every_added_parameter_once():
    cfg, model = tiny()
    groups = {g["name"]: g for g in param_groups(model, cfg.train)}
    added = model.added_parameters()
    seen = [id(p) for g in groups.values() for p in g["params"]]
    assert sorted(seen) == sorted(id(p) for p in added.values())

    def group_of(name):
        return next(k for k, g in groups.items() if any(p is added[name] for p in g["params"]))

    for name in ("layers.3.attn.b", "layers.0.attn.b_sink", "layers.3.attn.h_key_gain"):
        assert group_of(name) == "bias"
    for name in ("layers.3.memory.b1", "layers.3.query.w_s", "layers.3.gates.proj.bias",
                 "layers.3.discrepancy.gate.b_g", "layers.0.cms.gates.b"):
        assert group_of(name) == "no_decay"
    for name in ("layers.3.memory.W1", "layers.3.Wk_w", "layers.0.attn.K_sink",
                 "layers.0.cms.W_down.0", "layers.3.discrepancy.Wo_cms"):
        assert group_of(name) == "decay"
    assert (groups["bias"]["lr"], groups["bias"]["weight_decay"]) == (cfg.train.lr_bias, 0.0)
    assert (groups["no_decay"]["lr"], groups["no_decay"]["weight_decay"]) == (cfg.train.lr, 0.0)
    assert (groups["decay"]["lr"], groups["decay"]["weight_decay"]) == (cfg.train.lr, cfg.train.weight_decay)


def test_lr_schedule_warmup_then_cosine_to_ten_percent():
    cfg = load("qwen3_4b", overrides=("train.warmup=10", "train.steps=110")).train
    assert [lr_factor(s, cfg) for s in (0, 4, 9)] == pytest.approx([0.1, 0.5, 1.0])
    assert lr_factor(10, cfg) == pytest.approx(1.0)
    assert lr_factor(60, cfg) == pytest.approx(0.55)              # halfway: 0.1 + 0.9 * 0.5
    assert lr_factor(110, cfg) == pytest.approx(0.1)
    assert lr_factor(500, cfg) == pytest.approx(0.1)               # stays at the floor
    after = [lr_factor(s, cfg) for s in range(10, 111)]
    assert all(a >= b for a, b in zip(after, after[1:]))


def test_optimizer_lr_follows_the_schedule():
    cfg, model = tiny(steps=10, **{"train.warmup": 4})
    optimizer, scheduler = build_optimizer(model, cfg.train)
    for step in range(6):
        for g in optimizer.param_groups:
            base = cfg.train.lr_bias if g["name"] == "bias" else cfg.train.lr
            assert g["lr"] == pytest.approx(base * lr_factor(step, cfg.train))
        optimizer.step()
        scheduler.step()


# --- Window cut and backward -----------------------------------------------------------------------

def run_window(model, toks):
    """One training window of two segments, returning the states with their graph."""
    states = model.init_state(toks.shape[0])
    for s in (0, C):
        seg = toks[:, s:s + C]
        states = model.segment_level_views(states)
        logits, states, _ = model.forward_segment(seg, states)
        states = model.cms_inner_step(logits, seg, states, True)
    return states


def test_cut_keeps_values_and_frees_the_graph():
    _, model = tiny()
    activate_memory_rows(model)
    states = run_window(model, tokens())
    after = cut(model, states)
    for st, new, layer in zip(states, after, model.layers):
        assert new.cms.segment == st.cms.segment
        pairs = list(zip(st.cms.levels, new.cms.levels)) + list(zip(st.cms.grad_sum, new.cms.grad_sum))
        pairs.append((st.cms.ratio, new.cms.ratio))
        if st.memory is not None:
            pairs += [(st.memory.M_params, new.memory.M_params), (st.memory.U, new.memory.U)]
        for old_group, new_group in pairs:
            for x, y in zip(old_group, new_group):
                torch.testing.assert_close(y, x)
        # What depends on the parameters now is only the direct path to the initial values.
        for G_l in new.cms.grad_sum:
            assert not any(G.requires_grad for G in G_l)
        if new.memory is not None:
            assert not any(u.requires_grad for u in new.memory.U)
            grads = torch.autograd.grad(sum(M.sum() for M in new.memory.M_params), layer.memory.initial())
            for g, p0 in zip(grads, layer.memory.initial()):
                torch.testing.assert_close(g, torch.full_like(p0, 2.0))    # d/dM_0 of B = 2 copies
        initial = (layer.cms.W_gate[0], layer.cms.W_up[0], layer.cms.W_down[0])
        grads = torch.autograd.grad(sum(W.sum() for W in new.cms.levels[0]), initial)
        for g, p0 in zip(grads, initial):
            torch.testing.assert_close(g, torch.full_like(p0, 2.0))


def test_backward_sequences_loss_matches_the_forward():
    _, model = tiny()
    activate_memory_rows(model)
    toks = tokens()
    with torch.no_grad():
        logits, _, _ = model(toks)
    nll = token_nll(logits, toks)
    for K in (1, 2, 5):
        model.zero_grad(set_to_none=True)
        out = backward_sequences(model, toks, K, 1.0)
        assert out["loss"] == pytest.approx(nll.mean().item(), rel=1e-5)
        expected = [nll[:, s:s + C].mean().item() for s in range(0, SEQ_LEN, C)]
        assert out["segment_loss"] == pytest.approx(expected, rel=1e-5)


def test_one_window_over_the_whole_sequence_equals_full_backprop():
    _, model = tiny()
    activate_memory_rows(model)
    toks = tokens()
    token_nll(model(toks)[0], toks).mean().backward()
    full = {n: p.grad.clone() for n, p in model.added_parameters().items() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    backward_sequences(model, toks, K=6, scale=1.0)          # K > 5 segments: one window
    windowed = {n: p.grad for n, p in model.added_parameters().items() if p.grad is not None}
    assert full.keys() == windowed.keys()
    for n in full:
        torch.testing.assert_close(windowed[n], full[n], rtol=1e-4, atol=1e-7)
    # A shorter horizon truncates the gradient, but every window still reaches M_0.
    model.zero_grad(set_to_none=True)
    backward_sequences(model, toks, K=1, scale=1.0)
    added = model.added_parameters()
    assert added["layers.3.memory.W1"].grad.abs().sum() > 0
    assert any((added[n].grad - full[n]).abs().max() > 1e-6 for n in full if added[n].grad is not None)


def test_window_ends():
    assert train_module.window_ends(18, 4) == [3, 7, 11, 15, 18]
    assert train_module.window_ends(5, 1) == [1, 2, 3, 4, 5]
    assert train_module.window_ends(5, 2) == [1, 3, 5]
    assert train_module.window_ends(5, 5) == [4, 5]
    assert train_module.window_ends(5, 6) == [5]
    assert train_module.window_ends(1, 4) == [1]
    with pytest.raises(ValueError):
        train_module.window_ends(5, 0)
    for n in range(1, 30):
        for K in range(1, 10):
            ends = train_module.window_ends(n, K)
            sizes = [b - a for a, b in zip([0] + ends, ends)]
            assert ends[-1] == n and all(1 <= size <= K for size in sizes)


@pytest.mark.parametrize("K", [2, 4, 6, 8])
def test_no_cut_falls_on_a_cms_update(K):
    """CMS level l updates after segment s when s % (C_0 * 2^(l-1)) == 0; with an even K no
    cut but the sequence's last falls there, so each update reaches the next segment's loss."""
    cfg = load("qwen3_4b")
    S = cfg.train.seq_len // cfg.segment.C                       # 18
    periods = [cfg.cms.C_0 * 2 ** (l - 1) for l in range(1, cfg.cms.levels + 1)]
    updates = {s for p in periods for s in range(p, S, p)}       # updates with a next segment
    assert not updates & set(train_module.window_ends(S, K)[:-1])
    if K == 4:                                                   # cuts after K, 2K, ... would
        assert {4, 8, 12, 16} <= updates                         # all fall on updates


def test_backward_sequences_cuts_at_window_ends(monkeypatch):
    _, model = tiny()
    seen, ran = [], [0]
    forward_segment, real_cut = model.forward_segment, train_module.cut

    def counting_forward(*args, **kwargs):
        ran[0] += 1
        return forward_segment(*args, **kwargs)

    def recording_cut(m, states):
        seen.append(ran[0])
        return real_cut(m, states)

    monkeypatch.setattr(model, "forward_segment", counting_forward)
    monkeypatch.setattr(train_module, "cut", recording_cut)
    backward_sequences(model, tokens(), 2, 1.0)                  # 5 segments
    assert seen == [1, 3, 5]
    seen.clear(); ran[0] = 0
    backward_sequences(model, tokens(), 4, 1.0)
    assert seen == [3, 5]


def test_scale_multiplies_the_gradients():
    _, model = tiny()
    activate_memory_rows(model)
    toks = tokens()
    backward_sequences(model, toks, 2, 1.0)
    once = {n: p.grad.clone() for n, p in model.added_parameters().items() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    backward_sequences(model, toks, 2, 0.25)
    for n, g in once.items():
        torch.testing.assert_close(model.added_parameters()[n].grad, 0.25 * g)


# --- Stats and validation --------------------------------------------------------------------------

@torch.no_grad()
def test_layers_report_gate_means():
    _, model = tiny()
    _, _, masses = model(tokens()[:, :C])
    for l, stats in enumerate(masses[0]):
        assert {"sink", "h", "level_gates"} <= stats.keys()
        assert stats["level_gates"].shape == (3,)
        torch.testing.assert_close(stats["level_gates"], torch.full((3,), 0.5))  # U_l = 0, b_l = 0
        memory_keys = {"g", "eta", "theta", "alpha"}
        if l in model.memory_layers:
            assert memory_keys <= stats.keys()
            torch.testing.assert_close(stats["g"], torch.sigmoid(torch.tensor(-5.0)))
        else:
            assert not memory_keys & stats.keys()


def test_validate_reports_every_metric():
    cfg, model = tiny()
    out = validate(model, tokens(), C)
    assert len(out["segment_loss"]) == 5
    assert out["loss"] == pytest.approx(sum(out["segment_loss"][:4]) * C / (SEQ_LEN - 1)
                                        + out["segment_loss"][4] * 2 / (SEQ_LEN - 1), rel=1e-5)
    assert set(out["boundary"]) == {"boundary", "rest"} and math.isfinite(out["gap"])
    assert len(out["mass"]["sink"]) == N_LAYERS and len(out["mass"]["h"]) == len(model.memory_layers)
    assert set(out["gates"]["alpha"]) == set(model.memory_layers)
    assert set(out["gates"]["level_gates"]) == set(range(N_LAYERS))
    assert not any(p.grad is not None for p in model.added_parameters().values())
    n_segments = len(out["segment_loss"])
    assert set(out["recall"]["before"]) == set(out["recall"]["after"]) == set(model.memory_layers)
    assert set(out["h_keys"]["gain"]) == set(out["h_keys"]["score_std"]) == set(model.memory_layers)
    assert all(len(v) == n_segments for v in out["memory_drift"].values())
    assert set(out["memory_drift"]) == set(model.memory_layers)
    assert len(out["level_drift"]) == n_segments and all(len(row) == 3 for row in out["level_drift"])
    assert out["loss_by_source"] == {}                             # no sources passed


def test_validate_loss_by_source():
    _, model = tiny()
    toks = tokens()
    out = validate(model, toks, C, ["a", "b"])
    for i, name in enumerate(["a", "b"]):
        alone = validate(model, toks[i:i + 1], C)
        assert out["loss_by_source"][name] == pytest.approx(alone["loss"], rel=1e-6)
    assert out["loss"] == pytest.approx(sum(out["loss_by_source"].values()) / 2, rel=1e-6)


@torch.no_grad()
def test_memory_recall_and_drift_on_the_first_segment():
    _, model = tiny()
    toks = tokens()[:, :C]
    states = model.init_state(2)
    _, new_states, masses = model.forward_segment(toks, states)
    for l in model.memory_layers:
        layer, stats = model.layers[l], masses[l]
        # M_0 = (W1, b1, W2 = 0) answers 0 to every key, so the error before the write is all of v.
        assert stats["recall_before"].item() == pytest.approx(1.0, abs=1e-6)
        assert 0 <= stats["recall_after"] < stats["recall_before"]  # the write stores something
        drift = sum((p - p0).pow(2).flatten(1).sum(1)
                    for p, p0 in zip(new_states[l].memory.M_params, layer.memory.initial())).sqrt().mean()
        torch.testing.assert_close(stats["memory_drift"], drift)
        assert drift > 0
    for l in range(N_LAYERS):
        assert (masses[l]["level_drift"] == 0).all()               # no CMS update before segment 1


@torch.no_grad()
def test_level_drift_follows_the_schedule_and_step_bound():
    cfg, model = tiny()
    _, _, masses = model(tokens())                                 # eval path, 5 segments
    lr, C_0 = cfg.cms.inner_lr, cfg.cms.C_0
    for s, per_layer in enumerate(masses):                         # segment s uses s earlier updates' worth
        for l in range(N_LAYERS):
            drift = per_layer[l]["level_drift"]
            for level in range(1, 4):
                n_updates = s // (C_0 * 2 ** (level - 1))
                value = drift[level - 1].item()
                assert (value == 0) == (n_updates == 0), (s, l, level)
                assert value <= lr * n_updates + 1e-7                # each update moves a level by < lr


# --- The run and checkpoints -------------------------------------------------------------------------

def params(model):
    return {n: p.detach().clone() for n, p in model.added_parameters().items()}


def test_run_logs_saves_and_trains(tmp_path):
    cfg, model = tiny(steps=4)
    before = params(model)
    train(cfg, tmp_path, device="cpu", model=model)
    log = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in log] == [1, 2, 3, 4]
    assert ["val" in r for r in log] == [False, True, False, True]
    assert all(math.isfinite(r["loss"]) and r["grad_norm"] > 0 for r in log)
    assert set(log[0]["grad_norms"]) == {"M_0", "Wq", "read", "write"}
    step_tokens = cfg.train.grad_accum * cfg.train.batch_size * cfg.train.seq_len
    for r in log:
        assert r["peak_memory_gb"] is None                         # CPU: no CUDA peak
        assert r["tokens_per_second"] == pytest.approx(step_tokens / r["seconds"])
    assert set(log[1]["val"]["loss_by_source"]) == {"random"}
    assert log[1]["val"]["loss_by_source"]["random"] == pytest.approx(log[1]["val"]["loss"])
    assert (tmp_path / "train_state.pt").exists() and (tmp_path / "outer.pt").exists()
    assert not list(tmp_path.glob("*.tmp"))
    outer = torch.load(tmp_path / "outer.pt", weights_only=False)
    assert outer["step"] == 4 and outer["params"].keys() == before.keys()
    for n, p in model.added_parameters().items():
        torch.testing.assert_close(outer["params"][n], p.detach())
    assert any(not torch.equal(before[n], p) for n, p in params(model).items())
    # A finished run folder is not overwritten without --resume.
    with pytest.raises(FileExistsError):
        train(cfg, tmp_path, device="cpu", model=tiny(steps=4)[1])


def test_signal_saves_and_resume_continues_exactly(tmp_path, monkeypatch):
    cfg, model = tiny(steps=4)
    train(cfg, tmp_path / "full", device="cpu", model=model)
    full = params(model)

    # Interrupt after step 3 (not a save step): the handler finishes the step and saves it.
    original, calls = T.train_step, []

    def interrupted(*args, **kwargs):
        out = original(*args, **kwargs)
        calls.append(1)
        if len(calls) == 3:
            signal.raise_signal(signal.SIGINT)
        return out

    monkeypatch.setattr(T, "train_step", interrupted)
    cfg, model = tiny(steps=4)
    train(cfg, tmp_path / "split", device="cpu", model=model)
    monkeypatch.setattr(T, "train_step", original)
    assert torch.load(tmp_path / "split" / "train_state.pt", weights_only=False)["step"] == 3
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler   # handlers restored

    cfg, model = tiny(steps=4)
    train(cfg, tmp_path / "split", resume=True, device="cpu", model=model)
    for n, p in params(model).items():
        torch.testing.assert_close(p, full[n], rtol=0, atol=0)
    steps = [json.loads(line)["step"] for line in (tmp_path / "split" / "log.jsonl").read_text().splitlines()]
    assert steps == [1, 2, 3, 4]


def test_resume_refuses_a_changed_config(tmp_path):
    cfg, model = tiny(steps=2)
    train(cfg, tmp_path, device="cpu", model=model)
    cfg, model = tiny(steps=2, **{"train.lr": 1e-4})
    with pytest.raises(ValueError, match="train.lr"):
        train(cfg, tmp_path, resume=True, device="cpu", model=model)
