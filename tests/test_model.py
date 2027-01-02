"""Steps 5, 6a and 6b: wrapped layers, discrepancy, CMS, its inner step and the segment loop
on a tiny random Qwen3.

Set POTEN_INTEGRATION=1 to also run the step-0 check on Qwen3-4B (needs a GPU with
more than 8 GB and the weights from the Hub).
"""

import os

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from poten.cms import inner_loss, normalized_step
from poten.config import load
from poten.metrics import boundary_loss, mean_mass, relative_gap, token_nll
from poten.model import PotenModel, memory_layer_ids, segmented_base_logits

C, VOCAB, N_LAYERS = 8, 100, 8
NEG_INF = float("-inf")


def tiny_model(seed=0, **overrides):
    torch.manual_seed(seed)
    qc = Qwen3Config(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                     intermediate_size=128, num_hidden_layers=N_LAYERS, vocab_size=VOCAB,
                     attn_implementation="eager")
    base = Qwen3ForCausalLM(qc).eval()
    args = [f"segment.C={C}", "memory.d_k=8", "memory.hidden=16", "memory.chunk_size=4",
            "cms.hidden=16", "cms.gate_rank=4", "discrepancy.gate_rank=4"]
    args += [f"{k}={v}" for k, v in overrides.items()]
    return PotenModel(base, load("qwen3_4b", overrides=args))


def tokens(L=20, seed=1):
    return torch.randint(0, VOCAB, (2, L), generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def switch_off_extra_rows(model):
    """b = b_sink = b_g = -inf: no h or sink rows and no d injection (CMS levels are 0 at init)."""
    for layer in model.layers:
        layer.attn.b_sink.fill_(NEG_INF)
        if layer.has_memory:
            layer.attn.b.fill_(NEG_INF)
            layer.discrepancy.gate.b_g.fill_(NEG_INF)


@torch.no_grad()
def activate_memory_rows(model):
    """Nonzero memory and sink rows, discrepancy and CMS levels, so every path carries information."""
    g = torch.Generator().manual_seed(5)

    def randomize(module, *names, std=1.0):
        for name in names:
            p = getattr(module, name)
            p.copy_(torch.randn(p.shape, generator=g) * std)

    for layer in model.layers:
        randomize(layer.attn, "K_sink", "V_sink")
        randomize(layer.cms, "W_down", std=0.1)
        randomize(layer.cms.gates, "U", std=0.1)
        if layer.has_memory:
            randomize(layer.attn, "Wk_h", "Wv_h")
            layer.attn.h_key_gain.fill_(1.0)
            layer.attn.b.fill_(0.0)
            randomize(layer.discrepancy, "Wo_cms", std=0.1)
            randomize(layer.discrepancy.gate, "U_a", "U_d", std=0.1)


# --- Structure ---------------------------------------------------------------------------

def test_memory_layer_ids():
    cfg = load("qwen3_4b").memory.layers
    assert memory_layer_ids(36, cfg) == [3, 7, 11, 15, 19, 23, 27, 31, 35]
    assert memory_layer_ids(8, cfg) == [3, 7]


def test_base_frozen_and_added_parameters_float32():
    model = tiny_model()
    assert not any(p.requires_grad for p in model.base.parameters())
    added = model.added_parameters()
    assert added and all(p.dtype == torch.float32 for p in added.values())
    memory_names = {n.split(".", 2)[2] for n in added if n.startswith("layers.3.")}
    assert {"Wk_w", "Wv_w", "query.Wq", "query.w_s", "memory.W1", "memory.b1", "memory.W2",
            "attn.Wk_h", "attn.Wv_h", "attn.b", "attn.K_sink", "attn.V_sink", "attn.b_sink"} <= memory_names
    plain_names = {n.split(".", 2)[2] for n in added if n.startswith("layers.0.")}
    assert {"discrepancy.Wo_cms", "discrepancy.gate.U_a", "discrepancy.gate.b_g"} <= memory_names
    cms_names = {"cms.W_gate", "cms.W_up", "cms.W_down", "cms.gates.V", "cms.gates.U", "cms.gates.b"}
    assert plain_names == {"attn.K_sink", "attn.V_sink", "attn.b_sink"} | cms_names


def test_state_only_in_memory_layers():
    model = tiny_model()
    with torch.no_grad():
        _, states, masses = model(tokens())
    assert [s.memory is not None for s in states] == [i in (3, 7) for i in range(N_LAYERS)]
    assert len(masses) == 3 and len(masses[0]) == N_LAYERS      # 20 tokens -> segments 8, 8, 4
    for i in (3, 7):
        assert states[i].memory.M_params[2].abs().sum() > 0     # the writes changed W2


def test_rejects_segment_longer_than_C():
    model = tiny_model()
    with pytest.raises(ValueError):
        model.forward_segment(tokens(L=C + 1), model.init_state(2))


# --- Step-0 parity -------------------------------------------------------------------------

@torch.no_grad()
def test_parity_with_segmented_base_when_rows_are_off():
    model = tiny_model(**{"cms.inner_lr": 0})                  # updates would move W_down off 0
    switch_off_extra_rows(model)
    toks = tokens()                                             # includes a short last segment
    logits, _, masses = model(toks)
    torch.testing.assert_close(logits, segmented_base_logits(model.base, toks, C))
    assert all(m["sink"] == 0 and m["h"] == 0 for seg in masses for m in seg)


@torch.no_grad()
def test_step0_report_runs():
    model = tiny_model()
    toks = tokens()
    logits, _, masses = model(toks)
    nll, ref = token_nll(logits, toks), token_nll(segmented_base_logits(model.base, toks, C), toks)
    gap = relative_gap(nll, ref)
    assert abs(gap) < 0.5                                       # sanity only: there is no threshold
    mass = mean_mass(masses, model.memory_layers)
    assert len(mass["sink"]) == N_LAYERS and len(mass["h"]) == 2
    assert all(0 < m < 1 for m in mass["sink"] + mass["h"])
    split = boundary_loss(nll, C, width=2)
    assert set(split) == {"boundary", "rest"}


# --- Causality and state ----------------------------------------------------------------------

@torch.no_grad()
def test_causal_across_segments():
    model = tiny_model()
    activate_memory_rows(model)
    toks = tokens()
    logits, _, _ = model(toks)
    for j in range(toks.shape[1]):
        changed_toks = toks.clone()
        changed_toks[:, j] = (changed_toks[:, j] + 1) % VOCAB
        changed = (model(changed_toks)[0] - logits).abs().amax(dim=(0, 2)) > 1e-5
        assert not changed[:j].any(), f"token {j} changed an earlier logit"
        assert changed[j]


@torch.no_grad()
def test_segments_interact_only_through_memory():
    model = tiny_model()
    toks = tokens(L=2 * C)
    later = toks[:, C:]
    fresh = model.forward_segment(later, model.init_state(2))[0]

    # With Wk_h = Wv_h = 0 the memory read has no effect, so segment 2 ignores segment 1.
    carried = model(toks)[0][:, C:]
    torch.testing.assert_close(carried, fresh)

    # With active memory rows, segment 1 reaches segment 2 through M.
    activate_memory_rows(model)
    fresh = model.forward_segment(later, model.init_state(2))[0]
    carried = model(toks)[0][:, C:]
    assert (carried - fresh).abs().max() > 1e-4


@torch.no_grad()
def test_forward_equals_manual_segment_loop():
    model = tiny_model(**{"cms.inner_lr": 0})                  # the loop without CMS updates
    activate_memory_rows(model)
    toks = tokens()
    states = model.init_state(2)
    parts = []
    for s in range(0, toks.shape[1], C):
        out, states, _ = model.forward_segment(toks[:, s:s + C], states)
        parts.append(out)
    torch.testing.assert_close(model(toks)[0], torch.cat(parts, dim=1))


@torch.no_grad()
def test_raw_pool_input_runs():
    model = tiny_model(**{"memory_query.pool_input": "raw"})
    logits, _, _ = model(tokens())
    assert torch.isfinite(logits).all()


def test_gradients_reach_every_added_parameter_once_memory_is_open():
    # At init Wk_h = Wv_h = 0, so nothing upstream of h gets a gradient. With them
    # nonzero, the outer loss reaches every added parameter, through the writes too.
    model = tiny_model()
    activate_memory_rows(model)
    with torch.no_grad():
        for i in model.memory_layers:
            model.layers[i].memory.W2.normal_(std=0.3)
    toks = tokens()
    token_nll(model(toks)[0], toks).mean().backward()
    missing = [n for n, p in model.added_parameters().items() if p.grad is None or p.grad.abs().sum() == 0]
    assert missing == []


def test_initial_gradients_stop_at_h():
    model = tiny_model()
    toks = tokens()
    token_nll(model(toks)[0], toks).mean().backward()
    added = model.added_parameters()
    assert added["layers.3.attn.Wv_h"].grad.abs().sum() > 0     # h != 0 from segment 2 on
    assert added["layers.3.query.Wq"].grad is None or added["layers.3.query.Wq"].grad.abs().sum() == 0


@torch.no_grad()
def test_stats_off_changes_nothing_but_the_stats():
    model = tiny_model()
    activate_memory_rows(model)
    toks = tokens()[:, :C]
    with_stats, states_a, masses = model.forward_segment(toks, model.init_state(2))
    without, states_b, empty = model.forward_segment(toks, model.init_state(2), stats=False)
    assert torch.equal(with_stats, without)
    assert all(m for m in masses) and all(m == {} for m in empty)
    for a, b in zip(states_a, states_b):
        assert torch.equal(a.cms.ratio, b.cms.ratio)
        if a.memory is not None:
            assert all(torch.equal(x, y) for x, y in zip(a.memory.M_params, b.memory.M_params))


# --- CMS inner step (6b) ---------------------------------------------------------------------

def level_weights(states):
    """Every layer's level weights, flat in the order cms_inner_step uses."""
    return [W for st in states for W in st.cms.levels]


def run_segments(model, toks, create_graph=False):
    """The training loop by hand; returns the states after each segment, and each layer's
    level ratios S_l just before each inner step."""
    states, history, ratios = model.init_state(toks.shape[0]), [], []
    for s in range(0, toks.shape[1], C):
        seg = toks[:, s:s + C]
        states = model.segment_level_views(states)
        logits, states, _ = model.forward_segment(seg, states)
        ratios.append([st.cms.ratio for st in states])
        states = model.cms_inner_step(logits, seg, states, create_graph)
        history.append(states)
    return history, ratios


def test_levels_update_exactly_on_schedule_and_by_less_than_lr_over_ratio():
    model = tiny_model()
    activate_memory_rows(model)
    lr = model.layers[0].cms.inner_lr
    history, ratios = run_segments(model, tokens(L=8 * C))
    expected = {2: {1}, 4: {1, 2}, 6: {1}, 8: {1, 2, 3}}
    previous = model.init_state(2)
    for s, (states, ratio) in enumerate(zip(history, ratios), start=1):
        for layer_before, layer_after, S in zip(previous, states, ratio):
            assert layer_after.cms.segment == s
            for l in (1, 2, 3):
                old = [W[:, l - 1] for W in layer_before.cms.levels]
                new = [W[:, l - 1] for W in layer_after.cms.levels]
                moved = torch.cat([(b - a).reshape(2, -1) for a, b in zip(old, new)], dim=1).norm(dim=1)
                if l in expected.get(s, set()):
                    # ||Delta W_l|| = lr ||g|| / (||g|| S + 1) < lr / S
                    assert (moved > 0).all() and (moved * S[:, l - 1] < lr).all()
                    assert (layer_after.cms.ratio[:, l - 1] == 0).all()    # S_l resets
                else:
                    assert (moved == 0).all()
                    assert torch.equal(layer_after.cms.ratio[:, l - 1], S[:, l - 1])
        previous = states


def test_inner_step_matches_manual_autograd():
    model = tiny_model()
    activate_memory_rows(model)
    toks = tokens(L=2 * C)
    lr, L = model.layers[0].cms.inner_lr, 3
    states = model.init_state(2)
    initial = level_weights(states)
    grads = []
    for s in (0, C):
        seg = toks[:, s:s + C]
        states = model.segment_level_views(states)              # gradient of this segment only
        logits, states, _ = model.forward_segment(seg, states)
        grads.append(torch.autograd.grad(inner_loss(logits, seg), level_weights(states), retain_graph=True))
        ratios = [st.cms.ratio for st in states]                # S_l over both segments
        states = model.cms_inner_step(logits, seg, states, create_graph=False)
    # After segment 2 only level 1 has updated, with the mean of the two segments' gradients.
    for k, st in enumerate(states):
        idx = slice(k * 3, k * 3 + 3)                           # this layer's (W_gate, W_up, W_down)
        for l in range(L):
            level = slice(l, l + 1)
            g_sum = tuple(a[:, level] + b[:, level] for a, b in zip(grads[0][idx], grads[1][idx]))
            start = tuple(W[:, level] for W in initial[idx])
            now = tuple(W[:, level] for W in st.cms.levels)
            G_now = tuple(G[:, level] for G in st.cms.grad_sum)
            if l == 0:
                expected = normalized_step(start, tuple(g / 2 for g in g_sum), lr, ratios[k][:, level])
                for x, y in zip(now, expected):
                    torch.testing.assert_close(x, y)
                assert all((G == 0).all() for G in G_now)
            else:
                for x, y in zip(now, start):
                    assert torch.equal(x, y)
                for G, g in zip(G_now, g_sum):
                    torch.testing.assert_close(G, g)


@torch.no_grad()
def test_inner_lr_zero_equals_forward_without_updates():
    toks = tokens(L=4 * C)

    def manual(model):
        states, parts = model.init_state(2), []
        for s in range(0, toks.shape[1], C):
            out, states, _ = model.forward_segment(toks[:, s:s + C], states)
            parts.append(out)
        return torch.cat(parts, dim=1)

    model = tiny_model(**{"cms.inner_lr": 0})
    activate_memory_rows(model)
    torch.testing.assert_close(model(toks)[0], manual(model))
    # With updates on, the first two segments are unchanged and the update after segment 2
    # changes what follows.
    model = tiny_model()
    activate_memory_rows(model)
    with_updates, without = model(toks)[0], manual(model)
    torch.testing.assert_close(with_updates[:, :2 * C], without[:, :2 * C])
    assert (with_updates[:, 2 * C:] - without[:, 2 * C:]).abs().max() > 1e-5


def test_eval_and_training_forward_agree():
    model = tiny_model()
    activate_memory_rows(model)
    toks = tokens(L=4 * C + 3)
    train_logits, _, _ = model(toks)                                 # second order
    with torch.no_grad():
        eval_logits, eval_states, _ = model(toks)                    # first order, fresh leaves
    torch.testing.assert_close(eval_logits, train_logits.detach())
    assert not eval_logits.requires_grad
    for st in eval_states:
        tensors = [*st.cms.levels, *st.cms.grad_sum]
        if st.memory is not None:
            tensors += [*st.memory.M_params, *st.memory.U]
        assert not any(t.requires_grad for t in tensors)


@torch.no_grad()
def test_causal_with_cms_updates():
    model = tiny_model()
    activate_memory_rows(model)
    toks = tokens(L=4 * C + 3)                                       # level 1 updates twice, level 2 once
    logits, _, _ = model(toks)
    for j in range(toks.shape[1]):
        changed_toks = toks.clone()
        changed_toks[:, j] = (changed_toks[:, j] + 1) % VOCAB
        changed = (model(changed_toks)[0] - logits).abs().amax(dim=(0, 2)) > 1e-5
        assert not changed[:j].any(), f"token {j} changed an earlier logit"
        assert changed[j]


def outer_gradients(second_order):
    model = tiny_model(**{"cms.second_order": second_order})
    activate_memory_rows(model)
    with torch.no_grad():
        for i in model.memory_layers:
            model.layers[i].memory.W2.normal_(std=0.3)
    toks = tokens(L=5 * C)                                           # two updates of level 1
    token_nll(model(toks)[0], toks).mean().backward()
    return {n: p.grad for n, p in model.added_parameters().items()}


def test_first_and_second_order_both_train_and_differ():
    first, second = outer_gradients(False), outer_gradients(True)
    for grads in (first, second):
        assert all(g is not None and torch.isfinite(g).all() for g in grads.values())
        # Through two CMS updates with the memory active, the writes still get gradients.
        assert grads["layers.3.Wk_w"].abs().sum() > 0
        assert grads["layers.0.cms.W_down"].abs().sum() > 0
    diff = max((first[n] - second[n]).abs().max() / (second[n].abs().max() + 1e-12) for n in first)
    assert diff > 1e-4


# --- Metrics ---------------------------------------------------------------------------------

def test_token_nll_and_boundary_split():
    logits = torch.randn(2, 6, 10)
    toks = torch.randint(0, 10, (2, 6))
    nll = token_nll(logits, toks)
    manual = -logits[:, :-1].log_softmax(-1).gather(-1, toks[:, 1:, None])[..., 0]
    torch.testing.assert_close(nll, manual)
    assert relative_gap(nll, nll) == 0
    split = boundary_loss(nll, C=3, width=1)                    # predictions from positions 0 and 3
    torch.testing.assert_close(torch.tensor(split["boundary"]), nll[:, [0, 3]].mean())
    torch.testing.assert_close(torch.tensor(split["rest"]), nll[:, [1, 2, 4]].mean())


# --- Qwen3-4B ------------------------------------------------------------------------------------

@pytest.mark.skipif(os.environ.get("POTEN_INTEGRATION") != "1", reason="set POTEN_INTEGRATION=1 to run on Qwen3-4B")
@torch.no_grad()
def test_step0_on_qwen3_4b():
    from transformers import AutoTokenizer

    cfg = load("qwen3_4b")
    device = "cuda"
    model = PotenModel.from_pretrained(cfg, device=device)
    text = " ".join(["The quick brown fox jumps over the lazy dog."] * 120)
    toks = AutoTokenizer.from_pretrained(cfg.model.name)(text, return_tensors="pt").input_ids[:, :3 * cfg.segment.C]
    toks = toks.to(device)
    ref = segmented_base_logits(model.base, toks, cfg.segment.C)

    logits, _, masses = model(toks)
    gap = relative_gap(token_nll(logits, toks), token_nll(ref, toks))
    print(f"\nstep-0 gap at b = {cfg.memory_query.b_init}: {gap:.4%}")
    print("mass:", mean_mass(masses, model.memory_layers))

    switch_off_extra_rows(model)
    for layer in model.layers:
        layer.cms.inner_lr = 0.0                                # updates would move W_down off 0
    logits, _, _ = model(toks)
    torch.testing.assert_close(logits.float(), ref.float(), atol=1e-2, rtol=1e-2)
