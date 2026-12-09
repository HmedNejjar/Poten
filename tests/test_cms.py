"""Steps 6a and 6b: discrepancy, injection gate, CMS levels and level gates, inner-step helpers."""

import pytest
import torch
import torch.nn.functional as F

from poten.cms import (CMS, CMSState, Discrepancy, InjectionGate, LevelGates, causal_mean,
                       inner_loss, level_forward, level_period, normalized_step, rms_normalize)
from poten.config import load
from poten.memory import MLPMemory

B, T, D, D_K, M = 2, 7, 16, 6, 8


def cfg(**overrides):
    args = [f"cms.hidden={M}", "cms.gate_rank=4", "discrepancy.gate_rank=3"]
    args += [f"{k}={v}" for k, v in overrides.items()]
    return load("qwen3_4b", overrides=args)


def randn(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def randomize(module, *names, std=0.3, seed=1):
    g = torch.Generator().manual_seed(seed)
    for name in names:
        p = getattr(module, name)
        p.copy_(torch.randn(p.shape, generator=g) * std)


# --- Plain functions ----------------------------------------------------------------------

def test_causal_mean_matches_loop():
    x = randn(B, T, D)
    out = causal_mean(x)
    for i in range(T):
        torch.testing.assert_close(out[:, i], x[:, :i + 1].mean(1))


def test_causal_mean_is_causal():
    x = randn(B, T, D)
    changed = x.clone()
    changed[:, 4] += 1.0
    diff = (causal_mean(changed) - causal_mean(x)).abs().amax(dim=(0, 2))
    assert (diff[:4] == 0).all() and (diff[4:] > 0).all()


def test_rms_normalize_unit_rms_and_scale_free():
    x = randn(B, T, D)
    out = rms_normalize(x)
    torch.testing.assert_close(out.pow(2).mean(-1), torch.ones(B, T), atol=1e-4, rtol=0)
    torch.testing.assert_close(rms_normalize(7.0 * x), out, atol=1e-5, rtol=1e-5)
    assert torch.isfinite(rms_normalize(torch.zeros(B, T, D))).all()


def test_level_forward_matches_per_sequence_swiglu():
    params = (randn(B, M, D, seed=1), randn(B, M, D, seed=2), randn(B, D, M, seed=3))
    n = randn(B, T, D, seed=4)
    out = level_forward(params, n)
    for b in range(B):
        W_gate, W_up, W_down = (p[b] for p in params)
        ref = F.linear(F.silu(F.linear(n[b], W_gate)) * F.linear(n[b], W_up), W_down)
        torch.testing.assert_close(out[b], ref)


# --- Injection gate and discrepancy -------------------------------------------------------------

def test_injection_gate_starts_at_sigmoid_bias():
    gate = InjectionGate(D, cfg().discrepancy)
    g = gate(randn(B, T, D, seed=1), randn(B, T, D, seed=2))
    assert g.shape == (B, T, D)
    torch.testing.assert_close(g, torch.full_like(g, torch.sigmoid(torch.tensor(-5.0)).item()))


def test_injection_gate_matches_formula_and_is_per_token():
    gate = InjectionGate(D, cfg().discrepancy)
    randomize(gate, "U_a", "U_d", "b_g")
    a, d_hat = randn(B, T, D, seed=1), randn(B, T, D, seed=2)
    g = gate(a, d_hat)
    ref = torch.sigmoid(a @ (gate.U_a @ gate.V_a).T + d_hat @ (gate.U_d @ gate.V_d).T + gate.b_g)
    torch.testing.assert_close(g, ref)
    changed = a.clone()
    changed[:, 3] += 1.0
    diff = (gate(changed, d_hat) - g).abs().amax(dim=(0, 2))
    assert diff[3] > 0 and (diff[torch.arange(T) != 3] == 0).all()


def memory_with_content(seed=2):
    memory = MLPMemory(D_K, 12)
    randomize(memory, "W2", seed=seed)          # W2 = 0 would make M(q) = 0
    return memory


def test_discrepancy_starts_as_prefix_mean():
    disc = Discrepancy(D, D_K, cfg().discrepancy)
    memory = memory_with_content()
    attn = randn(B, T, D, seed=3)
    d = disc(attn, randn(B, T, D, seed=4), randn(D_K, D, seed=5), memory, memory.init_state(B))
    torch.testing.assert_close(d, causal_mean(attn))           # Wo_cms = 0


def test_discrepancy_matches_formula():
    disc = Discrepancy(D, D_K, cfg().discrepancy)
    randomize(disc, "Wo_cms")
    memory = memory_with_content()
    state = memory.init_state(B)
    attn, attn_in_norm, Wq = randn(B, T, D, seed=3), randn(B, T, D, seed=4), randn(D_K, D, seed=5)
    d = disc(attn, attn_in_norm, Wq, memory, state)
    W1, b1, W2 = memory.W1, memory.b1, memory.W2
    for i in range(T):
        q = attn_in_norm[:, :i + 1].mean(1) @ Wq.T                     # (B, d_k)
        predicted = F.silu(q @ W1.T + b1) @ W2.T
        ref = attn[:, :i + 1].mean(1) - predicted @ disc.Wo_cms.T
        torch.testing.assert_close(d[:, i], ref)


def test_discrepancy_is_causal():
    disc = Discrepancy(D, D_K, cfg().discrepancy)
    randomize(disc, "Wo_cms")
    memory = memory_with_content()
    state = memory.init_state(B)
    attn, attn_in_norm, Wq = randn(B, T, D, seed=3), randn(B, T, D, seed=4), randn(D_K, D, seed=5)
    d = disc(attn, attn_in_norm, Wq, memory, state)
    for j in range(T):
        a2, n2 = attn.clone(), attn_in_norm.clone()
        a2[:, j] += 1.0
        n2[:, j] += 1.0
        diff = (disc(a2, n2, Wq, memory, state) - d).abs().amax(dim=(0, 2))
        assert (diff[:j] == 0).all() and diff[j] > 0


def test_discrepancy_reads_the_given_memory_state():
    disc = Discrepancy(D, D_K, cfg().discrepancy)
    randomize(disc, "Wo_cms")
    memory = memory_with_content()
    attn, attn_in_norm, Wq = randn(B, T, D, seed=3), randn(B, T, D, seed=4), randn(D_K, D, seed=5)
    state = memory.init_state(B)
    other = memory.init_state(B)
    other.M_params = (other.M_params[0], other.M_params[1], 2 * other.M_params[2])
    assert (disc(attn, attn_in_norm, Wq, memory, state)
            - disc(attn, attn_in_norm, Wq, memory, other)).abs().max() > 1e-4


# --- Level gates and CMS ----------------------------------------------------------------------

def test_level_gates_start_at_sigmoid_bias():
    gates = LevelGates(D, cfg().cms)
    out = gates([randn(B, T, D, seed=s) for s in range(4)])
    assert out.shape == (3, B, T, D)
    torch.testing.assert_close(out, torch.full_like(out, 0.5))         # b_l = 0


def test_level_gates_match_full_rank_formula():
    gates = LevelGates(D, cfg().cms)
    randomize(gates, "U", "b")
    h = [randn(B, T, D, seed=s) for s in range(4)]
    out = gates(h)
    stacked = torch.cat(h, -1)
    for l in range(3):
        ref = torch.sigmoid(stacked @ (gates.U[l] @ gates.V).T + gates.b[l])
        torch.testing.assert_close(out[l], ref)


def test_cms_returns_h0_exactly_at_init():
    cms = CMS(D, cfg().cms)
    h_0 = randn(B, T, D, seed=1).bfloat16()
    out = cms(randn(B, T, D, seed=2).bfloat16(), h_0, cms.init_state(B))
    assert out.dtype == torch.float32
    assert torch.equal(out.to(torch.bfloat16), h_0)                    # W_down = 0


def test_cms_without_levels_is_h0():
    cms = CMS(D, cfg(**{"cms.levels": 0}).cms)
    h_0 = randn(B, T, D, seed=1)
    state = cms.init_state(B)
    assert state.levels == ()
    assert torch.equal(cms(randn(B, T, D, seed=2), h_0, state), h_0)


def test_cms_matches_formula_with_per_sequence_weights():
    cms = CMS(D, cfg().cms)
    randomize(cms.gates, "U")
    g = torch.Generator().manual_seed(7)
    # Different weights per sequence, as after inner updates.
    state = CMSState(tuple(
        tuple(torch.randn(B, *p.shape, generator=g) * 0.3 for p in (wg, wu, wd))
        for wg, wu, wd in zip(cms.W_gate, cms.W_up, cms.W_down)))
    n, h_0 = randn(B, T, D, seed=1), randn(B, T, D, seed=2)
    out = cms(n, h_0, state)
    for b in range(B):
        h = [h_0[b]] + [level_forward(tuple(p[b:b + 1] for p in params), n[b:b + 1])[0]
                        for params in state.levels]
        summary = torch.cat(h, -1) @ cms.gates.V.T
        ref = h[0]
        for l in range(3):
            ref = ref + torch.sigmoid(summary @ cms.gates.U[l].T + cms.gates.b[l]) * h[l + 1]
        torch.testing.assert_close(out[b], ref)


def test_cms_is_per_token():
    cms = CMS(D, cfg().cms)
    with torch.no_grad():
        for w in cms.W_down:
            w.normal_(std=0.3)
    randomize(cms.gates, "U")
    state = cms.init_state(B)
    n, h_0 = randn(B, T, D, seed=1), randn(B, T, D, seed=2)
    out = cms(n, h_0, state)
    changed = n.clone()
    changed[:, 2] += 1.0
    diff = (cms(changed, h_0, state) - out).abs().amax(dim=(0, 2))
    assert diff[2] > 0 and (diff[torch.arange(T) != 2] == 0).all()


def test_cms_init_state_is_a_view_of_the_initial_weights():
    cms = CMS(D, cfg().cms)
    state = cms.init_state(B)
    assert len(state.levels) == 3
    for params, initial in zip(state.levels, zip(cms.W_gate, cms.W_up, cms.W_down)):
        for p, p0 in zip(params, initial):
            assert p.shape == (B, *p0.shape)
            assert torch.equal(p[1], p0)
    # Gradients reach the initial weights through the per-sequence copies.
    randomize(cms.gates, "U")
    for w in cms.W_down:
        with torch.no_grad():
            w.normal_(std=0.3)
    cms(randn(B, T, D, seed=1), randn(B, T, D, seed=2), cms.init_state(B)).sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in cms.parameters())


def test_config_rejects_bad_ranks():
    with pytest.raises(ValueError):
        cfg(**{"cms.gate_rank": 0})
    with pytest.raises(ValueError):
        cfg(**{"discrepancy.gate_rank": 0})
    with pytest.raises(ValueError):
        cfg(**{"cms.hidden": 0})

    with pytest.raises(ValueError):
        cfg(**{"cms.inner_lr": -1e-3})
    with pytest.raises(ValueError):
        cfg(**{"cms.C_0": 0})


# --- Inner-step helpers (6b) ---------------------------------------------------------

def test_inner_loss_matches_per_token_cross_entropy():
    V = 11
    logits, toks = randn(B, T, V, seed=3), torch.randint(0, V, (B, T), generator=torch.Generator().manual_seed(4))
    per_seq = [sum(F.cross_entropy(logits[b, i], toks[b, i + 1]) for i in range(T - 1)) / (T - 1) for b in range(B)]
    torch.testing.assert_close(inner_loss(logits, toks), sum(per_seq))
    # Summed over the batch: one sequence's loss does not depend on what else is in the batch.
    torch.testing.assert_close(inner_loss(logits[:1], toks[:1]), per_seq[0])
    # The last position (its target is in the next segment) is not used.
    changed = logits.clone()
    changed[:, -1] += 5.0
    torch.testing.assert_close(inner_loss(changed, toks), inner_loss(logits, toks))
    assert inner_loss(logits[:, :1], toks[:, :1]) is None


def test_level_period():
    assert [level_period(l, 2) for l in (1, 2, 3)] == [2, 4, 8]
    assert [level_period(l, 1) for l in (1, 2, 3)] == [1, 2, 4]
    with pytest.raises(ValueError):
        level_period(0, 2)


def level_params(seed=0):
    return (randn(B, M, D, seed=seed), randn(B, M, D, seed=seed + 1), randn(B, D, M, seed=seed + 2))


def per_sequence_norm(tensors):
    return torch.cat([t.reshape(B, -1) for t in tensors], dim=1).norm(dim=1)


def test_normalized_step_formula_and_bound():
    lr = 0.1
    params = level_params()
    for scale in (1e-3, 1.0, 1e3):                          # small, medium and huge gradients
        grad = tuple(g * scale for g in level_params(seed=10))
        new = normalized_step(params, grad, lr)
        norm = per_sequence_norm(grad)
        for W, g, W_new in zip(params, grad, new):
            torch.testing.assert_close(W_new, W - (lr / (norm + 1)).view(B, 1, 1) * g)
        moved = per_sequence_norm([W_new - W for W, W_new in zip(params, new)])
        assert (moved < lr).all()


def test_normalized_step_norm_is_per_sequence():
    lr = 0.1
    params, grad = level_params(), level_params(seed=10)
    bigger = tuple(torch.cat([g[:1] * 100, g[1:]]) for g in grad)   # only sequence 0 changes
    a, b = normalized_step(params, grad, lr), normalized_step(params, bigger, lr)
    for x, y in zip(a, b):
        torch.testing.assert_close(x[1:], y[1:])


def test_normalized_step_zero_gradient_is_finite_in_second_order():
    params = tuple(p.requires_grad_() for p in level_params())
    x = torch.ones((), requires_grad=True)
    grad = tuple(torch.zeros_like(p) * x for p in params)   # exactly zero, but part of a graph
    new = normalized_step(params, grad, 0.1)
    for W, W_new in zip(params, new):
        torch.testing.assert_close(W_new, W)
    sum(w.sum() for w in new).backward()
    assert torch.isfinite(x.grad) and all(torch.isfinite(p.grad).all() for p in params)


def test_inner_update_schedule_mean_and_reset():
    cms = CMS(D, cfg(**{"cms.C_0": 2, "cms.inner_lr": 0.1}).cms)
    state = cms.init_state(B)
    grads = tuple(tuple(torch.ones_like(W) for W in params) for params in state.levels)
    expected = {2: {1}, 4: {1, 2}, 6: {1}, 8: {1, 2, 3}}
    since = [0, 0, 0]                                       # segments since each level's update
    for s in range(1, 9):
        before = state
        state = cms.inner_update(state, grads)
        assert state.segment == s
        for l in (1, 2, 3):
            since[l - 1] += 1
            old, new, G = before.levels[l - 1], state.levels[l - 1], state.grad_sum[l - 1]
            if l in expected.get(s, set()):
                # Mean of identical gradients = one gradient; then G_l resets to zero.
                for x, y in zip(normalized_step(old, grads[l - 1], 0.1), new):
                    torch.testing.assert_close(y, x)
                assert all((g == 0).all() for g in G)
                since[l - 1] = 0
            else:
                assert all(x is y for x, y in zip(old, new))
                assert all((g == since[l - 1]).all() for g in G)
