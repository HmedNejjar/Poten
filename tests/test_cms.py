"""Steps 6a and 6b: discrepancy, injection gate, CMS levels and level gates, inner-step helpers."""

import pytest
import torch
import torch.nn.functional as F

from dataclasses import replace

from poten.cms import (CMS, CMSState, Discrepancy, InjectionGate, LevelGates, activation_ratio,
                       causal_mean, inner_loss, level_forward, level_hidden, level_period,
                       normalized_step, rms_normalize)
from poten.config import load
from poten.memory import MLPMemory

B, T, D, D_K, M = 2, 7, 16, 6, 8
L = 3                                   # CMS levels (the qwen3_4b default)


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
    params = (randn(B, L, M, D, seed=1), randn(B, L, M, D, seed=2), randn(B, L, D, M, seed=3))
    n = randn(B, T, D, seed=4)
    out = level_forward(params, n)
    assert out.shape == (B, L, T, D)
    for b in range(B):
        for l in range(L):
            W_gate, W_up, W_down = (p[b, l] for p in params)
            ref = F.linear(F.silu(F.linear(n[b], W_gate)) * F.linear(n[b], W_up), W_down)
            torch.testing.assert_close(out[b, l], ref)
            phi = F.silu(F.linear(n[b], W_gate)) * F.linear(n[b], W_up)
            torch.testing.assert_close(level_hidden(params, n)[b, :, l], phi)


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

def stacked(h):
    """[h_0, h_1, ..., h_L] -> (h_0, h (B, L, T, d)), the LevelGates inputs."""
    return h[0], torch.stack(h[1:], dim=1)


def test_level_gates_start_at_sigmoid_bias():
    gates = LevelGates(D, cfg().cms)
    out = gates(*stacked([randn(B, T, D, seed=s) for s in range(4)]))
    assert out.shape == (3, B, T, D)
    torch.testing.assert_close(out, torch.full_like(out, 0.5))         # b_l = 0


def test_level_gates_match_full_rank_formula():
    gates = LevelGates(D, cfg().cms)
    randomize(gates, "U", "b")
    h = [randn(B, T, D, seed=s) for s in range(4)]
    out = gates(*stacked(h))
    joined = torch.cat(h, -1)
    for l in range(3):
        ref = torch.sigmoid(joined @ (gates.U[l] @ gates.V).T + gates.b[l])
        torch.testing.assert_close(out[l], ref)


def test_cms_returns_h0_exactly_at_init():
    cms = CMS(D, cfg().cms)
    h_0 = randn(B, T, D, seed=1).bfloat16()
    out, _ = cms(randn(B, T, D, seed=2).bfloat16(), h_0, cms.init_state(B), randn(B, T, D, seed=3))
    assert out.dtype == torch.float32
    assert torch.equal(out.to(torch.bfloat16), h_0)                    # W_down = 0


def test_cms_without_levels_is_h0():
    cms = CMS(D, cfg(**{"cms.levels": 0}).cms)
    h_0 = randn(B, T, D, seed=1)
    state = cms.init_state(B)
    assert state.levels == ()
    out, new = cms(randn(B, T, D, seed=2), h_0, state, randn(B, T, D, seed=3))
    assert torch.equal(out, h_0) and new is state


def test_cms_matches_formula_with_per_sequence_weights():
    cms = CMS(D, cfg().cms)
    randomize(cms.gates, "U")
    g = torch.Generator().manual_seed(7)
    # Different weights per sequence and level, as after inner updates.
    state = CMSState(tuple(torch.randn(B, *p.shape, generator=g) * 0.3 for p in cms.initial_levels()))
    n, h_0, x = randn(B, T, D, seed=1), randn(B, T, D, seed=2), randn(B, T, D, seed=3)
    out, new = cms(n, h_0, state, x)
    for b in range(B):
        h, phis = [h_0[b]], []
        for l in range(L):
            W_gate, W_up, W_down = (p[b, l] for p in state.levels)
            phi = F.silu(n[b] @ W_gate.T) * (n[b] @ W_up.T)
            phis.append(phi)
            h.append(phi @ W_down.T)
        summary = torch.cat(h, -1) @ cms.gates.V.T
        ref = h[0]
        for l in range(L):
            ref = ref + torch.sigmoid(summary @ cms.gates.U[l].T + cms.gates.b[l]) * h[l + 1]
        torch.testing.assert_close(out[b], ref)
        # S_l = max_i ||phi_l(n_i)|| / ||x_i|| per sequence and level.
        for l in range(L):
            torch.testing.assert_close(new.ratio[b, l], (phis[l].norm(dim=-1) / x[b].norm(dim=-1)).amax())


def test_cms_is_per_token():
    cms = CMS(D, cfg().cms)
    randomize(cms, "W_down")
    randomize(cms.gates, "U")
    state = cms.init_state(B)
    n, h_0, x = randn(B, T, D, seed=1), randn(B, T, D, seed=2), randn(B, T, D, seed=3)
    out, _ = cms(n, h_0, state, x)
    changed = n.clone()
    changed[:, 2] += 1.0
    diff = (cms(changed, h_0, state, x)[0] - out).abs().amax(dim=(0, 2))
    assert diff[2] > 0 and (diff[torch.arange(T) != 2] == 0).all()


def test_cms_init_state_is_a_view_of_the_initial_weights():
    cms = CMS(D, cfg().cms)
    state = cms.init_state(B)
    assert len(state.levels) == 3                           # W_gate, W_up, W_down, all levels
    for p, p0 in zip(state.levels, (cms.W_gate, cms.W_up, cms.W_down)):
        assert p.shape == (B, *p0.shape) and p0.shape[0] == L
        assert torch.equal(p[1], p0)
    # Gradients reach the initial weights through the per-sequence copies.
    randomize(cms.gates, "U")
    randomize(cms, "W_down")
    out, _ = cms(randn(B, T, D, seed=1), randn(B, T, D, seed=2), cms.init_state(B), randn(B, T, D, seed=3))
    out.sum().backward()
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


def test_due_levels_are_a_prefix():
    cms = CMS(D, cfg(**{"cms.C_0": 2}).cms)
    assert [cms.due_levels(s) for s in range(1, 17)] == [0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0, 3]


def test_cms_without_levels_has_no_parameters():
    cms = CMS(D, cfg(**{"cms.levels": 0}).cms)
    assert cms.initial_levels() == ()
    assert all(not n.startswith("W_") for n, _ in cms.named_parameters())


def test_level_period():
    assert [level_period(l, 2) for l in (1, 2, 3)] == [2, 4, 8]
    assert [level_period(l, 1) for l in (1, 2, 3)] == [1, 2, 4]
    with pytest.raises(ValueError):
        level_period(0, 2)


def level_params(seed=0, levels=L):
    return (randn(B, levels, M, D, seed=seed), randn(B, levels, M, D, seed=seed + 1),
            randn(B, levels, D, M, seed=seed + 2))


def per_level_norm(tensors):
    """(B, L): the norm of each sequence's level over its three matrices."""
    return torch.cat([t.reshape(*t.shape[:2], -1) for t in tensors], dim=2).norm(dim=2)


def test_normalized_step_formula_and_bound():
    lr = 0.1
    params = level_params()
    for ratio in (torch.tensor([[0.5, 4.0, 2.0], [3.0, 0.1, 1.0]]), torch.ones(B, L)):
        for scale in (1e-3, 1.0, 1e3):                      # small, medium and huge gradients
            grad = tuple(g * scale for g in level_params(seed=10))
            new = normalized_step(params, grad, lr, ratio)
            norm = per_level_norm(grad)
            for W, g, W_new in zip(params, grad, new):
                torch.testing.assert_close(W_new, W - (lr / (norm * ratio + 1)).view(B, L, 1, 1) * g)
            moved = per_level_norm([W_new - W for W, W_new in zip(params, new)])
            assert (moved * ratio < lr).all()               # ||Delta W_l|| < lr / S_l


def test_normalized_step_bounds_the_output_change_by_lr_times_the_residual():
    lr = 0.1
    W_gate, W_up, W_down = level_params()
    n, x = randn(B, T, D, seed=20), randn(B, T, D, seed=21) * 0.1
    params = (W_gate, W_up, W_down)
    S = activation_ratio(level_hidden(params, n), x)        # (B, L)
    # A step on W_down only (where the bound is exact), with a huge gradient.
    grad = (torch.zeros_like(W_gate), torch.zeros_like(W_up), randn(B, L, D, M, seed=22) * 1e3)
    new = normalized_step(params, grad, lr, S)
    change = (level_forward(new, n) - level_forward(params, n)).norm(dim=-1)   # (B, L, T)
    assert (change <= lr * x.norm(dim=-1)[:, None] * (1 + 1e-5)).all()
    # The old step (S = 1) breaks the bound here: ||phi|| is much larger than ||x||.
    old = normalized_step(params, grad, lr, torch.ones(B, L))
    assert ((level_forward(old, n) - level_forward(params, n)).norm(dim=-1) > lr * x.norm(dim=-1)[:, None]).any()


def test_normalized_step_norm_is_per_sequence():
    lr = 0.1
    params, grad, ratio = level_params(), level_params(seed=10), torch.full((B, L), 2.0)
    bigger = tuple(torch.cat([g[:1] * 100, g[1:]]) for g in grad)   # only sequence 0 changes
    a, b = normalized_step(params, grad, lr, ratio), normalized_step(params, bigger, lr, ratio)
    for x, y in zip(a, b):
        torch.testing.assert_close(x[1:], y[1:])
    # ... and per level: a bigger gradient in level 0 leaves levels 1 and 2 unchanged.
    louder = tuple(torch.cat([g[:, :1] * 100, g[:, 1:]], dim=1) for g in grad)
    c = normalized_step(params, louder, lr, ratio)
    for x, y in zip(a, c):
        torch.testing.assert_close(x[:, 1:], y[:, 1:])


def test_normalized_step_zero_gradient_is_finite_in_second_order():
    params = tuple(p.requires_grad_() for p in level_params())
    x = torch.ones((), requires_grad=True)
    grad = tuple(torch.zeros_like(p) * x for p in params)   # exactly zero, but part of a graph
    new = normalized_step(params, grad, 0.1, torch.full((B, L), 2.0))
    for W, W_new in zip(params, new):
        torch.testing.assert_close(W_new, W)
    sum(w.sum() for w in new).backward()
    assert torch.isfinite(x.grad) and all(torch.isfinite(p.grad).all() for p in params)


def test_inner_update_schedule_mean_and_reset():
    cms = CMS(D, cfg(**{"cms.C_0": 2, "cms.inner_lr": 0.1}).cms)
    state = cms.init_state(B)
    state = replace(state, ratio=torch.zeros(B, L))
    grads = tuple(torch.ones_like(W) for W in state.levels)
    expected = {2: {1}, 4: {1, 2}, 6: {1}, 8: {1, 2, 3}}
    since = [0, 0, 0]                                       # segments since each level's update
    g = torch.Generator().manual_seed(5)
    for s in range(1, 9):
        # What forward does: S_l <- max(S_l, this segment's ratio).
        state = replace(state, ratio=torch.maximum(state.ratio, torch.rand(B, L, generator=g) * 3))
        before = state
        state = cms.inner_update(state, grads)
        assert state.segment == s
        if not expected.get(s):
            assert all(x is y for x, y in zip(before.levels, state.levels))   # nothing due: no new tensors
        for l in (1, 2, 3):
            since[l - 1] += 1
            i = l - 1
            old, new = tuple(W[:, i:l] for W in before.levels), tuple(W[:, i:l] for W in state.levels)
            G = tuple(W[:, i] for W in state.grad_sum)
            if l in expected.get(s, set()):
                # Mean of identical gradients = one gradient, with S_l; then G_l, S_l reset.
                step = normalized_step(old, tuple(W[:, i:l] for W in grads), 0.1, before.ratio[:, i:l])
                for x, y in zip(step, new):
                    torch.testing.assert_close(y, x)
                assert all((g == 0).all() for g in G)
                assert (state.ratio[:, i] == 0).all()
                since[l - 1] = 0
            else:
                assert all(torch.equal(x, y) for x, y in zip(old, new))
                assert all((g == since[l - 1]).all() for g in G)
                assert torch.equal(state.ratio[:, i], before.ratio[:, i])


def test_inner_update_needs_the_ratio():
    cms = CMS(D, cfg().cms)
    state = cms.init_state(B)
    grads = tuple(torch.ones_like(W) for W in state.levels)
    with pytest.raises(ValueError):
        cms.inner_update(state, grads)


def test_forward_keeps_the_running_max_of_the_ratio():
    cms = CMS(D, cfg().cms)
    state = cms.init_state(B)
    assert state.ratio is None
    n1, n2 = randn(B, T, D, seed=1), randn(B, T, D, seed=2) * 3
    x1, x2 = randn(B, T, D, seed=3), randn(B, T, D, seed=4)
    _, s1 = cms(n1, randn(B, T, D, seed=5), state, x1)
    _, s2 = cms(n2, randn(B, T, D, seed=6), s1, x2)
    r1 = activation_ratio(level_hidden(state.levels, n1), x1)
    r2 = activation_ratio(level_hidden(state.levels, n2), x2)
    assert r1.shape == (B, L)
    torch.testing.assert_close(s1.ratio, r1)
    torch.testing.assert_close(s2.ratio, torch.maximum(r1, r2))
    assert not s2.ratio.requires_grad
