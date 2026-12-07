"""Step 6a: discrepancy, injection gate, CMS levels and level gates (forward path only)."""

import pytest
import torch
import torch.nn.functional as F

from poten.cms import (CMS, CMSState, Discrepancy, InjectionGate, LevelGates, causal_mean,
                       level_forward, rms_normalize)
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
