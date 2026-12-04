"""Step 1: linear memory fixture, chunked parallel write and write gates."""

import pytest
import torch

from poten.config import load
from poten.gates import WriteGates
from poten.memory import MemoryState, init_state, read, write

DT = torch.float64


def write_reference(M, k, v, eta, theta, alpha, chunk_size):
    """Token-by-token loop with every gradient frozen at its chunk-start memory."""
    U = torch.zeros_like(M)
    T = k.shape[1]
    for s in range(0, T, chunk_size):
        M_s = M
        G_c = (k[:, s:s + chunk_size].detach() ** 2).sum(dim=(-1, -2))
        for i in range(s, min(s + chunk_size, T)):
            err = torch.einsum("bij,bj->bi", M_s, k[:, i]) - v[:, i]
            g = err[:, :, None] * k[:, i, None, :]
            th = theta[:, i] / (G_c + 1)
            U = eta[:, i, None, None] * U - th[:, None, None] * g
            M = (1 - alpha[:, i, None, None]) * M + U
    return M, U


def random_inputs(B=3, T=37, d_k=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    M0 = torch.randn(d_k, d_k, generator=g, dtype=DT)
    k = torch.randn(B, T, d_k, generator=g, dtype=DT)
    v = torch.randn(B, T, d_k, generator=g, dtype=DT)
    eta = 0.5 * torch.rand(B, T, generator=g, dtype=DT)
    theta = torch.rand(B, T, generator=g, dtype=DT)
    alpha = 0.01 * torch.rand(B, T, generator=g, dtype=DT)
    return M0, k, v, eta, theta, alpha


def test_hand_check():
    state = init_state(torch.zeros(2, 2, dtype=DT), 1)
    k = torch.tensor([[[1.0, 0.0]]], dtype=DT)
    v = torch.tensor([[[1.0, 1.0]]], dtype=DT)
    zero = torch.zeros(1, 1, dtype=DT)
    out = write(state, k, v, zero, torch.full((1, 1), 0.5, dtype=DT), zero, 1)
    # G = 1, th = 0.5 / 2 = 0.25, g = (0 - v) k^T = [[-1, 0], [-1, 0]]
    expected = torch.tensor([[[0.25, 0.0], [0.25, 0.0]]], dtype=DT)
    torch.testing.assert_close(out.M, expected)


def test_closed_form_gradient():
    g = torch.Generator().manual_seed(1)
    M = torch.randn(4, 4, generator=g, dtype=DT, requires_grad=True)
    k, v = torch.randn(4, generator=g, dtype=DT), torch.randn(4, generator=g, dtype=DT)
    loss = 0.5 * ((M @ k - v) ** 2).sum()
    (auto,) = torch.autograd.grad(loss, M)
    torch.testing.assert_close(auto, torch.outer(M.detach() @ k - v, k))


@pytest.mark.parametrize("chunk_size", [1, 2, 4, 16, 37, 64])
def test_parallel_matches_reference(chunk_size):
    M0, k, v, eta, theta, alpha = random_inputs()
    out = write(init_state(M0, 3), k, v, eta, theta, alpha, chunk_size)
    M_ref, U_ref = write_reference(init_state(M0, 3).M, k, v, eta, theta, alpha, chunk_size)
    torch.testing.assert_close(out.M, M_ref)
    torch.testing.assert_close(out.U, U_ref)


def test_batch_rows_are_independent():
    M0, k, v, eta, theta, alpha = random_inputs(B=3)
    full = write(init_state(M0, 3), k, v, eta, theta, alpha, 4)
    for b in range(3):
        sl = slice(b, b + 1)
        alone = write(init_state(M0, 1), k[sl], v[sl], eta[sl], theta[sl], alpha[sl], 4)
        torch.testing.assert_close(full.M[sl], alone.M)


def test_momentum_resets_and_state_untouched():
    M0, k, v, eta, theta, alpha = random_inputs(B=2)
    state = init_state(M0, 2)
    M_before = state.M.clone()
    dirty = MemoryState(state.M, torch.randn_like(state.M))
    a = write(state, k, v, eta, theta, alpha, 4)
    b = write(dirty, k, v, eta, theta, alpha, 4)
    torch.testing.assert_close(a.M, b.M)  # incoming U is ignored: U resets each segment
    torch.testing.assert_close(state.M, M_before)  # no in-place change


@pytest.mark.parametrize("repeats", [1, 4, 16])
def test_no_overshoot_within_a_chunk(repeats):
    # Same key repeated in one chunk at full theta, no momentum or forgetting.
    # The chunk's step must shrink the error without passing it.
    g = torch.Generator().manual_seed(2)
    d_k = 6
    M0 = torch.randn(d_k, d_k, generator=g, dtype=DT)
    key = 3.0 * torch.randn(d_k, generator=g, dtype=DT)
    k = key.expand(1, repeats, d_k)
    v = torch.randn(d_k, generator=g, dtype=DT).expand(1, repeats, d_k)
    zero = torch.zeros(1, repeats, dtype=DT)
    one = torch.ones(1, repeats, dtype=DT)
    out = write(init_state(M0, 1), k, v, zero, one, zero, repeats)
    before = M0 @ key - v[0, 0]
    after = out.M[0] @ key - v[0, 0]
    assert (after.norm() < before.norm()).item()
    assert (after @ before > 0).item()  # same direction: the step did not pass the target


def test_gradients_reach_inputs():
    M0, k, v, eta, theta, alpha = random_inputs(B=2, T=20)
    M0.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)
    eta.requires_grad_(True)
    theta.requires_grad_(True)
    alpha.requires_grad_(True)
    out = write(init_state(M0, 2), k, v, eta, theta, alpha, 4)
    out.M.square().sum().backward()
    for name, t in [("M0", M0), ("k", k), ("v", v), ("eta", eta), ("theta", theta), ("alpha", alpha)]:
        assert t.grad is not None and t.grad.abs().sum() > 0, name


def test_read_shape_and_value():
    M0 = torch.randn(5, 5, dtype=DT)
    q = torch.randn(2, 3, 5, dtype=DT)
    out = read(init_state(M0, 2), q)
    assert out.shape == (2, 3, 5)
    torch.testing.assert_close(out[1, 2], M0 @ q[1, 2])


def test_gates_start_values_and_bounds():
    cfg = load("qwen3_4b").memory.gates
    gates = WriteGates(8, cfg)
    eta, theta, alpha = gates(torch.zeros(2, 5, 8))
    assert eta.shape == theta.shape == alpha.shape == (2, 5)
    sig = torch.sigmoid
    torch.testing.assert_close(eta, torch.full_like(eta, cfg.eta_max * sig(torch.tensor(cfg.eta_bias)).item()))
    torch.testing.assert_close(theta, torch.full_like(theta, cfg.theta_max * sig(torch.tensor(cfg.theta_bias)).item()))
    torch.testing.assert_close(alpha, torch.full_like(alpha, cfg.alpha_max * sig(torch.tensor(cfg.alpha_bias)).item()))

    with torch.no_grad():
        gates.proj.weight.normal_(std=10.0)
    eta, theta, alpha = gates(torch.randn(4, 50, 8))
    for value, cap in [(eta, cfg.eta_max), (theta, cfg.theta_max), (alpha, cfg.alpha_max)]:
        # >= 0, not > 0: a very negative logit underflows to exactly 0 in float32.
        assert (value >= 0).all() and (value <= cap).all()


def test_gates_and_write_backprop_together():
    cfg = load("qwen3_4b").memory.gates
    gates = WriteGates(8, cfg)
    a = torch.randn(2, 12, 8)
    k, v = torch.randn(2, 12, 4), torch.randn(2, 12, 4)
    eta, theta, alpha = gates(a)
    out = write(init_state(torch.randn(4, 4), 2), k, v, eta, theta, alpha, 4)
    out.M.square().sum().backward()
    assert gates.proj.weight.grad.abs().sum() > 0
