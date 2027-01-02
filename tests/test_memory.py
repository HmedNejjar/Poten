"""Steps 1-2: MLP memory, chunked parallel write and write gates."""

import math

import pytest
import torch
import torch.nn.functional as F

from poten.config import load
from poten.gates import WriteGates
from poten.memory import MLPMemory, MemoryState, build_memory, mlp_forward, mlp_sensitivity, write

DT = torch.float64


def per_sequence(x, like):
    return x.view(-1, *[1] * (like.dim() - 1))


def write_reference(params, k, v, eta, theta, alpha, chunk_size):
    """Token-by-token loop with every gradient frozen at its chunk-start memory (autograd)."""
    params = list(params)
    U = [torch.zeros_like(p) for p in params]
    T = k.shape[1]
    for s in range(0, T, chunk_size):
        start_params = list(params)
        G_c = mlp_sensitivity(tuple(p.detach() for p in start_params), k[:, s:s + chunk_size].detach()).sum(-1)
        for i in range(s, min(s + chunk_size, T)):
            loss = 0.5 * ((mlp_forward(tuple(start_params), k[:, i:i + 1]) - v[:, i:i + 1]) ** 2).sum()
            grads = torch.autograd.grad(loss, start_params, create_graph=True)
            step = theta[:, i] / (G_c + 1)
            U = [per_sequence(eta[:, i], u) * u - per_sequence(step, g) * g for u, g in zip(U, grads)]
            params = [per_sequence(1 - alpha[:, i], p) * p + u for p, u in zip(params, U)]
    return tuple(params), tuple(U)


def random_params(B=3, d_k=6, H=10, seed=0, requires_grad=False):
    g = torch.Generator().manual_seed(seed)
    W1 = torch.randn(B, H, d_k, generator=g, dtype=DT) / math.sqrt(d_k)
    b1 = 0.1 * torch.randn(B, H, generator=g, dtype=DT)
    W2 = 0.3 * torch.randn(B, d_k, H, generator=g, dtype=DT)
    return tuple(p.requires_grad_(requires_grad) for p in (W1, b1, W2))


def random_inputs(B=3, T=37, d_k=6, seed=1):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(B, T, d_k, generator=g, dtype=DT)
    v = torch.randn(B, T, d_k, generator=g, dtype=DT)
    eta = 0.5 * torch.rand(B, T, generator=g, dtype=DT)
    theta = torch.rand(B, T, generator=g, dtype=DT)
    alpha = 0.01 * torch.rand(B, T, generator=g, dtype=DT)
    return k, v, eta, theta, alpha


def state_of(params):
    return MemoryState(params, tuple(torch.zeros_like(p) for p in params))


# --- MLP maths -------------------------------------------------------------------------

def test_closed_form_gradients():
    W1, b1, W2 = (p[0].clone().requires_grad_(True) for p in random_params())
    g = torch.Generator().manual_seed(3)
    k, v = torch.randn(6, generator=g, dtype=DT), torch.randn(6, generator=g, dtype=DT)
    u = W1 @ k + b1
    h = F.silu(u)
    err = W2 @ h - v
    gW1, gb1, gW2 = torch.autograd.grad(0.5 * (err ** 2).sum(), (W1, b1, W2))
    with torch.no_grad():
        s = torch.sigmoid(u)
        delta = (W2.T @ err) * s * (1 + u * (1 - s))
        torch.testing.assert_close(gW2, torch.outer(err, h))
        torch.testing.assert_close(gb1, delta)
        torch.testing.assert_close(gW1, torch.outer(delta, k))


@pytest.mark.parametrize("seed", range(5))
def test_sensitivity_bounds_first_order_step(seed):
    # G_i bounds how far one weight step moves M(k): lambda_max(J J^T) <= G_i.
    params = tuple(p[0] for p in random_params(B=1, seed=seed))
    key = torch.randn(6, generator=torch.Generator().manual_seed(100 + seed), dtype=DT)

    def memory_output(W1, b1, W2):
        return W2 @ F.silu(W1 @ key + b1)

    J = torch.autograd.functional.jacobian(memory_output, params)
    J = torch.cat([j.reshape(6, -1) for j in J], dim=1)
    largest = torch.linalg.eigvalsh(J @ J.T).max()
    G = mlp_sensitivity(tuple(p[None] for p in params), key[None, None])[0, 0]
    assert largest <= G + 1e-12


def test_sensitivity_with_empty_memory_is_hidden_norm():
    params = MLPMemory(6, 10).double().init_state(2).M_params
    k = torch.randn(2, 4, 6, dtype=DT)
    h = F.silu(k @ params[0].transpose(-1, -2) + params[1][:, None, :])
    torch.testing.assert_close(mlp_sensitivity(params, k), (h ** 2).sum(-1))


# --- Write --------------------------------------------------------------------------------

@pytest.mark.parametrize("chunk_size", [1, 2, 4, 16, 37, 64])
def test_parallel_matches_reference(chunk_size):
    params = random_params(requires_grad=True)  # the reference loop takes autograd gradients
    k, v, eta, theta, alpha = random_inputs()
    out = write(state_of(params), k, v, eta, theta, alpha, chunk_size)
    ref_params, ref_U = write_reference(params, k, v, eta, theta, alpha, chunk_size)
    for a, b in zip(out.M_params + out.U, ref_params + ref_U):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("chunk_size", [1, 4, 16, 64])
def test_outer_gradients_match_reference(chunk_size):
    # The closed-form write must pass the same gradient to the memory and the write inputs
    # as differentiating the autograd reference loop (second order in training).
    def grads_of(fn):
        params = random_params(requires_grad=True)
        inputs = tuple(t.requires_grad_(True) for t in random_inputs())
        out_params, out_U = fn(params, *inputs)
        loss = sum((p ** 2).sum() for p in out_params) + sum((u ** 3).sum() for u in out_U)
        return torch.autograd.grad(loss, params + inputs)

    def closed(params, k, v, eta, theta, alpha):
        out = write(state_of(params), k, v, eta, theta, alpha, chunk_size)
        return out.M_params, out.U

    def reference(params, k, v, eta, theta, alpha):
        return write_reference(params, k, v, eta, theta, alpha, chunk_size)

    for a, b in zip(grads_of(closed), grads_of(reference)):
        torch.testing.assert_close(a, b)


def test_batch_rows_are_independent():
    params = random_params(B=3)
    k, v, eta, theta, alpha = random_inputs(B=3)
    full = write(state_of(params), k, v, eta, theta, alpha, 4)
    for b in range(3):
        row = slice(b, b + 1)
        alone = write(state_of(tuple(p[row] for p in params)), k[row], v[row], eta[row], theta[row], alpha[row], 4)
        for a, c in zip(full.M_params, alone.M_params):
            torch.testing.assert_close(a[row], c)


def test_momentum_resets_and_state_untouched():
    params = random_params(B=2)
    k, v, eta, theta, alpha = random_inputs(B=2)
    before = tuple(p.clone() for p in params)
    dirty = MemoryState(params, tuple(torch.randn_like(p) for p in params))
    a = write(state_of(params), k, v, eta, theta, alpha, 4)
    b = write(dirty, k, v, eta, theta, alpha, 4)
    for x, y in zip(a.M_params, b.M_params):
        torch.testing.assert_close(x, y)  # incoming U is ignored: U resets each segment
    for x, y in zip(params, before):
        torch.testing.assert_close(x, y)  # no in-place change


def test_first_write_with_empty_memory_changes_only_W2():
    memory = MLPMemory(6, 10).double()
    state = memory.init_state(2)
    k, v, eta, theta, _ = random_inputs(B=2, T=8)
    out = write(state, k, v, eta, theta, torch.zeros_like(theta), chunk_size=8)  # one chunk, no forgetting
    W1, b1, W2 = out.M_params
    torch.testing.assert_close(W1, state.M_params[0])
    torch.testing.assert_close(b1, state.M_params[1])
    assert W2.abs().sum() > 0


@pytest.mark.parametrize("repeats", [1, 4, 16])
def test_no_overshoot_within_a_chunk(repeats):
    # With W2 = 0 the first chunk only moves W2, and M(k) is linear in W2, so the
    # bound is exact: a key repeated in one chunk at full theta shrinks its error
    # without passing the target.
    memory = MLPMemory(6, 10).double()
    state = memory.init_state(1)
    g = torch.Generator().manual_seed(4)
    key = 3.0 * torch.randn(6, generator=g, dtype=DT)
    target = torch.randn(6, generator=g, dtype=DT)
    k, v = key.expand(1, repeats, 6), target.expand(1, repeats, 6)
    zero, one = torch.zeros(1, repeats, dtype=DT), torch.ones(1, repeats, dtype=DT)
    out = write(state, k, v, zero, one, zero, repeats)
    before = mlp_forward(state.M_params, key[None, None])[0, 0] - target
    after = mlp_forward(out.M_params, key[None, None])[0, 0] - target
    assert after.norm() < before.norm()
    assert after @ before > 0  # same direction: the step did not pass the target


def test_gradients_reach_everything():
    memory = MLPMemory(6, 10).double()
    with torch.no_grad():
        memory.W2.normal_(std=0.3)  # nonzero so W1 and b1 also get inner gradients
    k, v, eta, theta, alpha = (t.requires_grad_(True) for t in random_inputs(B=2, T=20))
    out = write(memory.init_state(2), k, v, eta, theta, alpha, 4)
    loss = sum(p.square().sum() for p in out.M_params)
    loss.backward()
    named = [("W1", memory.W1), ("b1", memory.b1), ("W2", memory.W2), ("k", k), ("v", v),
             ("eta", eta), ("theta", theta), ("alpha", alpha)]
    for name, t in named:
        assert t.grad is not None and t.grad.abs().sum() > 0, name


# --- Module, state and read ----------------------------------------------------------------

def test_initial_memory():
    memory = build_memory(load("qwen3_4b").memory)
    assert isinstance(memory, MLPMemory)
    assert memory.W1.shape == (512, 256) and memory.b1.shape == (512,) and memory.W2.shape == (256, 512)
    assert memory.W1.dtype == torch.float32
    assert abs(memory.W1.std().item() - 1 / math.sqrt(256)) < 0.005
    assert memory.b1.abs().sum() == 0 and memory.W2.abs().sum() == 0
    state = memory.init_state(3)
    for p, u, ref in zip(state.M_params, state.U, memory.initial()):
        assert p.shape == (3, *ref.shape) and u.shape == p.shape
        assert u.abs().sum() == 0
    assert memory.query(state, torch.randn(3, 4, 256)).abs().max() == 0  # empty memory reads zero


@pytest.mark.parametrize("override", ["memory.d_k=null", "memory.hidden=null"])
def test_build_memory_needs_sizes(override):
    with pytest.raises(ValueError):
        build_memory(load("qwen3_4b", overrides=[override]).memory)


def test_query_matches_per_row_forward():
    params = random_params(B=2)
    memory = MLPMemory(6, 10).double()
    q = torch.randn(2, 3, 6, dtype=DT)
    out = memory.query(state_of(params), q)
    W1, b1, W2 = params
    torch.testing.assert_close(out[1, 2], W2[1] @ F.silu(W1[1] @ q[1, 2] + b1[1]))


# --- Gates ----------------------------------------------------------------------------------

def test_gates_start_values_and_bounds():
    cfg = load("qwen3_4b").memory.gates
    gates = WriteGates(8, cfg)
    eta, theta, alpha = gates(torch.zeros(2, 5, 8))
    assert eta.shape == theta.shape == alpha.shape == (2, 5)
    for value, cap, bias in [(eta, cfg.eta_max, cfg.eta_bias), (theta, cfg.theta_max, cfg.theta_bias),
                             (alpha, cfg.alpha_max, cfg.alpha_bias)]:
        expected = cap * torch.sigmoid(torch.tensor(bias)).item()
        torch.testing.assert_close(value, torch.full_like(value, expected))

    with torch.no_grad():
        gates.proj.weight.normal_(std=10.0)
    eta, theta, alpha = gates(torch.randn(4, 50, 8))
    for value, cap in [(eta, cfg.eta_max), (theta, cfg.theta_max), (alpha, cfg.alpha_max)]:
        # >= 0, not > 0: a very negative logit underflows to exactly 0 in float32.
        assert (value >= 0).all() and (value <= cap).all()


def test_gates_and_write_backprop_together():
    cfg = load("qwen3_4b").memory.gates
    gates = WriteGates(8, cfg)
    memory = MLPMemory(4, 6)
    a = torch.randn(2, 12, 8)
    k, v = torch.randn(2, 12, 4), torch.randn(2, 12, 4)
    eta, theta, alpha = gates(a)
    out = write(memory.init_state(2), k, v, eta, theta, alpha, 4)
    sum(p.square().sum() for p in out.M_params).backward()
    assert gates.proj.weight.grad.abs().sum() > 0
