"""Parametric memory: per-sequence memory weights, the read, and the chunked write.

A memory type is a pair of plain functions on a tuple of batched weight tensors:
    forward(params, k)      M(k) for keys k: (B, n, d_k) -> (B, n, d_k)
    sensitivity(params, k)  G_i per token, (B, n); the write detaches it
The memory is an MLP, M(k) = W2 silu(W1 k + b1).
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import Memory

Params = tuple[Tensor, ...]


@dataclass
class MemoryState:
    """One memory's per-sequence state; every tensor has a leading batch dimension B."""
    M_params: Params  # memory weights: (W1, b1, W2)
    U: Params       # momentum, same shapes as params

# --- MLP memory: M(k) = W2 silu(W1 k + b1) ----------------------------------------

def mlp_forward(params: Params, k: Tensor) -> Tensor:
    W1, b1, W2 = params                             # (B, H, d_k), (B, H), (B, d_k, H)
    u = k @ W1.transpose(-1, -2) + b1[:, None, :]   # (B, n, H)
    return F.silu(u) @ W2.transpose(-1, -2)         # (B, n, d_k)


def _mlp_activations(params: Params, k: Tensor) -> tuple[Tensor, Tensor]:
    """h = silu(u) and silu'(u) for u = W1 k + b1: (B, n, d_k) -> two (B, n, H)."""
    W1, b1, _ = params
    pre_activation = k @ W1.transpose(-1, -2) + b1[:, None, :]  # u: (B, n, H)
    gate = torch.sigmoid(pre_activation)
    hidden = pre_activation * gate                              # h = silu(u)
    silu_slope = gate * (1 + pre_activation * (1 - gate))       # silu'(u)
    return hidden, silu_slope


def _sensitivity(hidden: Tensor, silu_slope: Tensor, key_term: Tensor, W2: Tensor) -> Tensor:
    """G_i from the activations: hidden, silu_slope (B, n, H), key_term = ‖k‖² + 1 (B, n)."""
    column_norms_sq = (W2 ** 2).sum(-2)                         # ‖W2[:, j]‖²: (B, H)
    omega = (silu_slope ** 2 * column_norms_sq[:, None, :]).sum(-1)    # (B, n)
    return (hidden ** 2).sum(-1) + key_term * omega


def mlp_sensitivity(params: Params, k: Tensor) -> Tensor:
    """Write sensitivity G_i = ‖h‖² + (‖k‖² + 1) · Σ_j silu'(u_j)² ‖W2[:, j]‖², shape (B, n).

    It bounds how far one weight step moves M(k_i) (to first order). The caller detaches it.
    """
    hidden, silu_slope = _mlp_activations(params, k)
    return _sensitivity(hidden, silu_slope, (k ** 2).sum(-1) + 1, params[2])


# --- Modules holding the initial memory M_0 (outer parameters) -----------------------

class MLPMemory(nn.Module):
    """MLP type memory: W1 ~ N(0, 1/d_k), b1 = 0, W2 = 0, so M_0(k) = 0 (empty memory)."""

    forward_fn = staticmethod(mlp_forward)
    sensitivity_fn = staticmethod(mlp_sensitivity)

    def __init__(self, d_k: int, hidden: int):
        nn.Module.__init__(self)
        self.W1 = nn.Parameter(torch.randn(hidden, d_k, dtype=torch.float32) / math.sqrt(d_k))
        self.b1 = nn.Parameter(torch.zeros(hidden, dtype=torch.float32))
        self.W2 = nn.Parameter(torch.zeros(d_k, hidden, dtype=torch.float32))

    def initial(self) -> Params:
        return (self.W1, self.b1, self.W2)

    def init_state(self, batch: int) -> MemoryState:
        """M_0 copied (as views) for each sequence; U starts at zero."""
        M_params = tuple(p.expand(batch, *p.shape) for p in self.initial())
        return MemoryState(M_params, tuple(torch.zeros_like(p) for p in M_params))

    def query(self, state: MemoryState, q: Tensor) -> Tensor:
        """q: (B, N, d_k) -> M(q): (B, N, d_k). A forward pass only."""
        return self.forward_fn(state.M_params, q)


def build_memory(cfg: Memory) -> MLPMemory:
    """The memory module named by memory.type."""
    if cfg.d_k is None:
        raise ValueError("memory.d_k must be set")
    if cfg.hidden is None:
        raise ValueError("memory.hidden must be set for an MLP memory")
    return MLPMemory(cfg.d_k, cfg.hidden)


# --- Write function --------------------------

_compiled_write = None


def compiled_write():
    """write under torch.compile, built once and shared by every memory layer. For eval
    only: compiled code cannot be differentiated twice, so training runs write eagerly."""
    global _compiled_write
    if _compiled_write is None:
        _compiled_write = torch.compile(write)
    return _compiled_write

def _per_sequence(x: Tensor, like: Tensor) -> Tensor:
    """Reshape a per-sequence scalar (B,) to broadcast against a (B, ...) tensor."""
    return x.view(-1, *[1] * (like.dim() - 1))


def chunk_weights(eta: Tensor, keep: Tensor) -> tuple[Tensor, ...]:
    """The gate-only weights of the chunked write, for many chunks at once.

    eta, keep = 1 - alpha: (B, c, n) for c chunks of n tokens. Returns
        keep_total          (B, c)     weight of the chunk-start M in M_n: prod_i keep_i
        momentum_total      (B, c)     weight of the carried-in U in U_n: prod_i eta_i
        momentum_in_memory  (B, c)     weight of the carried-in U in M_n
        token_weights       (B, c, 2, n)  token m's weight in M_n (row 0) and in U_n (row 1)
    """
    n = eta.shape[-1]
    position = torch.arange(n, device=eta.device)

    # momentum_carry[m, i] = prod_{m < j <= i} eta_j for i >= m, else 0:
    # how much of token m's step is still in U_i. Built with cumprod, no division.
    after_m = position[None, :] > position[:, None]                     # (m, i)
    factors = torch.where(after_m, eta[..., None, :], torch.ones_like(eta)[..., None, :])
    momentum_carry = torch.triu(torch.cumprod(factors, dim=-1))         # (B, c, m, i)

    # keep_after[i] = prod_{j > i} (1 - alpha_j): how much of U_i survives to the chunk end.
    keep_from = torch.cumprod(keep.flip(-1), dim=-1).flip(-1)           # prod_{j >= i}
    keep_after = torch.cat([keep_from[..., 1:], torch.ones_like(keep_from[..., :1])], -1)

    eta_running = torch.cumprod(eta, dim=-1)                            # prod_{j <= i} eta_j
    weight_in_memory = torch.einsum("bcmi,bci->bcm", momentum_carry, keep_after)
    weight_in_momentum = momentum_carry[..., -1]                        # (B, c, m)
    return (keep_from[..., 0], eta_running[..., -1], (keep_after * eta_running).sum(-1),
            torch.stack([weight_in_memory, weight_in_momentum], dim=-2))


def write(state: MemoryState, k: Tensor, v: Tensor, eta: Tensor, theta: Tensor,
          alpha: Tensor, chunk_size: int) -> MemoryState:
    """Write one segment into memory with the chunked parallel surprise-gradient rule.

    k, v: (B, T, d_k). eta, theta, alpha: (B, T), theta not yet divided by G_c + 1.
    Within a chunk every gradient is taken at the chunk-start memory, so U and M at the
    chunk end are weighted sums of those gradients; the loop runs over chunks only.
    U starts at zero (it resets each segment) and is carried across chunks.
    """
    M_params = state.M_params
    U = tuple(torch.zeros_like(p) for p in M_params)
    batch, length, _ = k.shape

    # 1. Gate-only weights for every chunk in one pass: the full chunks together, then a
    #    short last chunk on its own.
    n_full = length // chunk_size
    keep = 1 - alpha
    groups = []
    if n_full:
        cut = n_full * chunk_size
        groups.append(chunk_weights(eta[:, :cut].reshape(batch, n_full, chunk_size),
                                    keep[:, :cut].reshape(batch, n_full, chunk_size)))
    if length > n_full * chunk_size:
        cut = n_full * chunk_size
        groups.append(chunk_weights(eta[:, None, cut:], keep[:, None, cut:]))
    weights = [tuple(w[:, c] for w in group) for group in groups for c in range(group[0].shape[1])]
    key_term = (k.detach() ** 2).sum(-1) + 1                  # ‖k_i‖² + 1, for G_c: (B, T)

    for chunk, start in enumerate(range(0, length, chunk_size)):
        end = start + chunk_size
        keys, values = k[:, start:end], v[:, start:end]        # (B, n, d_k)
        keep_total, momentum_total, momentum_in_memory, token_weights = weights[chunk]
        W1, b1, W2 = M_params

        # 2. One forward at the chunk-start memory, shared by G_c and the gradient.
        hidden, silu_slope = _mlp_activations(M_params, keys)  # h, silu'(u): (B, n, H)

        # Step size: theta divided by the chunk's total sensitivity G_c + 1 (detached).
        chunk_sensitivity = _sensitivity(hidden.detach(), silu_slope.detach(), key_term[:, start:end],
                                         W2.detach()).sum(-1)   # (B,)
        step_size = theta[:, start:end] / (chunk_sensitivity[:, None] + 1)   # (B, n)

        # 3. Closed-form weighted gradients of sum_i w_i ½‖M(k_i) - v_i‖² at the chunk-start
        #    memory, for both weightings (into M_n and into U_n) at once: each w_i is a
        #    scalar per token, so both share the error e and the back-propagated delta.
        error = hidden @ W2.transpose(-1, -2) - values          # e: (B, n, d_k)
        delta = (error @ W2) * silu_slope                       # (B, n, H)
        w = (token_weights * step_size[:, None, :])[..., None]  # (B, 2, n, 1)
        weighted_error, weighted_delta = w * error[:, None], w * delta[:, None]
        grad_W2 = weighted_error.transpose(-1, -2) @ hidden[:, None]        # (B, 2, d_k, H)
        grad_W1 = weighted_delta.transpose(-1, -2) @ keys[:, None]          # (B, 2, H, d_k)
        grad_b1 = weighted_delta.sum(-2)                                    # (B, 2, H)
        steps = (grad_W1, grad_b1, grad_W2)

        M_params, U = (
            tuple(_per_sequence(keep_total, p) * p + _per_sequence(momentum_in_memory, p) * u - g[:, 0]
                  for p, u, g in zip(M_params, U, steps)),
            tuple(_per_sequence(momentum_total, u) * u - g[:, 1]
                  for u, g in zip(U, steps)),
        )

    return MemoryState(M_params, U)
