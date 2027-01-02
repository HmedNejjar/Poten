"""Discrepancy, injection gate, CMS levels and level gates, and the CMS inner step.

Memory layer, segment t, after attention (a = x + o):

    abar_i  = mean_{j<=i} a_j                      causal prefix mean, raw
    nbar_i  = mean_{j<=i} input_layernorm(a_j)
    d_i     = abar_i - Wo_cms M_{t-1}(nbar_i Wq)   pre-write memory, same Wq as the read
    a~_i    = post_attention_layernorm(a_i)
    d^_i    = d_i / sqrt(mean_c d_ic^2 + eps)      parameter-free RMS norm
    g_i     = sigmoid(U_a V_a a~_i + U_d V_d d^_i + b_g)
    z_i     = a_i + g_i * d_i                      non-memory layers: z = a

Every layer:

    n       = post_attention_layernorm(z)
    h_0     = base.mlp(n)                          frozen, computed by the caller
    h_l     = W_down,l (silu(W_gate,l n) * W_up,l n)        l = 1..L, per-sequence weights
    g_l     = sigmoid(U_l V [h_0; h_1; ...; h_L] + b_l)
    CMS(n)  = h_0 + sum_l g_l * h_l
    out     = a + CMS(n)

Inner step, after segment s (1-indexed) has run through all layers:

    S_l     = max(S_l, max_i ||phi_l(n_i)|| / ||x_i||)   in the forward; x = the layer input,
              phi_l(n) = silu(W_gate,l n) * W_up,l n     detached
    L_s     = mean_{i=0..T-2} CE(logits_i, token_{i+1}), summed over the batch
    G_l    += grad_{W_l} L_s                       every layer and level
    if s mod P_l == 0,  P_l = C_0 * 2^(l-1):
        g_l  = G_l / n_l                           mean over the segments since the last update
        W_l <- W_l - lr * g_l / (||g_l|| S_l + 1)  norm over the level's 3 matrices, per sequence
        G_l, S_l <- 0

Since ||Delta h_l,i|| <= ||Delta W_l|| ||phi_l(n_i)|| and ||Delta W_l|| <= lr / S_l, one update
moves the residual by at most lr * ||x_i|| at every token seen since the level's last update
(exact for W_down, first order for W_gate and W_up).

The L levels of a layer are stacked: W_gate, W_up (B, L, m, d) and W_down (B, L, d, m), so
the forward, the inner gradient and the update handle all levels in a few large operations.
Due levels are always a prefix (s mod P_l = 0 implies s mod P_(l-1) = 0), so an update
steps levels 1..k and keeps the rest.

Added parameters and per-sequence state are float32. State is passed in and returned,
never stored in the module.
"""

import math
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import config
from .memory import MemoryState, MLPMemory

Params = tuple[Tensor, ...]
RATIO_EPS = 1e-6        # floor on ||x_i|| in the activation ratio S_l


@dataclass
class CMSState:
    """One layer's CMS state.

    levels:   (W_gate (B, L, m, d), W_up (B, L, m, d), W_down (B, L, d, m)), all levels
              stacked; () when CMS has no levels
    grad_sum: the summed inner gradients G_l since each level's last update, same shapes
              as `levels`; None before the first accumulation
    segment:  segments seen so far in this sequence (s after segment s)
    ratio:    S_l, (B, L): running max over tokens of ||phi_l(n_i)|| / ||x_i|| since each
              level's last update, detached; None before the first forward
    """
    levels: Params
    grad_sum: Params | None = None
    segment: int = 0
    ratio: Tensor | None = None


# --- Plain functions ----------------------------------------------------------------

def causal_mean(x: Tensor) -> Tensor:
    """Prefix mean over tokens: out[:, i] = mean(x[:, :i+1]). x: (B, T, d) -> (B, T, d)."""
    count = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype)
    return x.cumsum(1) / count[None, :, None]


def rms_normalize(x: Tensor, eps: float = 1e-6) -> Tensor:
    """x / sqrt(mean over the last dim of x^2 + eps), with no learned scale."""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def level_hidden(params: Params, n: Tensor) -> Tensor:
    """phi_l(n) = silu(W_gate,l n) * (W_up,l n) for every level at once: n (B, T, d) -> (B, T, L, m).

    params: the stacked levels, W_gate and W_up (B, L, m, d); one matmul each for all levels.
    """
    W_gate, W_up, _ = params
    B, L, m, d = W_gate.shape
    gate = n @ W_gate.reshape(B, L * m, d).transpose(-1, -2)     # (B, T, L*m)
    up = n @ W_up.reshape(B, L * m, d).transpose(-1, -2)
    return (F.silu(gate) * up).view(*n.shape[:2], L, m)


def level_output(hidden: Tensor, W_down: Tensor) -> Tensor:
    """h_l = W_down,l phi_l for every level: hidden (B, T, L, m), W_down (B, L, d, m) -> (B, L, T, d)."""
    return hidden.transpose(1, 2) @ W_down.transpose(-1, -2)


def level_forward(params: Params, n: Tensor) -> Tensor:
    """The SwiGLU levels with per-sequence weights, stacked: n (B, T, d) -> h (B, L, T, d)."""
    return level_output(level_hidden(params, n), params[2])


def activation_ratio(hidden: Tensor, residual: Tensor) -> Tensor:
    """max_i ||phi_l(n_i)|| / ||x_i|| per sequence and level, detached:
    hidden (B, T, L, m), residual (B, T, d) -> (B, L)."""
    with torch.no_grad():
        x_norm = residual.float().norm(dim=-1).clamp_min(RATIO_EPS)    # (B, T)
        return (hidden.norm(dim=-1) / x_norm[..., None]).amax(dim=1)


# --- Inner step helpers (step 6b) ---------------------------------------------------

def inner_loss(logits: Tensor, tokens: Tensor) -> Tensor | None:
    """L_s = mean_{i=0..T-2} CE(logits_i, token_{i+1}), summed over the batch, in float32.

    logits: (B, T, vocab), tokens: (B, T). Returns a scalar, or None when T = 1.
    """
    B, T = tokens.shape
    if T < 2:
        return None
    # Position i predicts token i+1; the last position's target is in the next segment.
    pred = logits[:, :-1].float().reshape(B * (T - 1), -1)
    target = tokens[:, 1:].reshape(B * (T - 1))
    # Sum over the batch, mean over tokens: each sequence's gradient does not depend on B.
    return F.cross_entropy(pred, target, reduction="sum") / (T - 1)


def level_period(l: int, C_0: int) -> int:
    """P_l = C_0 * 2^(l-1) for level l = 1..L."""
    if l < 1:
        raise ValueError(f"levels are numbered from 1, got {l}")
    return C_0 * 2 ** (l - 1)


def normalized_step(params: Params, grad: Params, lr: float, ratio: Tensor) -> Params:
    """W_l - lr * g_l / (||g_l|| S_l + 1) for stacked levels, each tensor (B, L, ...).

    ||g_l|| is per sequence and level, over the level's three matrices; ratio = S, (B, L),
    detached.
    """
    B, L = grad[0].shape[:2]
    # 1. Per-sequence, per-level norm. vector_norm's backward is 0 at a zero gradient
    #    (sqrt of a sum of squares would give NaN in the second-order backward).
    norm = torch.linalg.vector_norm(torch.cat([g.reshape(B, L, -1) for g in grad], dim=2), dim=2)
    scale = lr / (norm * ratio.detach() + 1)            # (B, L)
    # 2. W <- W - scale * g, broadcast over each tensor's trailing dims.
    return tuple(W - scale.view(B, L, *(1,) * (g.dim() - 2)) * g for W, g in zip(params, grad))


# --- Discrepancy and injection gate (memory layers only) -----------------------------

class InjectionGate(nn.Module):
    """g_i = sigmoid(U_a V_a a~_i + U_d V_d d^_i + b_g). U = 0 at init, so g starts at sigmoid(b_g)."""

    def __init__(self, d: int, cfg: config.Discrepancy):
        super().__init__()
        r = cfg.gate_rank
        self.U_a = nn.Parameter(torch.zeros(d, r, dtype=torch.float32))
        self.V_a = nn.Parameter(torch.randn(r, d, dtype=torch.float32) / math.sqrt(d))
        self.U_d = nn.Parameter(torch.zeros(d, r, dtype=torch.float32))
        self.V_d = nn.Parameter(torch.randn(r, d, dtype=torch.float32) / math.sqrt(d))
        self.b_g = nn.Parameter(torch.full((d,), cfg.gate_bias_init, dtype=torch.float32))

    def forward(self, attn_norm: Tensor, d_hat: Tensor) -> Tensor:
        """attn_norm = a~, d_hat = d^: (B, T, d) float32 -> g: (B, T, d)."""

        from_a = (attn_norm @ self.V_a.T) @ self.U_a.T      # (B, T, r) -> (B, T, d)

        from_d = (d_hat @ self.V_d.T) @ self.U_d.T
        return torch.sigmoid(from_a + from_d + self.b_g)


class Discrepancy(nn.Module):
    """d_i = abar_i - Wo_cms M_{t-1}(nbar_i Wq). Wo_cms = 0 at init, so d starts as abar."""

    def __init__(self, d: int, d_k: int, cfg: config.Discrepancy):
        super().__init__()
        self.Wo_cms = nn.Parameter(torch.zeros(d, d_k, dtype=torch.float32))
        self.gate = InjectionGate(d, cfg)

    def forward(self, attn: Tensor, attn_in_norm: Tensor, Wq: Tensor,
                memory: MLPMemory, memory_state: MemoryState) -> Tensor:
        """The discrepancy d: (B, T, d) float32.

        attn:          a, (B, T, d) float32
        attn_in_norm:  input_layernorm(a), (B, T, d) float32
        Wq:            the read's query projection, (d_k, d), shared with MemoryQuery
        memory_state:  M_{t-1}, before this segment's write
        """
        # 1. Causal prefix means of the attention output and its input-norm.
        abar = causal_mean(attn)                            # (B, T, d)
        nbar = causal_mean(attn_in_norm)                    # (B, T, d)
        # 2. Query the pre-write memory M_{t-1} with the shared Wq.
        q = nbar @ Wq.T                                     # (B, T, d_k): one query per token
        predicted = memory.query(memory_state, q)           # M_{t-1}(q): (B, T, d_k)
        # 3. d = abar - predicted value back through Wo_cms.
        return abar - predicted @ self.Wo_cms.T


# --- CMS levels and level gates (every layer) ----------------------------------------

class LevelGates(nn.Module):
    """g_l = sigmoid(U_l V [h_0; ...; h_L] + b_l), l = 1..L. U = 0 at init, so g_l = sigmoid(b_l)."""

    def __init__(self, d: int, cfg: config.CMS):
        super().__init__()
        L, r = cfg.levels, cfg.gate_rank
        fan_in = (L + 1) * d
        self.V = nn.Parameter(torch.randn(r, fan_in, dtype=torch.float32) / math.sqrt(fan_in))
        self.U = nn.Parameter(torch.zeros(L, d, r, dtype=torch.float32))
        self.b = nn.Parameter(torch.full((L, d), cfg.gate_bias_init, dtype=torch.float32))

    def forward(self, h_0: Tensor, h: Tensor) -> Tensor:
        """h_0 (B, T, d) and the stacked levels h (B, L, T, d), float32 -> gates (L, B, T, d)."""
        # 1. Shared summary V [h_0; h_1; ...; h_L], with V split by the block it reads,
        #    then per-level logits via U.
        d, L = h_0.shape[-1], h.shape[1]
        V_levels = self.V[:, d:].view(-1, L, d)             # (r, L, d)
        summary = h_0 @ self.V[:, :d].T + torch.einsum("bltd,rld->btr", h, V_levels)   # (B, T, r)
        logits = torch.einsum("btr,ldr->lbtd", summary, self.U)
        # 2. Sigmoid with the per-level bias.
        return torch.sigmoid(logits + self.b[:, None, None, :])


class CMS(nn.Module):
    """Adaptive SwiGLU levels beside the frozen base MLP.

    Initial level weights are outer parameters, stacked over the L levels: W_gate, W_up
    (L, m, d) ~ N(0, 1/d), W_down (L, d, m) = 0, so every h_l starts at exactly 0. Each
    sequence starts from a copy (step 6b updates it).
    """

    def __init__(self, d: int, cfg: config.CMS):
        super().__init__()
        L, m = cfg.levels, cfg.hidden
        self.n_levels = L
        if L:
            self.W_gate = nn.Parameter(torch.randn(L, m, d, dtype=torch.float32) / math.sqrt(d))
            self.W_up = nn.Parameter(torch.randn(L, m, d, dtype=torch.float32) / math.sqrt(d))
            self.W_down = nn.Parameter(torch.zeros(L, d, m, dtype=torch.float32))
        else:                                               # no levels: no empty parameters
            for name in ("W_gate", "W_up", "W_down"):
                self.register_parameter(name, None)
        self.gates = LevelGates(d, cfg)
        self.inner_lr = cfg.inner_lr
        self.C_0 = cfg.C_0
        # P_l per level, on the module's device, so the update divides without a host copy.
        periods = [float(level_period(l, cfg.C_0)) for l in range(1, L + 1)]
        self.register_buffer("periods", torch.tensor(periods, dtype=torch.float32), persistent=False)

    def initial_levels(self) -> Params:
        """(W_gate, W_up, W_down), the initial weights of all levels; () without levels."""
        return (self.W_gate, self.W_up, self.W_down) if self.n_levels else ()

    def init_state(self, batch: int) -> CMSState:
        """The initial level weights, copied (as views) for each sequence."""
        return CMSState(tuple(p.expand(batch, *p.shape) for p in self.initial_levels()))

    def due_levels(self, segment: int) -> int:
        """k such that levels 1..k are due after segment s (1-indexed): s mod P_l = 0.
        Due levels are always a prefix, because P_l divides P_(l+1)."""
        due = [segment % level_period(l, self.C_0) == 0 for l in range(1, self.n_levels + 1)]
        k = sum(due)
        assert all(due[:k]) and not any(due[k:]), "due levels must be a prefix"
        return k

    def inner_update(self, state: CMSState, grads: Params) -> CMSState:
        """Add this segment's inner gradients to G_l, advance the counter, update due levels.

        grads: grad_{W} L_s with the shapes of state.levels (already second order or
        detached, as the caller chose). Due levels (1..k) take a normalized_step with the
        mean G_l / n_l and their ratio S_l, then reset G_l and S_l to zero; the others keep
        their weights. state.ratio must be set (by forward on this segment).
        """
        if state.ratio is None:
            raise ValueError("state.ratio is not set: run CMS.forward on the segment first")
        segment = state.segment + 1
        # 1. G_l += grad_{W_l} L_s, all levels at once.
        grad_sum = grads if state.grad_sum is None else tuple(G + g for G, g in zip(state.grad_sum, grads))
        k = self.due_levels(segment)
        if k == 0:
            return CMSState(state.levels, grad_sum, segment, state.ratio)

        # 2. Levels 1..k: step with the mean over their period's segments and S_l. The
        #    counter starts at each sequence's start, so n_l = P_l.
        def per_level(x: Tensor) -> Tensor:                 # (k,) -> broadcast over (B, k, ...)
            return x.view(1, k, *(1,) * (grad_sum[0].dim() - 2))
        mean = tuple(G[:, :k] / per_level(self.periods[:k]) for G in grad_sum)
        stepped = normalized_step(tuple(W[:, :k] for W in state.levels), mean, self.inner_lr, state.ratio[:, :k])

        # 3. Reset G_l and S_l of the due levels; levels k+1..L keep weights, G_l and S_l.
        if k == self.n_levels:
            return CMSState(stepped, tuple(torch.zeros_like(G) for G in grad_sum), segment,
                            torch.zeros_like(state.ratio))
        levels = tuple(torch.cat([new, W[:, k:]], dim=1) for new, W in zip(stepped, state.levels))
        sums = tuple(torch.cat([torch.zeros_like(G[:, :k]), G[:, k:]], dim=1) for G in grad_sum)
        ratio = torch.cat([torch.zeros_like(state.ratio[:, :k]), state.ratio[:, k:]], dim=1)
        return CMSState(levels, sums, segment, ratio)

    @torch.no_grad()
    def level_drift(self, state: CMSState) -> Tensor:
        """(L,): for each level, mean over the batch of ||W_l - W_l0|| over its three matrices,
        for the weights this segment uses (updated through the previous segment)."""
        drift_sq = sum((W - W0).pow(2).flatten(2).sum(2) for W, W0 in zip(state.levels, self.initial_levels()))
        return drift_sq.sqrt().mean(0)

    def forward(self, n: Tensor, h_0: Tensor, state: CMSState, residual: Tensor,
                stats: dict | None = None) -> tuple[Tensor, CMSState]:
        """CMS(n) = h_0 + sum_l g_l * h_l, as float32 (B, T, d), and the state with each
        level's ratio S_l updated to max(S_l, max_i ||phi_l(n_i)|| / ||x_i||).

        stats: if given, receives "level_gates", the mean of each g_l, "level_drift" (see
        level_drift) and "level_ratio", this segment's ratio (mean over the batch), all (L,)
        detached.

        n:        post_attention_layernorm(z), (B, T, d)
        h_0:      base.mlp(n), (B, T, d), computed by the caller in the base dtype
        residual: x, the layer's input, (B, T, d)
        """
        h_0 = h_0.float()
        if not state.levels:
            return h_0, state
        n32 = n.float()
        # 1. The adaptive levels h_l = W_down,l phi_l(n), all levels at once.
        hidden = level_hidden(state.levels, n32)            # (B, T, L, m)
        h = level_output(hidden, state.levels[2])           # (B, L, T, d)
        # 2. Running max of the activation ratio S_l since each level's last update.
        segment_ratio = activation_ratio(hidden, residual)  # (B, L)
        ratio = segment_ratio if state.ratio is None else torch.maximum(state.ratio, segment_ratio)
        # 3. Level gates from h_0 and the levels.
        gates = self.gates(h_0, h)                          # (L, B, T, d)
        if stats is not None:
            stats["level_gates"] = gates.mean(dim=(1, 2, 3)).detach()
            stats["level_drift"] = self.level_drift(state)
            stats["level_ratio"] = segment_ratio.mean(0)
        # 4. CMS(n) = h_0 + sum_l g_l * h_l.
        return h_0 + (gates * h.transpose(0, 1)).sum(0), replace(state, ratio=ratio)