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

    levels:   per level (W_gate, W_up, W_down), each with a leading batch dim B
    grad_sum: per level, the summed inner gradients G_l since its last update, same shapes
              as `levels`; None before the first accumulation
    segment:  segments seen so far in this sequence (s after segment s)
    ratio:    per level, S_l: (B,) running max over tokens of ||phi_l(n_i)|| / ||x_i|| since
              its last update, detached; None before the first forward
    """
    levels: tuple[Params, ...]
    grad_sum: tuple[Params, ...] | None = None
    segment: int = 0
    ratio: tuple[Tensor, ...] | None = None


# --- Plain functions ----------------------------------------------------------------

def causal_mean(x: Tensor) -> Tensor:
    """Prefix mean over tokens: out[:, i] = mean(x[:, :i+1]). x: (B, T, d) -> (B, T, d)."""
    count = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype)
    return x.cumsum(1) / count[None, :, None]


def rms_normalize(x: Tensor, eps: float = 1e-6) -> Tensor:
    """x / sqrt(mean over the last dim of x^2 + eps), with no learned scale."""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def level_hidden(params: Params, n: Tensor) -> Tensor:
    """phi(n) = silu(W_gate n) * (W_up n), the level's hidden activation: (B, T, d) -> (B, T, m)."""
    W_gate, W_up, _ = params
    return F.silu(n @ W_gate.transpose(-1, -2)) * (n @ W_up.transpose(-1, -2))


def level_forward(params: Params, n: Tensor) -> Tensor:
    """One SwiGLU level with per-sequence weights.

    params: W_gate (B, m, d), W_up (B, m, d), W_down (B, d, m); n: (B, T, d) -> (B, T, d).
    """
    return level_hidden(params, n) @ params[2].transpose(-1, -2)


def activation_ratio(hidden: Tensor, residual: Tensor) -> Tensor:
    """max_i ||phi_i|| / ||x_i|| per sequence, detached: hidden (B, T, m), residual (B, T, d) -> (B,)."""
    with torch.no_grad():
        x_norm = residual.float().norm(dim=-1).clamp_min(RATIO_EPS)
        return (hidden.norm(dim=-1) / x_norm).amax(dim=-1)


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
    """W - lr * g / (||g|| S + 1) for one level, each tensor (B, ...).

    ||g|| is per sequence, over all three matrices of the level; ratio = S, (B,), detached.
    """
    B = grad[0].shape[0]
    # 1. Per-sequence norm over the whole level. vector_norm's backward is 0 at a zero
    #    gradient (sqrt of a sum of squares would give NaN in the second-order backward).
    norm = torch.linalg.vector_norm(torch.cat([g.reshape(B, -1) for g in grad], dim=1), dim=1)
    scale = lr / (norm * ratio.detach() + 1)            # (B,)
    # 2. W <- W - scale * g, broadcast over each tensor's trailing dims.
    return tuple(W - scale.view(B, *(1,) * (g.dim() - 1)) * g for W, g in zip(params, grad))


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

    def forward(self, h: list[Tensor]) -> Tensor:
        """h = [h_0, h_1, ..., h_L], each (B, T, d) float32 -> gates (L, B, T, d)."""
        # 1. Shared summary of all levels, then per-level logits via U.
        summary = torch.cat(h, dim=-1) @ self.V.T           # (B, T, r), shared by every level
        logits = torch.einsum("btr,ldr->lbtd", summary, self.U)
        # 2. Sigmoid with the per-level bias.
        return torch.sigmoid(logits + self.b[:, None, None, :])


class CMS(nn.Module):
    """Adaptive SwiGLU levels beside the frozen base MLP.

    Initial level weights are outer parameters: W_gate, W_up ~ N(0, 1/d), W_down = 0,
    so every h_l starts at exactly 0. Each sequence starts from a copy (step 6b updates it).
    """

    def __init__(self, d: int, cfg: config.CMS):
        super().__init__()
        m = cfg.hidden
        self.W_gate = nn.ParameterList(nn.Parameter(torch.randn(m, d, dtype=torch.float32) / math.sqrt(d)) for _ in range(cfg.levels))
        self.W_up = nn.ParameterList(nn.Parameter(torch.randn(m, d, dtype=torch.float32) / math.sqrt(d)) for _ in range(cfg.levels))
        self.W_down = nn.ParameterList(nn.Parameter(torch.zeros(d, m, dtype=torch.float32)) for _ in range(cfg.levels))
        self.gates = LevelGates(d, cfg)
        self.inner_lr = cfg.inner_lr
        self.C_0 = cfg.C_0

    def init_state(self, batch: int) -> CMSState:
        """The initial level weights, copied (as views) for each sequence."""
        return CMSState(tuple(tuple(p.expand(batch, *p.shape) for p in (g, u, w)) for g, u, w in zip(self.W_gate, self.W_up, self.W_down)))

    def inner_update(self, state: CMSState, grads: tuple[Params, ...]) -> CMSState:
        """Add this segment's inner gradients to G_l, advance the counter, update due levels.

        grads: per level, grad_{W_l} L_s with the shapes of state.levels (already second
        order or detached, as the caller chose). Due levels take a normalized_step with the
        mean G_l / n_l and their ratio S_l, then reset G_l and S_l to zero; the others keep
        their weights. state.ratio must be set (by forward on this segment).
        """
        if state.ratio is None:
            raise ValueError("state.ratio is not set: run CMS.forward on the segment first")
        segment = state.segment + 1
        # 1. G_l += grad_{W_l} L_s.
        if state.grad_sum is None:
            grad_sum = grads
        else:
            grad_sum = tuple(tuple(G + g for G, g in zip(G_l, g_l)) for G_l, g_l in zip(state.grad_sum, grads))

        levels, sums, ratios = [], [], []
        for l, (params, G_l, S_l) in enumerate(zip(state.levels, grad_sum, state.ratio), start=1):
            period = level_period(l, self.C_0)
            if segment % period == 0:
                # 2. Due: step with the mean over the period's segments and S_l, then reset
                #    G_l and S_l. The counter starts at each sequence's start, so n_l = period.
                mean = tuple(G / period for G in G_l)
                levels.append(normalized_step(params, mean, self.inner_lr, S_l))
                sums.append(tuple(torch.zeros_like(G) for G in G_l))
                ratios.append(torch.zeros_like(S_l))
            else:
                levels.append(params)
                sums.append(G_l)
                ratios.append(S_l)
        return CMSState(tuple(levels), tuple(sums), segment, tuple(ratios))

    @torch.no_grad()
    def level_drift(self, state: CMSState) -> Tensor:
        """(L,): for each level, mean over the batch of ||W_l - W_l0|| over its three matrices,
        for the weights this segment uses (updated through the previous segment)."""
        initial = zip(self.W_gate, self.W_up, self.W_down)
        return torch.stack([sum((W - W0).pow(2).flatten(1).sum(1) for W, W0 in zip(params, init)).sqrt().mean()
                            for params, init in zip(state.levels, initial)])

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
        # 1. h_0 plus the adaptive levels h_l = W_down,l phi_l(n).
        hidden = [level_hidden(params, n32) for params in state.levels]
        h = [h_0] + [phi @ params[2].transpose(-1, -2) for phi, params in zip(hidden, state.levels)]
        # 2. Running max of the activation ratio S_l since each level's last update.
        segment_ratio = [activation_ratio(phi, residual) for phi in hidden]     # each (B,)
        ratio = segment_ratio if state.ratio is None else [
            torch.maximum(old, new) for old, new in zip(state.ratio, segment_ratio)]
        # 3. Level gates from the concatenated outputs.
        gates = self.gates(h)                               # (L, B, T, d)
        if stats is not None:
            stats["level_gates"] = gates.mean(dim=(1, 2, 3)).detach()
            stats["level_drift"] = self.level_drift(state)
            stats["level_ratio"] = torch.stack([r.mean() for r in segment_ratio])
        # 4. CMS(n) = h_0 + sum_l g_l * h_l.
        out = h_0
        for l, h_l in enumerate(h[1:]):
            out = out + gates[l] * h_l
        return out, replace(state, ratio=tuple(ratio))