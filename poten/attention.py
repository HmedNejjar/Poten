"""Attention over [sink ; h ; x], reusing a frozen Qwen3 attention layer.

    Q   = RoPE(q_norm(x W_Q))                     (B, H_q, T, hd)        frozen
    K_x = RoPE(k_norm(x W_K)),  V_x = x W_V       (B, H_kv, T, hd)       frozen
    K_h = softnorm(h @ Wk_h),  V_h = h @ Wv_h         (B, H_kv, n_kept, hd)  no RoPE
          softnorm(x) = s * gamma * x / sqrt(mean_c(x_c^2) + eps)   per KV head, over hd
    K_s, V_s                                      (H_kv, N_sink, hd)     learned, shared by the batch
    S   = Q K^T / sqrt(hd) + b_sink on sink columns + b on h columns, masked
    out = o_proj(softmax(S) V)

Columns are ordered [sink ; h ; x]. Sinks are always visible, h columns follow the
`visible` mask from mem_query, and x columns are causal. Q K^T and softmax(S) V run in the
base dtype (bf16); the scores are upcast to float32 before the biases, the mask and the
softmax, as Qwen3's own attention does. Added parameters are stored in float32.

h keys: gamma is the frozen k_norm weight, s (h_key_gain) a learned scalar starting at 0,
eps = memory_query.h_key_eps. Large keys are normalised, so ||K_h|| <= s sqrt(hd) max|gamma|
however large h grows; small keys pass roughly unchanged, so the gradient near h = 0 is at
most s max|gamma| / sqrt(eps).
"""

from typing import cast

import torch
from torch import Tensor, nn

from . import config


def rotate_half(x: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """x: (B, H, T, hd); cos, sin: (B, T, hd), as Qwen3's rotary embedding returns them."""
    return x * cos[:, None] + rotate_half(x) * sin[:, None]


def repeat_kv(x: Tensor, n_rep: int) -> Tensor:
    """(B, H_kv, L, hd) -> (B, H_kv * n_rep, L, hd): each KV head serves n_rep query heads."""
    return x.repeat_interleave(n_rep, dim=1) if n_rep > 1 else x


def attention_weights(Q: Tensor, K: Tensor, bias: Tensor, scaling: float) -> Tensor:
    """Softmax attention weights, float32.

    Q: (B, H_q, T, hd); K: (B, H_q, L, hd), already repeated for GQA; both in the base dtype.
    bias: (T, L) float32, holding b_sink, b, 0 and -inf (masked) per column.
    Returns (B, H_q, T, L) float32: softmax over L of (Q K^T * scaling, upcast to float32) + bias.
    """
    scores = (Q @ K.transpose(-1, -2)) * scaling   # base dtype, (B, H_q, T, L)
    return (scores.float() + bias).softmax(dim=-1)  # bias broadcasts over B and H_q


@torch.no_grad()
def masked_column_std(scores: Tensor, visible: Tensor) -> Tensor:
    """scores (..., T, n), visible (T, n) -> mean over columns (and leading dims) of the std
    over the visible rows of each column; columns with fewer than 2 visible rows are skipped
    (0 if none is left)."""
    v = visible.to(scores.dtype)
    count = v.sum(0)                                                       # (n,)
    mean = (scores * v).sum(-2) / count.clamp(min=1)
    var = ((scores - mean[..., None, :]).pow(2) * v).sum(-2) / (count - 1).clamp(min=1)
    keep = count >= 2
    return var.sqrt()[..., keep].mean() if keep.any() else scores.new_zeros(())


class PotenAttention(nn.Module):
    """A frozen Qwen3 attention layer plus sink rows and, in memory layers, memory rows.

    `base` is the model's own Qwen3Attention (q/k/v/o projections, q_norm, k_norm); it is
    reused, not copied. Pass d_k for a memory layer and None for a layer without memory.
    """

    def __init__(self, base: nn.Module, d_k: int | None, cfg: config.MemQuery):
        super().__init__()
        if getattr(base, "sliding_window", None):
            raise ValueError("sliding-window attention is not supported")
        
        self.base = base
        self.head_dim = cast(int, base.head_dim)
        k_proj, q_proj = cast(nn.Linear, base.k_proj), cast(nn.Linear, base.q_proj)
        self.n_kv = k_proj.out_features // self.head_dim
        self.n_rep = q_proj.out_features // k_proj.out_features
        self.scaling = base.scaling
        self.n_sink = cfg.n_sink
        self.h_key_eps = cfg.h_key_eps

        # Sinks: keys and values start at zero, so every sink score starts at exactly b_sink.
        self.K_sink = nn.Parameter(torch.zeros(self.n_kv, cfg.n_sink, self.head_dim, dtype=torch.float32))
        self.V_sink = nn.Parameter(torch.zeros(self.n_kv, cfg.n_sink, self.head_dim, dtype=torch.float32))
        self.b_sink = nn.Parameter(torch.tensor(cfg.b_sink_init, dtype=torch.float32))

        self.has_memory = d_k is not None
        if self.has_memory:
            # h_key_gain = 0 and Wv_h = 0: every h score starts at exactly b, every h value at zero.
            # Wk_h ~ N(0, 1/d_k): the soft norm needs a direction.
            self.Wk_h = nn.Parameter(torch.randn(self.n_kv * self.head_dim, d_k, dtype=torch.float32) / d_k ** 0.5)
            self.Wv_h = nn.Parameter(torch.zeros(self.n_kv * self.head_dim, d_k, dtype=torch.float32))
            self.h_key_gain = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
            self.b = nn.Parameter(torch.tensor(cfg.b_init, dtype=torch.float32))

    def score_bias(self, T: int, n_kept: int, visible: Tensor | None, device) -> Tensor:
        """(T, N_sink + n_kept + T) float32 bias added to the scores before the softmax.

        Sink columns: b_sink. h columns: b where visible[i, j], -inf elsewhere.
        x columns: 0 on and below the diagonal (j <= i), -inf above it.
        """
        
        f32 = dict(dtype=torch.float32, device=device)
        blocked = torch.tensor(float("-inf"), **f32)
        sink = self.b_sink.to(device).expand(T, self.n_sink)
        if n_kept:
            h = torch.where(visible.to(device), self.b.to(device), blocked)          # (T, n_kept)
        else:
            h = torch.zeros(T, 0, **f32)
        future = torch.ones(T, T, dtype=torch.bool, device=device).triu(1)  # j > i
        x = torch.zeros(T, T, **f32).masked_fill(future, float("-inf"))
        return torch.cat([sink, h, x], dim=1)

    def base_qkv(self, x: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """The frozen base projections: Q (B, H_q, T, hd), K_x and V_x (B, H_kv, T, hd)."""
        base = self.base
        B, T, _ = x.shape
        shape = (B, T, -1, self.head_dim)
        
        q_proj, k_proj = cast(nn.Module, base.q_proj), cast(nn.Module, base.k_proj)
        q_norm, k_norm = cast(nn.Module, base.q_norm), cast(nn.Module, base.k_norm)
        v_proj = cast(nn.Module, base.v_proj)
        Q = q_norm(q_proj(x).view(shape)).transpose(1, 2)
        K = k_norm(k_proj(x).view(shape)).transpose(1, 2)
        V = v_proj(x).view(shape).transpose(1, 2)

        return (apply_rope(Q, cos, sin), apply_rope(K, cos, sin), V)

    def h_keys(self, h: Tensor) -> Tensor:
        """h (B, n_kept, d_k) -> K_h (B, n_kept, H_kv, hd), float32: the soft norm of h Wk_h."""
        x = (h.float() @ self.Wk_h.T).view(*h.shape[:2], self.n_kv, self.head_dim)
        gamma = cast(nn.Module, self.base.k_norm).weight.float()
        return self.h_key_gain * gamma * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.h_key_eps)

    def sink_h_rows(self, h: Tensor | None, batch: int, dtype) -> tuple[Tensor, Tensor]:
        """Keys and values of [sink ; h], (B, H_kv, N_sink + n_kept, hd), cast to `dtype`."""
        K = self.K_sink.expand(batch, -1, -1, -1)
        V = self.V_sink.expand(batch, -1, -1, -1)
        if h is not None:
            shape = (batch, h.shape[1], self.n_kv, self.head_dim)
            K_h = self.h_keys(h)
            V_h = (h.float() @ self.Wv_h.T).view(shape)
            K = torch.cat([K, K_h.transpose(1, 2)], dim=2)
            V = torch.cat([V, V_h.transpose(1, 2)], dim=2)
        return (K.to(dtype), V.to(dtype))

    @torch.no_grad()
    def h_score_std(self, Q: Tensor, K_h: Tensor, visible: Tensor) -> Tensor:
        """Spread of the h scores q_i . k_h,j * scaling (before b) across the queries that see
        row j: the std over visible i, averaged over rows, heads and the batch. Near 0, the
        read does not depend on the query and every h score is about b."""
        scores = Q.float() @ repeat_kv(K_h.float(), self.n_rep).transpose(-1, -2) * self.scaling
        return masked_column_std(scores, visible.to(scores.device))

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, h: Tensor | None = None, visible: Tensor | None = None,
                stats: bool = True) -> tuple[Tensor, dict]:
        """x: input-normed segment (B, T, d). h: memory read (B, n_kept, d_k) or None.

        Returns the attention output (B, T, d), before the residual, and stats (float32
        scalars, detached): the mean softmax mass on sink rows and on h rows; in memory layers
        also "h_key_gain" and "h_score_std" (see h_score_std). stats=False skips them and
        returns an empty dict (training steps, where nothing is logged).
        """
        if self.has_memory != (h is not None):
            raise ValueError("pass h (and visible) exactly in memory layers")
        B, T, _ = x.shape
        n_kept = 0 if h is None else h.shape[1]
        Q, K_x, V_x = self.base_qkv(x, cos, sin)
        K_e, V_e = self.sink_h_rows(h, B, K_x.dtype)
        K = repeat_kv(torch.cat([K_e, K_x], dim=2), self.n_rep)
        V = repeat_kv(torch.cat([V_e, V_x], dim=2), self.n_rep)

        weights = attention_weights(Q, K, self.score_bias(T, n_kept, visible, x.device), cast(float, self.scaling))
        out = (weights.to(V.dtype) @ V).transpose(1, 2).reshape(B, T, -1)
        o_proj = cast(nn.Module, self.base.o_proj)
        if not stats:
            return (o_proj(out), {})
        mass = {
            "sink": weights[..., :self.n_sink].sum(-1).mean().detach(),
            "h": weights[..., self.n_sink:self.n_sink + n_kept].sum(-1).mean().detach(),
        }
        if self.has_memory:
            mass["h_key_gain"] = self.h_key_gain.detach()
            mass["h_score_std"] = self.h_score_std(Q, K_e[:, :, self.n_sink:], visible)
        return (o_proj(out), mass)
