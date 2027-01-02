"""Memory query: split a segment into windows, pool each window into a memory query,
and build the mask saying which tokens may see each window's memory row.

    s_i    = w_s · x_i                       one score per token (no bias: it would cancel)
    alpha  = softmax of s over the tokens of window W_j
    xbar_j = sum_{i in W_j} alpha_i x_i
    q_j    = xbar_j Wq                       (B, n_kept, d_k)
    visible[i, j] = i >= end(W_j)            (T, n_kept)

N_h = max(1, ceil(rho * C)) is the window count of a full segment (the spec's symbol);
n_kept is the count actually used in this segment: N_h, or fewer for a short last segment.

x is the layer's input RMSNorm output (memory_query.pool_input = normed).
"""

import functools
import math
from fractions import Fraction
import torch
from torch import Tensor, nn

from . import config


def n_windows(C: int, rho: float) -> int:
    """N_h = max(1, ceil(rho * C)) windows per full segment."""
    return max(1, math.ceil(Fraction(str(rho)) * C))


@functools.lru_cache(maxsize=64)
def window_ends(C: int, rho: float, T: int, device=None) -> Tensor:
    """Last token index of each window kept in a segment of T <= C tokens, shape (n_kept,), int64.

    Ends come from the full segment, end_j = ceil((j + 1) * C / N_h) - 1. Windows that
    start at or after T are dropped, and the last kept end is clipped to T - 1, so
    n_kept = N_h for a full segment and n_kept <= N_h for a short last one.
    Cached per (C, rho, T, device), so a segment does not copy the ends to the GPU again;
    callers must not modify the returned tensor.
    """
    N_h = n_windows(C, rho)
    ends = [((j + 1) * C + N_h - 1) // N_h - 1 for j in range(N_h)] # ceil((j + 1) * C / N_h) - 1
    
    # Drop windows that start at or after T
    starts = [0] + [e + 1 for e in ends[:-1]]   # start of each window
    ends = [e for s, e in zip(starts, ends) if s < T]   # keep windows that start before T
    ends[-1] = min(ends[-1], T - 1)   # clip the last end to T - 1
    
    return torch.tensor(ends, device=device, dtype=torch.int64)


def visibility_mask(ends: Tensor, T: int) -> Tensor:
    """visible[i, j] = (i >= ends[j]), shape (T, n_kept), bool. True = token i may attend to h_j."""
    return torch.arange(T, device=ends.device)[:, None] >= ends[None, :]


def pool_windows(x: Tensor, scores: Tensor, ends: Tensor) -> Tensor:
    """Softmax-weighted sum of each window's tokens, for all windows at once.

    x: (B, T, d). scores: (B, T). ends: (n_kept,) from window_ends.
    Returns xbar: (B, n_kept, d), where xbar_j = sum_{i in W_j} softmax_{W_j}(scores)_i x_i.
    The window softmax is a softmax over all T tokens with the scores outside W_j set to
    -inf, so every window is pooled by one masked softmax and one batched matmul.
    """
    starts = torch.cat([ends.new_zeros(1), ends[:-1] + 1])
    position = torch.arange(x.shape[1], device=x.device)
    inside = (position[None, :] >= starts[:, None]) & (position[None, :] <= ends[:, None])   # (n_kept, T)
    weights = scores[:, None, :].masked_fill(~inside, float("-inf")).softmax(dim=-1)        # (B, n_kept, T)
    return weights @ x                                              # (B, n_kept, d)


class MemoryQuery(nn.Module):
    """Outer parameters of the read: the pooling scores w_s and the query projection Wq."""

    def __init__(self, d: int, d_k: int, segment: config.Segment, cfg: config.MemQuery):
        super().__init__()
        if segment.rho is None:
            raise ValueError("segment.rho must be set")
        (self.C, self.rho, self.pool) = (segment.C, segment.rho, cfg.pool)
        
        # w_s = 0: pooling starts as the window mean. Unused when pool = mean.
        self.w_s = nn.Parameter(torch.zeros(d, dtype=torch.float32))
        self.Wq = nn.Parameter(torch.randn(d_k, d, dtype=torch.float32) / math.sqrt(d))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """x: (B, T, d) with T <= C -> queries q: (B, n_kept, d_k) and visible: (T, n_kept)."""
        x = x.float()
        T = x.shape[1]
        if T > self.C:
            raise ValueError(f"segment has {T} tokens, more than C = {self.C}")
        
        # Pool each window
        ends = window_ends(self.C, self.rho, T, device=x.device)    # set window ends
        scores = x @ self.w_s if self.pool == "weighted" else x.new_zeros(x.shape[:2])    # set scores
        xbar = pool_windows(x, scores, ends)    # pool each window
        return (xbar @ self.Wq.T, visibility_mask(ends, T))    # (projected queries, visibility mask)
