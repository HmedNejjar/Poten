from dataclasses import dataclass
from torch import Tensor
import torch

@dataclass
class MemoryState:
    """Memory state for a token in a segment."""
    M: Tensor  # memory's weights (B, d_k, d_k)
    U: Tensor   # memory's momentum (B, d_k, d_k)
    
def init_state(M_0: Tensor, batch: int) -> MemoryState:
    """Initialize memory state for a batch of tokens."""
    M = M_0.expand(batch, -1, -1)
    U = torch.zeros_like(M)
    return MemoryState(M, U)

def read(state: MemoryState, q: Tensor) -> Tensor:
    """Read from memory."""
    return q @ state.M.transpose(-1, -2)

def write(state: MemoryState, k: Tensor, v: Tensor, eta: Tensor, theta: Tensor,
          alpha: Tensor, chunk_size: int) -> MemoryState:
    M, U = state.M, torch.zeros_like(state.M)
    B, T, _ = k.shape

    for s in range(0, T, chunk_size):
        kc, vc = k[:, s:s + chunk_size], v[:, s:s + chunk_size]   # (B, n, d), n = number of tokens in chunk <= chunk_size
        eta_c = eta[:, s:s + chunk_size]                          # (B, n)
        a_c = 1 - alpha[:, s:s + chunk_size]                      # (B, n)
        n = kc.shape[1]
        idx = torch.arange(n, device=k.device)

        # Gradients at chunk-start memory: g_m = err_m k_m^T
        err = kc @ M.transpose(-1, -2) - vc                       # (B, n, d)
        G_c = (kc.detach() ** 2).sum(dim=(-1, -2))                # (B,)
        th = theta[:, s:s + chunk_size] / (G_c[:, None] + 1)      # (B, n)

        # P[m, i] = prod_{m < j <= i} eta_j for i >= m, else 0
        above = idx[None, :] > idx[:, None]
        X = torch.where(above, eta_c[:, None, :], torch.ones_like(eta_c)[:, None, :])
        P = torch.triu(torch.cumprod(X, dim=-1))                  # (B, m, i)

        # R[i] = prod_{j > i} a_j,  A = prod_j a_j
        a_rev = torch.cumprod(a_c.flip(-1), dim=-1).flip(-1)      # prod_{j >= i} a_j
        R = torch.cat([a_rev[:, 1:], a_rev.new_ones(B, 1)], -1)
        A = a_rev[:, 0]

        eta_cum = torch.cumprod(eta_c, dim=-1)
        E = eta_cum[:, -1]
        P_end = P[:, :, -1]

        w = torch.einsum("bmi,bi->bm", P, R)                      # token m's weight in M_n
        c_U = (R * eta_cum).sum(-1)                               # carried-in U's weight in M_n

        def steps(c):                                             # sum_m c_m g_m
            return (err * c[..., None]).transpose(1, 2) @ kc       # (B, d, d)

        M, U = (A[:, None, None] * M + c_U[:, None, None] * U - steps(w * th),
                E[:, None, None] * U - steps(P_end * th))

    return MemoryState(M, U)
