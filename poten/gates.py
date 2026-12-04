"""Per-token write gates, each bounded by its own maximum."""

import torch
from torch import Tensor, nn

from .config import Gates


class WriteGates(nn.Module):
    """eta, theta, alpha = max * sigmoid(w @ a + b), one scalar of each per token.

    The returned theta is not yet normalised: the write divides it by G + 1,
    because G depends on the memory at that token.
    """

    def __init__(self, d: int, cfg: Gates):
        super().__init__()
        maxima = (cfg.eta_max, cfg.theta_max, cfg.alpha_max)
        if None in maxima:
            raise ValueError("memory.gates: eta_max, theta_max and alpha_max must be set")
        
        self.proj = nn.Linear(d, 3, dtype=torch.float32)
        
        # Zero weights: every gate starts at max * sigmoid(bias).
        nn.init.zeros_(self.proj.weight)
        with torch.no_grad():
            self.proj.bias.copy_(torch.tensor([cfg.eta_bias, cfg.theta_bias, cfg.alpha_bias]))
        self.register_buffer("maxima", torch.tensor(maxima, dtype=torch.float32), persistent=False)

    def forward(self, a: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """a: (B, T, d) -> eta, theta, alpha, each (B, T) in float32."""
        gates = self.get_buffer("maxima") * torch.sigmoid(self.proj(a.float()))
        eta, theta, alpha = gates.unbind(-1)
        return (eta, theta, alpha)
