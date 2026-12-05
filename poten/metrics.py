"""Losses and diagnostics: next-token loss, perplexity gap, boundary-token loss, row mass."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor


def token_nll(logits: Tensor, tokens: Tensor) -> Tensor:
    """Next-token loss per prediction: logits (B, L, V), tokens (B, L) -> (B, L - 1), float32."""
    return F.cross_entropy(logits[:, :-1].float().transpose(1, 2), tokens[:, 1:], reduction="none")


def perplexity(nll: Tensor) -> float:
    return math.exp(nll.mean().item())


def relative_gap(nll: Tensor, reference_nll: Tensor) -> float:
    """(ppl - ppl_ref) / ppl_ref, e.g. Poten at step 0 against the segmented base."""
    return perplexity(nll) / perplexity(reference_nll) - 1


def boundary_loss(nll: Tensor, C: int, width: int = 16) -> dict[str, float]:
    """Mean loss of predictions made from the first `width` tokens of each segment vs the rest.

    Prediction p is made from token p, whose position in its segment is p % C. Those early
    tokens have little local context, so this is where segmentation hurts most.
    """
    position = torch.arange(nll.shape[1], device=nll.device) % C
    early = position < width
    return {"boundary": nll[:, early].mean().item(), "rest": nll[:, ~early].mean().item()}


def mean_mass(masses: list[list[dict]], memory_layers: list[int]) -> dict[str, list[float]]:
    """Average the per-segment attention mass into one value per layer.

    masses[t][l] = {"sink": ..., "h": ...}. h mass is reported only for memory layers.
    """
    n_layers = len(masses[0])
    sink = [sum(m[l]["sink"].item() for m in masses) / len(masses) for l in range(n_layers)]
    h = [sum(m[l]["h"].item() for m in masses) / len(masses) for l in memory_layers]
    return {"sink": sink, "h": h}
