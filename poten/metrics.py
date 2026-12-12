"""Losses and diagnostics: next-token loss, perplexity gap, boundary-token loss, row mass,
per-layer means and per-segment means of the layer stats."""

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


def segment_means(masses: list[list[dict]], key: str, n_segments: int
                  ) -> dict[int, list[float | list[float]]]:
    """One per-layer stat by segment index, averaged over sequences.

    masses holds n_segments consecutive entries per sequence (as validate collects them), so
    entry j is segment j % n_segments. Returns {layer: [mean for segment 0, 1, ...]}.
    """
    out = {}
    for l in range(len(masses[0])):
        if key not in masses[0][l]:
            continue
        per_segment = []
        for s in range(n_segments):
            mean = torch.stack([m[l][key] for m in masses[s::n_segments]]).float().mean(0)
            per_segment.append(mean.item() if mean.dim() == 0 else mean.tolist())
        out[l] = per_segment
    return out


def layer_means(masses: list[list[dict]], key: str) -> dict[int, float | list[float]]:
    """Average one per-layer stat over segments, for the layers that report it.

    masses[t][l][key] is a scalar tensor (one value per layer) or a (L,) tensor (one value
    per CMS level). Returns {layer: mean} with a float or a list of floats.
    """
    out = {}
    for l in range(len(masses[0])):
        values = [m[l][key] for m in masses if key in m[l]]
        if values:
            mean = torch.stack(values).float().mean(0)
            out[l] = mean.item() if mean.dim() == 0 else mean.tolist()
    return out
