"""Token sources for outer training: equal-length sequences, no padding.

data.name = random    uniform random tokens: a runnable stand-in for the training loop and
                      the memory measurement, not training data
data.name = null      open (the real dataset is not chosen yet); building a source fails

Every source yields (batch_size, seq_len) int64 tensors and can save and restore its
position, so a resumed run sees the same sequences in the same order.
"""

from typing import Protocol

import torch
from torch import Tensor

from . import config


class TokenSource(Protocol):
    def next_batch(self, batch_size: int) -> Tensor:
        """The next (batch_size, seq_len) training sequences."""
        ...

    def validation(self, n: int) -> Tensor:
        """n fixed validation sequences, (n, seq_len); the same on every call and every run."""
        ...

    def state_dict(self) -> dict:
        ...

    def load_state_dict(self, state: dict) -> None:
        ...


class RandomTokens:
    """Uniform random tokens in [0, vocab). Batch i depends only on (seed, i)."""

    def __init__(self, vocab: int, seq_len: int, seed: int):
        self.vocab, self.seq_len, self.seed = vocab, seq_len, seed
        self.position = 0                                   # batches drawn so far

    def _draw(self, rows: int, stream: int) -> Tensor:
        g = torch.Generator().manual_seed(stream)
        return torch.randint(0, self.vocab, (rows, self.seq_len), generator=g)

    def next_batch(self, batch_size: int) -> Tensor:
        # Training batches use even generator seeds, validation an odd one: they never overlap.
        batch = self._draw(batch_size, 2 * (self.seed * 10**9 + self.position))
        self.position += 1
        return batch

    def validation(self, n: int) -> Tensor:
        return self._draw(n, 2 * self.seed * 10**9 + 1)

    def state_dict(self) -> dict:
        return {"position": self.position}

    def load_state_dict(self, state: dict) -> None:
        self.position = state["position"]


def build_source(cfg: config.Config, vocab: int) -> TokenSource:
    """The token source named by data.name."""
    if cfg.data.name is None:
        raise ValueError("data.name is open; use data.name=random for a stand-in run")
    if cfg.data.name == "random":
        return RandomTokens(vocab, cfg.train.seq_len, cfg.train.seed)
    raise ValueError(f"unknown data.name {cfg.data.name!r}")
