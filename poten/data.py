"""Token sources for outer training: equal-length sequences, no padding.

data.name = fineweb_arxiv   FineWeb-Edu (sample-10BT) and arXiv papers (common-pile/arxiv_papers),
                            50/50, read from the files scripts/prepare_data.py writes to data.dir
data.name = random          uniform random tokens: a runnable stand-in for the training loop
                            and the memory measurement, not training data
data.name = null            no source; building one fails

Prepared files (one folder per source under data.dir):

    {source}/train.bin   uint32 tokens; sequence i = tokens[i*seq_len : (i+1)*seq_len]
    {source}/val.bin     the same layout, held-out documents
    {source}/meta.json   seq_len, tokenizer, sequence counts, how they were selected

Sources: fineweb_edu, arxiv_papers. Each sequence is the first seq_len tokens of one document
(later non-overlapping chunks, up to 4 per document, only if too few documents are long
enough); documents are never joined; no special tokens are added.

Every source yields (batch_size, seq_len) int64 tensors and can save and restore its
position, so a resumed run sees the same sequences in the same order.
"""

import json
from pathlib import Path
from typing import Protocol

import numpy as np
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

    def validation_sources(self, n: int) -> list[str]:
        """The source name of each validation row, for the per-source loss."""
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

    def validation_sources(self, n: int) -> list[str]:
        return ["random"] * n

    def state_dict(self) -> dict:
        return {"position": self.position}

    def load_state_dict(self, state: dict) -> None:
        self.position = state["position"]


class PreparedTokens:
    """fineweb_arxiv: the prepared token files of two sources, alternated.

    Training sequence j (counted from the start of the run) comes from source j % 2, so each
    optimiser step of grad_accum = 8 sequences gets 4 from each. Source s's k-th sequence,
    k = j // 2, is row perm_e[k mod n_s] of its train.bin, where n_s is its sequence count and
    perm_e a permutation drawn from (seed, s, epoch e = k // n_s): a new order each pass.
    validation(n) alternates the sources the same way over the first rows of each val.bin, and
    validation_sources(n) names the source of each row. state_dict holds j.
    """

    SOURCES = ("fineweb_edu", "arxiv_papers")

    def __init__(self, root: str | Path, seq_len: int, seed: int):
        self.seq_len, self.seed = seq_len, seed
        self.position = 0                                   # sequences drawn so far
        self.train, self.val = [], []
        for source in self.SOURCES:
            folder = Path(root) / source
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            if meta["seq_len"] != seq_len:
                raise ValueError(f"{folder} holds sequences of {meta['seq_len']} tokens, "
                                 f"train.seq_len is {seq_len}")
            self.train.append(self._open(folder / "train.bin"))
            self.val.append(self._open(folder / "val.bin"))
            if len(self.train[-1]) == 0:
                raise ValueError(f"{folder / 'train.bin'} is empty")
        self._perms: dict[tuple[int, int], Tensor] = {}

    def _open(self, path: Path) -> np.ndarray:
        if path.stat().st_size == 0:
            return np.zeros((0, self.seq_len), dtype=np.uint32)
        return np.memmap(path, dtype=np.uint32, mode="r").reshape(-1, self.seq_len)

    def _row(self, source: int, k: int) -> np.ndarray:
        n = len(self.train[source])
        epoch, i = divmod(k, n)
        key = (source, epoch)
        if key not in self._perms:
            g = torch.Generator().manual_seed((self.seed * 1000 + epoch) * len(self.SOURCES) + source)
            self._perms = {key: torch.randperm(n, generator=g)}     # keep the current pass only
        return self.train[source][int(self._perms[key][i])]

    def next_batch(self, batch_size: int) -> Tensor:
        rows = []
        for j in range(self.position, self.position + batch_size):
            source, k = j % len(self.SOURCES), j // len(self.SOURCES)
            rows.append(self._row(source, k))
        self.position += batch_size
        return torch.from_numpy(np.stack(rows).astype(np.int64))

    def validation_sources(self, n: int) -> list[str]:
        return [self.SOURCES[r % len(self.SOURCES)] for r in range(n)]

    def validation(self, n: int) -> Tensor:
        rows = []
        for r in range(n):
            source, k = r % len(self.SOURCES), r // len(self.SOURCES)
            if k >= len(self.val[source]):
                raise ValueError(f"{self.SOURCES[source]} has {len(self.val[source])} validation "
                                 f"sequences; {n} validation sequences need {(n + 1) // 2}")
            rows.append(self.val[source][k])
        return torch.from_numpy(np.stack(rows).astype(np.int64))

    def state_dict(self) -> dict:
        return {"position": self.position}

    def load_state_dict(self, state: dict) -> None:
        self.position = state["position"]


def build_source(cfg: config.Config, vocab: int) -> TokenSource:
    """The token source named by data.name."""
    if cfg.data.name is None:
        raise ValueError("data.name is null; use data.name=random for a stand-in run")
    if cfg.data.name == "random":
        return RandomTokens(vocab, cfg.train.seq_len, cfg.train.seed)
    if cfg.data.name == "fineweb_arxiv":
        if cfg.data.dir is None:
            raise ValueError("data.dir must point to the files scripts/prepare_data.py writes")
        return PreparedTokens(cfg.data.dir, cfg.train.seq_len, cfg.train.seed)
    raise ValueError(f"unknown data.name {cfg.data.name!r}")
