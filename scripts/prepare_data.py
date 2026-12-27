"""Prepare the training data once, on the server: tokenise and write uint32 token files.

    python scripts/prepare_data.py --out DIR --inspect                 counts and dates only
    python scripts/prepare_data.py --out DIR --paper-cutoff YYYY-MM-DD write the files

Sources (files are read in name order and downloaded to the Hugging Face cache):
    fineweb_edu    HuggingFaceFW/fineweb-edu, sample/10BT/*.parquet (14 files, about 2.2 GB each)
    arxiv_papers   common-pile/arxiv_papers, *.jsonl.gz (22 files, about 0.3 GB each)

For each source, reading files until both splits are full:
    1. split: FineWeb-Edu documents whose id hashes (SHA-1) to 0 mod 1000, and papers whose
       `created` date is on or after --paper-cutoff, are validation; the rest are training.
       Papers (P5): the files are in arXiv-id order, so roughly by date, and the first long
       papers would all be old. A pre-cutoff paper is a training candidate only when its id
       hashes to less than PAPER_TRAIN_MOD mod 1000 (about 5%, spread over every file and
       year); every long candidate is kept, and --train-per-source of them are taken at the
       end by a shuffle seeded from --seed (default train.seed). Papers are read to the end;
    2. skip documents with fewer than --min-bytes-per-token * seq_len UTF-8 bytes. At 1 (the
       default) this drops only documents that cannot reach seq_len tokens, since a byte-level
       BPE token covers at least one byte (assumed for Qwen3's tokenizer, unverified); a larger
       value is faster but may also drop some long documents;
    3. tokenise with Qwen3's tokenizer, no special tokens added; keep documents with at least
       seq_len tokens. Each gives one sequence, its first seq_len tokens. Its later
       non-overlapping chunks (up to --max-chunks per document) are kept in reserve and used
       only if the split ends up with too few documents; documents are never joined;
    4. write {out}/{source}/train.bin, val.bin (uint32, sequence i = tokens[i*seq_len :
       (i+1)*seq_len]) and meta.json.

--inspect writes nothing. For each source it reads until it has found train + val long
documents (papers: it reads every file, for the dates), then prints the counts and, for the
papers, the `created` dates by year and by month for the last two years, to choose
data.paper_cutoff.
"""

import argparse
import collections
import datetime
import fnmatch
import gzip
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SOURCES = {
    "fineweb_edu": {"repo": "HuggingFaceFW/fineweb-edu", "pattern": "sample/10BT/*.parquet"},
    "arxiv_papers": {"repo": "common-pile/arxiv_papers", "pattern": "*_arxiv-papers.jsonl.gz"},
}
VAL_HASH_MOD = 1000
PAPER_TRAIN_MOD = 50        # a pre-cutoff paper is a training candidate when id_hash < this (P5)
TOKENIZE_BATCH = 256


# --- Reading documents --------------------------------------------------------------------------

def iter_documents(path: str | Path) -> Iterator[dict]:
    """Documents of one file as {"id", "text", "created"} ("created" is None for FineWeb-Edu)."""
    path = str(path)
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=["id", "text"]):
            for row in batch.to_pylist():
                yield {"id": row["id"], "text": row["text"], "created": None}
    elif path.endswith(".jsonl.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                yield {"id": row["id"], "text": row["text"], "created": row.get("created")}
    else:
        raise ValueError(f"unknown file type: {path}")


def paper_date(created) -> str | None:
    """`created` as YYYY-MM-DD: an ISO string (its first 10 characters), a datetime, or Unix
    seconds. The field's exact format in the jsonl files is not checked yet."""
    if created is None:
        return None
    if isinstance(created, (int, float)):
        return datetime.datetime.fromtimestamp(created, datetime.timezone.utc).date().isoformat()
    if isinstance(created, (datetime.date, datetime.datetime)):
        return created.isoformat()[:10]
    text = str(created)[:10]
    datetime.date.fromisoformat(text)       # raises on anything else, so a bad format is seen
    return text


def id_hash(doc_id: str) -> int:
    """SHA-1 of the id, mod VAL_HASH_MOD."""
    return int(hashlib.sha1(doc_id.encode("utf-8")).hexdigest(), 16) % VAL_HASH_MOD


def is_validation(source: str, doc: dict, paper_cutoff: str | None) -> bool:
    if source == "fineweb_edu":
        return id_hash(doc["id"]) == 0
    if paper_cutoff is None:
        raise ValueError("arxiv_papers needs --paper-cutoff")
    return paper_date(doc["created"]) >= paper_cutoff


def is_training_candidate(source: str, doc: dict) -> bool:
    """Every FineWeb-Edu training document; papers by id hash only (P5)."""
    return source != "arxiv_papers" or id_hash(doc["id"]) < PAPER_TRAIN_MOD


# --- Collecting sequences -----------------------------------------------------------------------

@dataclass
class Split:
    """Sequences of one split: first chunks (one per document) plus a reserve of later chunks.

    sample_seed None: keep the first `target` documents in reading order. Otherwise (P5) the
    split is never full: every document is kept, and `target` of them are taken at the end
    by a shuffle seeded from sample_seed. The reserve is capped at `target` either way, so
    with sampling it holds the earliest documents' later chunks.
    """
    target: int
    sample_seed: int | None = None
    first: list = field(default_factory=list)
    months: list = field(default_factory=list)       # YYYY-MM (or None) of each first chunk
    reserve: list = field(default_factory=list)

    @property
    def full(self) -> bool:
        return self.sample_seed is None and len(self.first) >= self.target

    def add(self, ids: list[int], seq_len: int, max_chunks: int, month: str | None = None) -> None:
        n = min(len(ids) // seq_len, max_chunks)
        if self.full or n == 0:
            return
        self.first.append(np.asarray(ids[:seq_len], dtype=np.uint32))
        self.months.append(month)
        for c in range(1, n):
            if len(self.reserve) >= self.target:
                break
            self.reserve.append(np.asarray(ids[c * seq_len:(c + 1) * seq_len], dtype=np.uint32))

    def chosen(self) -> list[int]:
        """Indices into `first` of the documents used, in reading order."""
        if self.sample_seed is None or len(self.first) <= self.target:
            return list(range(min(len(self.first), self.target)))
        order = np.random.default_rng(self.sample_seed).permutation(len(self.first))
        return sorted(order[:self.target].tolist())

    def sequences(self) -> tuple[np.ndarray, int]:
        """(n, seq_len) uint32 and how many came from the reserve."""
        chosen = self.chosen()
        extra = self.reserve[:max(0, self.target - len(chosen))]
        rows = [self.first[i] for i in chosen] + extra
        return np.stack(rows) if rows else np.zeros((0, 0), np.uint32), len(extra)

    def chosen_years(self) -> dict[str, int]:
        """How many of the documents used come from each `created` year ("none" if undated)."""
        years = collections.Counter((self.months[i] or "none")[:4] for i in self.chosen())
        return dict(sorted(years.items()))


@dataclass
class Stats:
    files: list = field(default_factory=list)
    documents: int = 0
    tokenized: int = 0
    long: int = 0                               # at least seq_len tokens
    chunks: int = 0                             # min(tokens // seq_len, max_chunks), summed
    dates: collections.Counter = field(default_factory=collections.Counter)        # YYYY-MM
    long_dates: collections.Counter = field(default_factory=collections.Counter)


def collect(source: str, paths: Iterable[str | Path], tokenize: Callable[[list[str]], list[list[int]]],
            splits: dict[str, Split], seq_len: int, max_chunks: int, min_bytes: int,
            paper_cutoff: str | None, read_all: bool = False) -> Stats:
    """Read documents in file order into `splits` ({"train", "val"} or {"all"} when inspecting)
    until every split is full (or, with read_all, to the end, for the date counts). Training
    papers that are not candidates (is_training_candidate) are skipped before tokenising."""
    stats = Stats()
    pending: list[tuple[str, str, str | None]] = []

    def flush() -> None:
        if not pending:
            return
        for (name, _, month), ids in zip(pending, tokenize([text for _, text, _ in pending])):
            stats.tokenized += 1
            n = min(len(ids) // seq_len, max_chunks)
            if n:
                stats.long += 1
                stats.chunks += n
                if month:
                    stats.long_dates[month] += 1
            splits[name].add(ids, seq_len, max_chunks, month)
        pending.clear()

    for path in paths:
        stats.files.append(str(path))
        for doc in iter_documents(path):
            stats.documents += 1
            date = paper_date(doc["created"])
            month = date[:7] if date else None
            if month:
                stats.dates[month] += 1
            if "all" in splits:
                name = "all"
            else:
                name = "val" if is_validation(source, doc, paper_cutoff) else "train"
                if name == "train" and not is_training_candidate(source, doc):
                    continue
            if splits[name].full or len(doc["text"].encode("utf-8")) < min_bytes:
                continue
            pending.append((name, doc["text"], month))
            if len(pending) >= TOKENIZE_BATCH:
                flush()
        flush()
        if all(s.full for s in splits.values()) and not read_all:
            break
    return stats


# --- Output -------------------------------------------------------------------------------------

def write_split(folder: Path, name: str, array: np.ndarray) -> None:
    tmp = folder / f"{name}.bin.tmp"
    array.astype(np.uint32).tofile(tmp)
    tmp.replace(folder / f"{name}.bin")


def print_dates(stats: Stats) -> None:
    by_year, long_by_year = collections.Counter(), collections.Counter()
    for month, n in stats.dates.items():
        by_year[month[:4]] += n
    for month, n in stats.long_dates.items():
        long_by_year[month[:4]] += n
    print("  created, by year (all documents read / tokenised long ones):")
    for year in sorted(by_year):
        print(f"    {year}: {by_year[year]:>7} / {long_by_year[year]:>6}")
    if stats.dates:
        months = sorted(stats.dates)[-24:]
        print("  created, last 24 months (all documents read):")
        for month in months:
            print(f"    {month}: {stats.dates[month]:>6}")


def print_stats(source: str, stats: Stats, seq_len: int) -> None:
    print(f"{source}: {len(stats.files)} files, {stats.documents} documents read, "
          f"{stats.tokenized} tokenised, {stats.long} with at least {seq_len} tokens "
          f"({stats.long / max(stats.tokenized, 1):.1%} of those tokenised, "
          f"{stats.long / max(stats.documents, 1):.2%} of those read), "
          f"{stats.chunks} chunks available within the per-document limit")


# --- Main ---------------------------------------------------------------------------------------

def source_files(repo: str, pattern: str) -> list[str]:
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(repo, repo_type="dataset")
    return sorted(f for f in files if fnmatch.fnmatch(f, pattern))


def downloaded(repo: str, files: list[str]) -> Iterator[str]:
    """Download each file only when the reader reaches it."""
    from huggingface_hub import hf_hub_download
    for f in files:
        print(f"  reading {repo}/{f}", flush=True)
        yield hf_hub_download(repo, f, repo_type="dataset")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="output folder; becomes data.dir")
    parser.add_argument("--model", default="qwen3_4b", help="config whose model.name gives the tokenizer")
    parser.add_argument("--seq-len", type=int, default=4608)
    parser.add_argument("--train-per-source", type=int, default=8000)
    parser.add_argument("--val-per-source", type=int, default=8)
    parser.add_argument("--max-chunks", type=int, default=4, help="sequences per document at most")
    parser.add_argument("--min-bytes-per-token", type=float, default=1.0,
                        help="skip documents with fewer than this * seq_len bytes before tokenising")
    parser.add_argument("--paper-cutoff", default=None, help="YYYY-MM-DD; required unless --inspect")
    parser.add_argument("--seed", type=int, default=None,
                        help="seed of the papers' training pick (P5); default train.seed of --model")
    parser.add_argument("--sources", nargs="+", default=list(SOURCES), choices=list(SOURCES))
    parser.add_argument("--inspect", action="store_true", help="print counts and dates, write nothing")
    args = parser.parse_args()
    if not args.inspect:
        if args.paper_cutoff is None and "arxiv_papers" in args.sources:
            parser.error("--paper-cutoff is required unless --inspect")
        if args.paper_cutoff is not None:
            datetime.date.fromisoformat(args.paper_cutoff)

    from transformers import AutoTokenizer
    from poten import config
    cfg = config.load(args.model)
    name = cfg.model.name
    seed = cfg.train.seed if args.seed is None else args.seed
    tokenizer = AutoTokenizer.from_pretrained(name)
    if len(tokenizer) >= 2 ** 32:
        raise ValueError("vocabulary does not fit in uint32")

    def tokenize(texts: list[str]) -> list[list[int]]:
        return tokenizer(texts, add_special_tokens=False)["input_ids"]

    min_bytes = int(args.min_bytes_per_token * args.seq_len)
    for source in args.sources:
        spec = SOURCES[source]
        files = source_files(spec["repo"], spec["pattern"])
        print(f"{source}: {len(files)} files in {spec['repo']}", flush=True)
        if args.inspect:
            splits = {"all": Split(args.train_per_source + args.val_per_source)}
            stats = collect(source, downloaded(spec["repo"], files), tokenize, splits, args.seq_len,
                            args.max_chunks, min_bytes, None, read_all=source == "arxiv_papers")
            print_stats(source, stats, args.seq_len)
            print(f"  enough long documents for {splits['all'].target} sequences: "
                  f"{'yes' if splits['all'].full else 'no'} ({len(splits['all'].first)} documents, "
                  f"{len(splits['all'].reserve)} later chunks in reserve)")
            if source == "arxiv_papers":
                print_dates(stats)
            continue

        papers = source == "arxiv_papers"
        splits = {"train": Split(args.train_per_source, sample_seed=seed if papers else None),
                  "val": Split(args.val_per_source)}
        stats = collect(source, downloaded(spec["repo"], files), tokenize, splits, args.seq_len,
                        args.max_chunks, min_bytes, args.paper_cutoff)
        print_stats(source, stats, args.seq_len)
        train_years = splits["train"].chosen_years() if papers else None
        if papers:
            print(f"  training candidates (id hash < {PAPER_TRAIN_MOD} of {VAL_HASH_MOD}): "
                  f"{len(splits['train'].first)} long, {len(splits['train'].chosen())} taken (seed {seed})")
            print("  training papers by year: " + ", ".join(f"{y}: {n}" for y, n in train_years.items()))
        folder = Path(args.out) / source
        folder.mkdir(parents=True, exist_ok=True)
        counts = {}
        for split_name, split in splits.items():
            array, from_reserve = split.sequences()
            write_split(folder, split_name, array)
            counts[split_name] = {"sequences": len(array), "documents": len(array) - from_reserve,
                                  "later_chunks": from_reserve, "target": split.target}
            note = "" if len(array) >= split.target else f"  SHORT of the target {split.target}"
            print(f"  {split_name}: {len(array)} sequences ({from_reserve} later chunks){note}")
        meta = {
            "source": source, "repo": spec["repo"], "seq_len": args.seq_len, "tokenizer": name,
            "dtype": "uint32", "counts": counts, "files": [Path(f).name for f in stats.files],
            "validation_rule": (f"sha1(id) % {VAL_HASH_MOD} == 0" if source == "fineweb_edu"
                                else f"created >= {args.paper_cutoff}"),
            "paper_cutoff": args.paper_cutoff if papers else None,
            "train_rule": (f"sha1(id) % {VAL_HASH_MOD} < {PAPER_TRAIN_MOD}, then {args.train_per_source} "
                           f"by a shuffle seeded from {seed}" if papers else "first in file order"),
            "train_candidates_long": len(splits["train"].first) if papers else None,
            "train_years": train_years, "seed": seed if papers else None,
            "max_chunks": args.max_chunks, "min_bytes_per_token": args.min_bytes_per_token,
            "documents_read": stats.documents, "documents_long": stats.long,
        }
        (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
