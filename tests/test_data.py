"""Step 7 data: the data config, scripts/prepare_data.py on small fake files, PreparedTokens."""

import datetime
import gzip
import hashlib
import importlib.util
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from poten.config import load
from poten.data import PreparedTokens, build_source

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

ROOT = Path(__file__).resolve().parents[1]
SEQ = 12


def load_prepare():
    spec = importlib.util.spec_from_file_location("prepare_data", ROOT / "scripts" / "prepare_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prep = load_prepare()


class FakeTokenizer:
    """One token per word "w<n>" -> n; records every text it is asked to tokenise."""

    def __init__(self):
        self.seen = []

    def __len__(self):
        return 1000

    def __call__(self, texts, add_special_tokens=False):
        assert add_special_tokens is False
        self.seen.extend(texts)
        return {"input_ids": [[int(w[1:]) for w in t.split()] for t in texts]}


def words(start, n):
    return " ".join(f"w{start + i}" for i in range(n))


def id_pool(prefix, keep):
    """Ids f"{prefix}-{n}" whose SHA-1 mod 1000 satisfies keep."""
    return iter(i for i in (f"{prefix}-{n}" for n in range(10**7))
                if keep(int(hashlib.sha1(i.encode()).hexdigest(), 16) % 1000))


def write_fake_sources(folder: Path, seed=0):
    """Two FineWeb-Edu parquet files and three paper files (2010-2012, 2015-2017, 2020-2022).

    Every 2nd paper gets an id that the P5 rule makes a training candidate (hash < 50), the
    others an id that it does not.

    Document lengths (in words = tokens) are drawn from {3, 8, 15, 30, 60} with SEQ = 12, so
    some are too short, some give one sequence and some several. Each document's tokens start
    at a distinct offset, so a sequence's first token names its document.
    """
    rng = random.Random(seed)
    docs = {}
    # Every 20th FineWeb-Edu document gets an id that the hash rule holds out.
    held_ids = id_pool("held", lambda h: h == 0)
    candidate_ids = id_pool("cand", lambda h: h < 50)
    other_ids = id_pool("other", lambda h: h >= 50)
    offset = 0

    def doc(n):
        nonlocal offset
        text, offset = words(offset, n), offset + 100
        return text

    fineweb = []
    for f in range(2):
        rows = []
        for i in range(400):
            doc_id = next(held_ids) if i % 20 == 0 else f"doc-{f}-{i}"
            row = {"id": doc_id, "text": doc(rng.choice([3, 8, 15, 30, 60]))}
            rows.append(row)
            docs[int(row["text"].split()[0][1:])] = ("fineweb_edu", row["id"], None)
        path = folder / f"sample_{f:03d}.parquet"
        pq.write_table(pa.Table.from_pylist(rows), path)
        fineweb.append(str(path))
    papers = []
    for f in range(3):
        path = folder / f"{f:05d}_arxiv-papers.jsonl.gz"
        with gzip.open(path, "wt", encoding="utf-8") as g:
            for i in range(60):
                created = f"{2010 + 5 * f + i // 20}-{1 + i % 12:02d}-15T10:00:00"
                doc_id = next(candidate_ids) if i % 2 == 0 else next(other_ids)
                row = {"id": doc_id, "text": doc(rng.choice([3, 15, 30])), "created": created}
                g.write(json.dumps(row) + "\n")
                docs[int(row["text"].split()[0][1:])] = ("arxiv_papers", row["id"], created[:10])
        papers.append(str(path))
    return {"fineweb_edu": fineweb, "arxiv_papers": papers}, docs


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """Fake sources wired into prepare_data.main: no network, a fake tokenizer."""
    raw = tmp_path / "raw"
    raw.mkdir()
    files, docs = write_fake_sources(raw)
    tokenizer = FakeTokenizer()
    monkeypatch.setattr(prep, "source_files", lambda repo, pattern: files["fineweb_edu" if "fineweb" in repo else "arxiv_papers"])
    monkeypatch.setattr(prep, "downloaded", lambda repo, fs: iter(fs))
    import transformers
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", staticmethod(lambda name: tokenizer))
    return tmp_path, files, docs, tokenizer


def tokenize_with(tokenizer):
    return lambda texts: tokenizer(texts, add_special_tokens=False)["input_ids"]


def run_prepare(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["prepare_data.py", *args])
    prep.main()


# --- Config ---------------------------------------------------------------------------------

def test_data_config_keys():
    data = load("qwen3_4b").data
    assert (data.name, data.dir, data.paper_cutoff) == ("fineweb_arxiv", None, "2024-07-01")
    # An unquoted date (read by YAML as a date) becomes a YYYY-MM-DD string.
    assert load("qwen3_4b", overrides=("data.paper_cutoff=2024-06-01",)).data.paper_cutoff == "2024-06-01"
    for bad in ("data.name=pg19", "data.paper_cutoff=June", "data.paper_cutoff=2024-02-30"):
        with pytest.raises(ValueError):
            load("qwen3_4b", overrides=(bad,))


def test_build_source_fineweb_arxiv_needs_a_dir(tmp_path):
    with pytest.raises(ValueError, match="data.dir"):
        build_source(load("qwen3_4b"), 100)
    prepared(tmp_path)
    source = build_source(load("qwen3_4b", overrides=(f"data.dir={tmp_path}", f"train.seq_len={SEQ}")), 100)
    assert isinstance(source, PreparedTokens)


# --- Splitting and collecting ---------------------------------------------------------------

def test_paper_date_formats():
    assert prep.paper_date("2007-04-02T17:51:23") == "2007-04-02"
    assert prep.paper_date("2007-04-02 17:51:23") == "2007-04-02"
    assert prep.paper_date(datetime.datetime(2007, 4, 2, 17, 51)) == "2007-04-02"
    assert prep.paper_date(0) == "1970-01-01"
    assert prep.paper_date(None) is None
    with pytest.raises(ValueError):
        prep.paper_date("April 2007")


def test_validation_rules():
    ids = [f"doc-{i}" for i in range(20000)]
    held = [i for i in ids if prep.is_validation("fineweb_edu", {"id": i}, None)]
    assert held == [i for i in ids if int(hashlib.sha1(i.encode()).hexdigest(), 16) % 1000 == 0]
    assert 5 <= len(held) <= 40                                          # about 1 in 1000
    paper = lambda created: {"id": "p", "created": created}               # noqa: E731
    assert prep.is_validation("arxiv_papers", paper("2024-06-01T00:00:00"), "2024-06-01")   # inclusive
    assert not prep.is_validation("arxiv_papers", paper("2024-05-31T23:59:59"), "2024-06-01")
    with pytest.raises(ValueError):
        prep.is_validation("arxiv_papers", paper("2024-06-01"), None)


def test_split_uses_later_chunks_only_when_short():
    s = prep.Split(3)
    s.add(list(range(10)), 3, 4)                # 3 chunks: the first, 2 in reserve
    s.add(list(range(100, 102)), 3, 4)          # too short: nothing
    rows, extra = s.sequences()
    assert rows.tolist() == [[0, 1, 2], [3, 4, 5], [6, 7, 8]] and extra == 2 and rows.dtype == np.uint32
    s.add(list(range(200, 204)), 3, 4)
    s.add(list(range(300, 307)), 3, 4)          # third document: full now, reserve unused
    rows, extra = s.sequences()
    assert rows.tolist() == [[0, 1, 2], [200, 201, 202], [300, 301, 302]] and extra == 0
    s.add(list(range(400, 403)), 3, 4)          # full: ignored
    assert len(s.first) == 3
    capped = prep.Split(2)
    capped.add(list(range(30)), 3, 4)           # max_chunks = 4, reserve capped at the target
    assert len(capped.first) == 1 and len(capped.reserve) == 2


def test_training_candidate_rule():
    ids = [f"doc-{i}" for i in range(20000)]
    chosen = [i for i in ids if prep.is_training_candidate("arxiv_papers", {"id": i})]
    assert chosen == [i for i in ids if int(hashlib.sha1(i.encode()).hexdigest(), 16) % 1000 < 50]
    assert 800 <= len(chosen) <= 1200                                      # about 5%
    assert all(prep.is_training_candidate("fineweb_edu", {"id": i}) for i in ids[:100])


def test_sampled_split_keeps_everything_and_picks_by_seed():
    def filled(seed, n=10, target=4):
        s = prep.Split(target, sample_seed=seed)
        for d in range(n):
            s.add(list(range(100 * d, 100 * d + 3)), 3, 1, month=f"{2000 + d}-01")
        return s

    s = filled(0)
    assert not s.full and len(s.first) == 10                      # never full: all kept
    chosen = s.chosen()
    assert len(chosen) == 4 and chosen == sorted(chosen)
    assert chosen == filled(0).chosen()                           # same seed, same pick
    assert any(filled(k).chosen() != chosen for k in range(1, 6)) # another seed, another pick
    rows, extra = s.sequences()
    assert extra == 0 and [int(r[0]) // 100 for r in rows] == chosen
    assert s.chosen_years() == {str(2000 + i): 1 for i in chosen}
    few = filled(0, n=3)                                          # fewer than the target: all
    assert few.chosen() == [0, 1, 2]
    unsampled = prep.Split(4)
    for d in range(10):
        unsampled.add(list(range(3)), 3, 1)
    assert unsampled.full and unsampled.chosen() == [0, 1, 2, 3]  # first in reading order


def test_collect_tokenises_only_candidate_papers(fake):
    _, files, docs, tokenizer = fake
    splits = {"train": prep.Split(5, sample_seed=0), "val": prep.Split(2)}
    stats = prep.collect("arxiv_papers", files["arxiv_papers"], tokenize_with(tokenizer), splits, SEQ, 4,
                         min_bytes=SEQ, paper_cutoff="2020-06-01")
    assert len(stats.files) == 3                                  # sampled train: read to the end
    by_text = {int(t.split()[0][1:]): t for t in tokenizer.seen}
    for first_token in by_text:
        _, doc_id, created = docs[first_token]
        assert created >= "2020-06-01" or prep.is_training_candidate("arxiv_papers", {"id": doc_id})
    years = {docs[int(row[0])][2][:4] for row in splits["train"].first}
    assert {y[:3] for y in years} >= {"201", "202"}               # candidates from every file
    assert all(docs[int(row[0])][2] < "2020-06-01" for row in splits["train"].first)


def test_prepare_seed_changes_the_paper_pick(fake, monkeypatch):
    tmp_path, *_ = fake
    picks = []
    for seed in ("0", "0", "3"):
        out = tmp_path / f"prepared-{len(picks)}"
        run_prepare(monkeypatch, "--out", str(out), "--seq-len", str(SEQ), "--train-per-source", "10",
                    "--val-per-source", "2", "--paper-cutoff", "2020-06-01", "--sources", "arxiv_papers",
                    "--seed", seed)
        picks.append(np.fromfile(out / "arxiv_papers" / "train.bin", dtype=np.uint32).tolist())
    assert picks[0] == picks[1] and picks[0] != picks[2]


def test_collect_filters_by_bytes_and_stops_when_full(fake):
    _, files, docs, tokenizer = fake
    splits = {"train": prep.Split(20), "val": prep.Split(2)}
    stats = prep.collect("fineweb_edu", files["fineweb_edu"], tokenize_with(tokenizer), splits, SEQ, 4,
                         min_bytes=SEQ, paper_cutoff=None)
    # No document with fewer bytes than SEQ is tokenised; documents of 8 words pass the byte
    # filter but have fewer than SEQ tokens, so they are tokenised and dropped.
    assert all(len(t.encode()) >= SEQ for t in tokenizer.seen)
    assert stats.tokenized == len(tokenizer.seen) > stats.long > 0
    for name, split in splits.items():
        rows, _ = split.sequences()
        assert len(rows) == split.target
        for row in rows:
            source, doc_id, _ = docs[int(row[0])]
            # A document's first SEQ tokens, from one document only (never joined).
            assert row.tolist() == list(range(int(row[0]), int(row[0]) + SEQ))
            assert prep.is_validation(source, {"id": doc_id}, None) == (name == "val")
    # Stopped early only once both splits were full.
    assert len(stats.files) <= len(files["fineweb_edu"])


def test_collect_read_all_counts_every_date(fake):
    _, files, _, tokenizer = fake
    splits = {"all": prep.Split(2)}
    stats = prep.collect("arxiv_papers", files["arxiv_papers"], tokenize_with(tokenizer), splits, SEQ, 4,
                         min_bytes=SEQ, paper_cutoff=None, read_all=True)
    assert len(stats.files) == 3 and stats.documents == 180 and sum(stats.dates.values()) == 180
    assert {m[:4] for m in stats.dates} == {str(y) for f in range(3) for y in range(2010 + 5 * f, 2013 + 5 * f)}
    assert len(splits["all"].first) == 2                       # full: no more tokenising
    assert stats.tokenized < 180


def test_prepare_writes_files_and_meta(fake, monkeypatch):
    tmp_path, _, docs, _ = fake
    out = tmp_path / "prepared"
    run_prepare(monkeypatch, "--out", str(out), "--seq-len", str(SEQ), "--train-per-source", "15",
                "--val-per-source", "2", "--paper-cutoff", "2020-06-01")
    for source in ("fineweb_edu", "arxiv_papers"):
        meta = json.loads((out / source / "meta.json").read_text())
        assert meta["seq_len"] == SEQ and meta["dtype"] == "uint32" and meta["source"] == source
        assert meta["counts"]["train"]["sequences"] == 15 and meta["counts"]["val"]["sequences"] == 2
        assert not list((out / source).glob("*.tmp"))
        for split in ("train", "val"):
            rows = np.fromfile(out / source / f"{split}.bin", dtype=np.uint32).reshape(-1, SEQ)
            assert len(rows) == meta["counts"][split]["sequences"]
            for row in rows:
                row_source, doc_id, created = docs[int(row[0])]
                assert row_source == source
                held = (created >= "2020-06-01") if source == "arxiv_papers" else \
                    prep.is_validation(source, {"id": doc_id}, None)
                assert held == (split == "val")
                if source == "arxiv_papers" and split == "train":
                    assert prep.is_training_candidate(source, {"id": doc_id})
    meta = json.loads((out / "arxiv_papers" / "meta.json").read_text())
    assert meta["paper_cutoff"] == "2020-06-01" and meta["seed"] == 0          # train.seed
    assert sum(meta["train_years"].values()) == 15 and meta["train_candidates_long"] > 15
    assert meta["train_rule"].startswith("sha1(id) % 1000 < 50")
    assert len(meta["files"]) == 3                                            # read to the end
    assert json.loads((out / "fineweb_edu" / "meta.json").read_text())["train_rule"] == "first in file order"


def test_prepare_inspect_writes_nothing(fake, monkeypatch, capsys):
    tmp_path, *_ = fake
    out = tmp_path / "prepared"
    run_prepare(monkeypatch, "--out", str(out), "--inspect", "--seq-len", str(SEQ),
                "--train-per-source", "10", "--val-per-source", "2")
    assert not out.exists()
    printed = capsys.readouterr().out
    assert "fineweb_edu:" in printed and "created, by year" in printed and "2022" in printed


def test_prepare_needs_a_cutoff_to_write(fake, monkeypatch):
    tmp_path, *_ = fake
    with pytest.raises(SystemExit):
        run_prepare(monkeypatch, "--out", str(tmp_path / "prepared"), "--seq-len", str(SEQ))


# --- PreparedTokens -------------------------------------------------------------------------

def prepared(root: Path, n_train=(5, 3), n_val=(2, 2), seq_len=SEQ):
    """Prepared files where every token of row r of source s is 100 * s + r (train) or
    100 * s + 50 + r (val), so a row names its source and index."""
    for s, source in enumerate(PreparedTokens.SOURCES):
        folder = root / source
        folder.mkdir(parents=True)
        for split, n, base in (("train", n_train[s], 0), ("val", n_val[s], 50)):
            rows = np.repeat(np.arange(n, dtype=np.uint32)[:, None] + 100 * s + base, seq_len, axis=1)
            rows.tofile(folder / f"{split}.bin")
        (folder / "meta.json").write_text(json.dumps({"seq_len": seq_len}))
    return root


def labels(batch):
    return [divmod(int(row[0]), 100) for row in batch]          # (source, index)


def test_prepared_tokens_alternate_sources_and_cover_each_pass(tmp_path):
    source = PreparedTokens(prepared(tmp_path), SEQ, seed=0)
    drawn = labels(torch.cat([source.next_batch(2) for _ in range(15)]))   # 30 sequences
    assert [s for s, _ in drawn] == [0, 1] * 15
    fineweb = [i for s, i in drawn if s == 0]                   # 15 = 3 passes over 5 rows
    papers = [i for s, i in drawn if s == 1]                    # 15 = 5 passes over 3 rows
    passes = [fineweb[p * 5:(p + 1) * 5] for p in range(3)] + [papers[p * 3:(p + 1) * 3] for p in range(5)]
    for p in passes:
        assert sorted(p) == list(range(len(p)))                 # each row once per pass
    assert len({tuple(p) for p in passes[:3]}) > 1              # a new order on a later pass
    batch = source.next_batch(1)
    assert batch.dtype == torch.int64 and batch.shape == (1, SEQ)


def test_prepared_tokens_resume_and_seed(tmp_path):
    root = prepared(tmp_path)
    a = PreparedTokens(root, SEQ, seed=0)
    batches = [a.next_batch(3) for _ in range(5)]
    b = PreparedTokens(root, SEQ, seed=0)
    b.load_state_dict({"position": 6})
    assert b.state_dict() == {"position": 6}
    assert torch.equal(b.next_batch(3), batches[2])
    other = PreparedTokens(root, SEQ, seed=1).next_batch(15)
    assert labels(other) != labels(torch.cat(batches))          # another seed, another order


def test_prepared_tokens_validation(tmp_path):
    source = PreparedTokens(prepared(tmp_path), SEQ, seed=0)
    val = source.validation(4)
    assert labels(val) == [(0, 50), (1, 50), (0, 51), (1, 51)]
    assert torch.equal(val, source.validation(4))
    assert source.validation_sources(4) == ["fineweb_edu", "arxiv_papers"] * 2
    with pytest.raises(ValueError, match="validation sequences"):
        source.validation(6)


def test_prepared_tokens_checks_the_files(tmp_path):
    with pytest.raises(ValueError, match="holds sequences of"):
        PreparedTokens(prepared(tmp_path / "a"), SEQ + 1, seed=0)
    with pytest.raises(ValueError, match="empty"):
        PreparedTokens(prepared(tmp_path / "b", n_train=(0, 3)), SEQ, seed=0)
