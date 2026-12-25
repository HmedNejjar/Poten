"""Config schema, YAML chain (settings -> model -> exp -> key=value) and validation."""

import datetime
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Optional, get_args, get_origin, get_type_hints

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
DATA_NAMES = (None, "random", "fineweb_arxiv")


@dataclass(frozen=True)
class Segment:
    C: int
    rho: Optional[float]


@dataclass(frozen=True)
class MemQuery:
    n_sink: int
    b_init: float
    b_sink_init: float
    pool: str
    pool_input: str
    h_key_eps: float


@dataclass(frozen=True)
class Layers:
    every: int
    start: int


@dataclass(frozen=True)
class Gates:
    eta_max: Optional[float]
    theta_max: Optional[float]
    alpha_max: Optional[float]
    eta_bias: float
    theta_bias: float
    alpha_bias: float


@dataclass(frozen=True)
class Memory:
    d_k: Optional[int]
    hidden: Optional[int]
    layers: Layers
    momentum_reset: bool
    chunk_size: int
    compile: bool
    gates: Gates


@dataclass(frozen=True)
class Discrepancy:
    gate_rank: int
    gate_bias_init: float


@dataclass(frozen=True)
class CMS:
    levels: int
    hidden: int
    gate_rank: int
    gate_bias_init: float
    inner_lr: float
    C_0: int
    second_order: bool


@dataclass(frozen=True)
class Train:
    lr: Optional[float]
    lr_bias: Optional[float]
    weight_decay: Optional[float]
    warmup: int
    seq_len: int
    batch_size: int
    grad_accum: int
    bptt_segments: int
    steps: int
    save_every: int
    eval_every: int
    val_sequences: int
    seed: int


@dataclass(frozen=True)
class Data:
    name: Optional[str]
    dir: Optional[str]
    paper_cutoff: Optional[str]


@dataclass(frozen=True)
class Eval:
    step0_b: tuple[float, ...]


@dataclass(frozen=True)
class Model:
    name: Optional[str]
    dtype: Optional[str]


@dataclass(frozen=True)
class Config:
    segment: Segment
    memory_query: MemQuery
    memory: Memory
    discrepancy: Discrepancy
    cms: CMS
    train: Train
    data: Data
    eval: Eval
    model: Model


def _merge(base: dict, new: dict) -> dict:
    out = dict(base)
    for key, value in new.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _convert(kind, value, path: str):
    """Check `value` against the annotated type and return it in that type."""
    if is_dataclass(kind):
        return _build(kind, value, path)
    if get_origin(kind) is tuple:  # tuple[X, ...] from a YAML list
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{path}: expected a list, got {value!r}")
        item = get_args(kind)[0]
        return tuple(_convert(item, v, f"{path}[{i}]") for i, v in enumerate(value))
    if get_origin(kind) is not None:  # Optional[X]
        if value is None:
            return None
        kind = get_args(kind)[0]
    if kind is float:
        # PyYAML reads "1e-4" (no dot) as a string.
        if isinstance(value, (int, float, str)) and not isinstance(value, bool):
            try:
                return float(value)
            except ValueError:
                pass
    elif kind is str and isinstance(value, datetime.date):
        return value.isoformat()            # PyYAML reads an unquoted 2024-01-01 as a date
    elif type(value) is kind:
        return value
    raise ValueError(f"{path}: expected {kind.__name__}, got {value!r}")


def _build(cls, data, path: str = ""):
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping, got {data!r}")
    names = [f.name for f in fields(cls)]
    prefix = f"{path}." if path else ""
    unknown = [prefix + str(k) for k in data if k not in names]
    if unknown:
        raise ValueError(f"unknown config keys: {', '.join(unknown)}")
    missing = [prefix + n for n in names if n not in data]
    if missing:
        raise ValueError(f"missing config keys: {', '.join(missing)}")
    hints = get_type_hints(cls)
    return cls(**{n: _convert(hints[n], data[n], prefix + n) for n in names})


def _validate(cfg: Config) -> None:
    def check(ok: bool, message: str) -> None:
        if not ok:
            raise ValueError(message)

    check(cfg.segment.C >= 1, "segment.C must be at least 1")
    rho = cfg.segment.rho
    check(rho is None or 0 < rho <= 1, "segment.rho must be in (0, 1]")
    check(cfg.memory_query.n_sink >= 0, "memory_query.n_sink must not be negative")
    check(cfg.memory_query.b_init < 0, "memory_query.b_init must be negative")
    check(cfg.memory_query.b_sink_init < 0, "memory_query.b_sink_init must be negative")
    check(cfg.memory_query.pool in ("weighted", "mean"), "memory_query.pool must be weighted or mean")
    check(cfg.memory_query.pool_input in ("normed", "raw"), "memory_query.pool_input must be normed or raw")
    check(cfg.memory_query.h_key_eps > 0, "memory_query.h_key_eps must be positive")
    for name in ("d_k", "hidden"):
        value = getattr(cfg.memory, name)
        check(value is None or value >= 1, f"memory.{name} must be at least 1")
    check(cfg.memory.layers.every >= 1, "memory.layers.every must be at least 1")
    check(cfg.memory.layers.start >= 0, "memory.layers.start must not be negative")
    check(cfg.memory.chunk_size >= 1, "memory.chunk_size must be at least 1")
    for name in ("eta_max", "theta_max", "alpha_max"):
        value = getattr(cfg.memory.gates, name)
        check(value is None or 0 < value <= 1, f"memory.gates.{name} must be in (0, 1]")
    check(cfg.discrepancy.gate_bias_init < 0, "discrepancy.gate_bias_init must be negative")
    check(cfg.discrepancy.gate_rank >= 1, "discrepancy.gate_rank must be at least 1")
    check(cfg.cms.levels >= 0, "cms.levels must not be negative")
    check(cfg.cms.hidden >= 1, "cms.hidden must be at least 1")
    check(cfg.cms.gate_rank >= 1, "cms.gate_rank must be at least 1")
    check(cfg.cms.inner_lr >= 0, "cms.inner_lr must not be negative")
    check(cfg.cms.C_0 >= 1, "cms.C_0 must be at least 1")
    for name in ("lr", "lr_bias", "weight_decay"):
        value = getattr(cfg.train, name)
        check(value is None or value >= 0, f"train.{name} must not be negative")
    check(cfg.train.warmup >= 0, "train.warmup must not be negative")
    check(cfg.train.seq_len >= 2, "train.seq_len must be at least 2")
    for name in ("batch_size", "grad_accum", "bptt_segments", "steps", "save_every", "eval_every", "val_sequences"):
        check(getattr(cfg.train, name) >= 1, f"train.{name} must be at least 1")
    check(len(cfg.eval.step0_b) >= 1 and all(b < 0 for b in cfg.eval.step0_b),
          "eval.step0_b must be a non-empty list of negative values")
    check(cfg.data.name in DATA_NAMES, f"data.name must be one of {DATA_NAMES}")
    if cfg.data.paper_cutoff is not None:
        try:
            datetime.date.fromisoformat(cfg.data.paper_cutoff)
        except ValueError:
            raise ValueError("data.paper_cutoff must be a date, YYYY-MM-DD") from None


def _read_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _override(item: str) -> dict:
    """'a.b=1' -> {'a': {'b': 1}}"""
    key, sep, text = item.partition("=")
    if not sep:
        raise ValueError(f"override must look like key=value, got {item!r}")
    value = yaml.safe_load(text)
    for part in reversed(key.split(".")):
        value = {part: value}
    return value


def from_dict(data: dict, overrides: tuple = ()) -> Config:
    """A config from a full dict (e.g. dataclasses.asdict of a saved one), with key=value
    overrides applied, then validated."""
    for item in overrides:
        data = _merge(data, _override(item))
    cfg = _build(Config, data)
    _validate(cfg)
    return cfg


def load(model: str, exp: Optional[str] = None, overrides: tuple = ()) -> Config:
    """Load a config.

    `model` and `exp` are names under configs/imported_models and configs/exp,
    or paths to YAML files.
    """

    def resolve(name: str, folder: str) -> Path:
        if str(name).endswith((".yaml", ".yml")):
            return Path(name)
        return CONFIG_DIR / folder / f"{name}.yaml"

    data = _read_yaml(CONFIG_DIR / "settings.yaml")
    data = _merge(data, _read_yaml(resolve(model, "imported_models")))
    if exp is not None:
        data = _merge(data, _read_yaml(resolve(exp, "exp")))
    for item in overrides:
        data = _merge(data, _override(item))
    cfg = _build(Config, data)
    _validate(cfg)
    return cfg
