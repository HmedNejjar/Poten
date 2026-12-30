import pytest

from poten.config import load


def write(tmp_path, text):
    path = tmp_path / "exp.yaml"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_defaults_and_model():
    cfg = load("qwen3_4b")
    assert cfg.segment.C == 256
    assert cfg.segment.rho == 0.25
    assert cfg.model.name == "Qwen/Qwen3-4B-Base"  # model overrides settings
    assert (cfg.memory.layers.every, cfg.memory.layers.start) == (4, 3)


def test_merge_order(tmp_path):
    exp = write(tmp_path, "model: {dtype: float32}\nsegment: {C: 128}\n")
    cfg = load("qwen3_4b", exp)
    assert cfg.model.dtype == "float32"  # exp overrides model
    assert cfg.model.name == "Qwen/Qwen3-4B-Base"  # sibling key survives the merge
    assert load("qwen3_4b", exp, ["segment.C=64"]).segment.C == 64  # CLI overrides exp


def test_override_types():
    cfg = load("qwen3_4b", overrides=["segment.rho=0.25", "train.lr=1e-4", "memory_query.h_key_eps=0.5"])
    assert cfg.segment.rho == 0.25
    assert cfg.train.lr == 1e-4
    assert cfg.memory_query.h_key_eps == 0.5


@pytest.mark.parametrize("override", ["segment.nope=1", "nope=1", "memory.gates.nope=1"])
def test_unknown_key(override):
    with pytest.raises(ValueError, match="unknown"):
        load("qwen3_4b", overrides=[override])


@pytest.mark.parametrize(
    "override",
    [
        "segment.rho=0",
        "segment.rho=1.5",
        "segment.C=0",
        "segment.C=2.5",
        "memory_query.pool=max",
        "memory_query.pool_input=both",
        "memory_query.b_init=1",
        "memory.gates.alpha_max=1.5",
        "memory.gates.theta_max=0",
        "memory.layers=3",
        "train.lr=fast",
        "segment.C",
    ],
)
def test_invalid(override):
    with pytest.raises(ValueError):
        load("qwen3_4b", overrides=[override])
