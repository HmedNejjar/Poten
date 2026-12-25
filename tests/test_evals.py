"""Tests for the step-0 and short-context evals (8a, 8b), their config keys and the
compiled write, on a tiny random Qwen3."""

import dataclasses
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from poten import evals
from poten.config import from_dict, load
from poten.memory import write
from poten.metrics import token_nll
from poten.model import PotenModel, segmented_base_logits
from poten.train import added_state_dict, validate
from test_model import C, N_LAYERS, VOCAB, activate_memory_rows, tiny_model, tokens

ROOT = Path(__file__).resolve().parents[1]
TINY = [f"segment.C={C}", "memory.d_k=8", "memory.hidden=16", "memory.chunk_size=4",
        "cms.hidden=16", "cms.gate_rank=4", "discrepancy.gate_rank=4"]
SOURCES = ["a", "b", "a", "b"]


def batch():
    """4 sequences of 3 segments: the CMS levels update after segment 2."""
    return torch.cat([tokens(L=3 * C, seed=1), tokens(L=3 * C, seed=2)])


def tiny_build(cfg, device="cpu"):
    """build_model with a tiny random base in place of Qwen3-4B (seeded like from_pretrained)."""
    torch.manual_seed(0)
    qc = Qwen3Config(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                     intermediate_size=128, num_hidden_layers=N_LAYERS, vocab_size=VOCAB,
                     attn_implementation="eager")
    base = Qwen3ForCausalLM(qc).eval()
    torch.manual_seed(cfg.train.seed)
    return PotenModel(base, cfg).to(device)


def bias_values(model):
    """(b_sink per layer, b per memory layer, b_g per memory layer, inner_lr per layer)."""
    return ([l.attn.b_sink.item() for l in model.layers],
            [l.attn.b.item() for l in model.layers if l.has_memory],
            [l.discrepancy.gate.b_g.tolist() for l in model.layers if l.has_memory],
            [l.cms.inner_lr for l in model.layers])


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- Config -------------------------------------------------------------------------------

def test_eval_config_defaults():
    cfg = load("qwen3_4b")
    assert cfg.memory.compile is False
    assert cfg.eval.step0_b == (-3.0, -5.0, -8.0)


def test_step0_b_reads_a_yaml_list():
    assert load("qwen3_4b", overrides=["eval.step0_b=[-4, -6.5]"]).eval.step0_b == (-4.0, -6.5)


@pytest.mark.parametrize("value", ["[]", "[-3, 0]", "[-3, 2]", "-3", "[-3, abc]"])
def test_step0_b_rejects_bad_values(value):
    with pytest.raises(ValueError):
        load("qwen3_4b", overrides=[f"eval.step0_b={value}"])


def test_from_dict_round_trips_a_saved_config():
    cfg = load("qwen3_4b", overrides=["eval.step0_b=[-4]", "data.paper_cutoff=2025-01-01"])
    assert from_dict(dataclasses.asdict(cfg)) == cfg
    again = from_dict(dataclasses.asdict(cfg), ("memory.compile=true", "data.name=random"))
    assert again.memory.compile is True and again.data.name == "random"
    assert again.eval == cfg.eval


# --- Compiled write -----------------------------------------------------------------------

def test_compile_off_uses_the_eager_write():
    model = tiny_model(**{"memory.compile": "false"})
    assert all(l.write is write for l in model.layers if l.has_memory)


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the CPU fallback")
def test_compile_on_without_cuda_falls_back_to_eager():
    model = tiny_model(**{"memory.compile": "true"})
    assert all(l.write is write for l in model.layers if l.has_memory)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="torch.compile of the write needs CUDA")
@torch.no_grad()
def test_compiled_write_matches_eager():
    eager = tiny_model(**{"memory.compile": "false"}).cuda()
    compiled = tiny_model(**{"memory.compile": "true"}).cuda()
    layers = [l for l in compiled.layers if l.has_memory]
    assert all(l.write is layers[0].write for l in layers)        # built once, shared
    assert layers[0].write is not write
    x = tokens(L=2 * C).cuda()
    torch.testing.assert_close(compiled(x)[0], eager(x)[0])


# --- 8a. Step 0 ---------------------------------------------------------------------------

def test_set_score_biases_fills_b_and_b_sink_only():
    model = tiny_model()
    _, _, b_g, _ = bias_values(model)
    evals.set_score_biases(model, -2.0)
    b_sink, b, b_g_after, _ = bias_values(model)
    assert b_sink == [-2.0] * N_LAYERS and b == [-2.0] * len(model.memory_layers)
    assert b_g_after == b_g


def test_set_score_biases_equals_building_with_that_b():
    """Filling b in place at step 0 gives the same model as memory_query.b_init = b."""
    x = batch()
    model = tiny_model()
    evals.set_score_biases(model, -3.0)
    built = tiny_model(**{"memory_query.b_init": -3.0, "memory_query.b_sink_init": -3.0})
    for (name, p), (_, q) in zip(model.added_parameters().items(), built.added_parameters().items()):
        torch.testing.assert_close(p, q, rtol=0, atol=0, msg=name)
    assert validate(model, x, C)["gap"] == validate(built, x, C)["gap"]


def test_parity_holds_at_step0_and_restores_the_model():
    model = tiny_model()
    before = bias_values(model)
    parity = evals.step0_parity(model, batch(), C)
    assert parity["within_tolerance"]
    assert parity["max_logit_diff"] < 1e-4
    assert parity["exact"] == (parity["max_logit_diff"] == 0.0)
    assert bias_values(model) == before
    assert all(lr > 0 for lr in before[3])


def test_parity_sets_inner_lr_to_zero():
    """With inner_lr kept, the CMS update after segment 2 moves W_down off 0 and the
    model leaves the base from segment 3: parity must switch the updates off."""
    model = tiny_model(**{"cms.inner_lr": 1.0})
    x = batch()
    for layer in model.layers:
        layer.attn.b_sink.data.fill_(float("-inf"))
        if layer.has_memory:
            layer.attn.b.data.fill_(float("-inf"))
            layer.discrepancy.gate.b_g.data.fill_(float("-inf"))
    with torch.no_grad():
        logits, _, _ = model(x)
    ref = segmented_base_logits(model.base, x, C)
    assert (logits[:, 2 * C:] - ref[:, 2 * C:]).abs().max() > 1e-3     # updates break parity
    model = tiny_model(**{"cms.inner_lr": 1.0})
    assert evals.step0_parity(model, x, C)["within_tolerance"]


def test_parity_fails_when_the_levels_are_nonzero():
    model = tiny_model()
    activate_memory_rows(model)                    # W_down != 0: the levels add to the output
    parity = evals.step0_parity(model, batch(), C)
    assert not parity["within_tolerance"] and parity["max_logit_diff"] > 1e-2


def test_parity_restores_the_model_after_an_error(monkeypatch):
    model = tiny_model()
    before = bias_values(model)

    def fail(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(evals, "segmented_base_logits", fail)
    with pytest.raises(RuntimeError):
        evals.step0_parity(model, batch(), C)
    assert bias_values(model) == before


def test_eval_step0_reports_each_b():
    model = tiny_model()
    x = batch()
    before = bias_values(model)
    result = evals.eval_step0(model, x, C, (-3.0, -8.0), SOURCES)
    assert set(result) == {"parity", "by_b"}
    assert list(result["by_b"]) == ["-3.0", "-8.0"]
    for report in result["by_b"].values():
        assert set(report) == set(evals.STEP0_KEYS)
        assert set(report["loss_by_source"]) == {"a", "b"}
        assert len(report["segment_loss"]) == 3
        assert len(report["mass"]["h"]) == len(model.memory_layers)
        assert len(report["mass"]["sink"]) == N_LAYERS
    assert bias_values(model) == before

    evals.set_score_biases(model, -3.0)
    expected = validate(model, x, C, SOURCES)
    for key in evals.STEP0_KEYS:
        assert json.dumps(result["by_b"]["-3.0"][key]) == json.dumps(expected[key]), key   # NaN-safe


def test_more_negative_b_takes_less_mass():
    result = evals.eval_step0(tiny_model(), batch(), C, (-3.0, -8.0))
    for kind in ("h", "sink"):
        high, low = result["by_b"]["-3.0"]["mass"][kind], result["by_b"]["-8.0"]["mass"][kind]
        assert all(l < h for l, h in zip(low, high)), kind


# --- 8b. Short context -------------------------------------------------------------------

def test_eval_short_uses_the_first_segment_only():
    model = tiny_model()
    x = batch()
    result = evals.eval_short(model, x, C, SOURCES)
    y = x.clone()
    y[:, C:] = (y[:, C:] + 1) % VOCAB                      # change every later token
    # json.dumps compares the NaN 'rest' boundary loss too (C = 8 < 16: no later positions)
    assert json.dumps(evals.eval_short(model, y, C, SOURCES)) == json.dumps(result)
    expected = validate(model, x[:, :C], C, SOURCES)
    assert result["loss"] == expected["loss"] and result["short_gap"] == expected["gap"]
    assert set(result) == {"loss", "loss_by_source", "base_loss", "short_gap", "boundary", "mass"}


def test_eval_short_base_loss_is_the_base_on_one_segment():
    model = tiny_model()
    x = batch()
    result = evals.eval_short(model, x, C)
    with torch.no_grad():
        base = token_nll(model.base(x[:, :C]).logits, x[:, :C]).mean().item()
    assert math.isclose(result["base_loss"], base, rel_tol=1e-5)
    assert math.isclose(result["short_gap"], math.exp(result["loss"] - base) - 1, rel_tol=1e-4, abs_tol=1e-7)


# --- Loading and output -------------------------------------------------------------------

def save_outer(root, model, cfg, step=7):
    root.mkdir(parents=True, exist_ok=True)
    torch.save({"params": added_state_dict(model), "config": dataclasses.asdict(cfg), "step": step},
               root / "outer.pt")


def test_load_run_restores_parameters_and_config(tmp_path, monkeypatch):
    monkeypatch.setattr(evals, "build_model", tiny_build)
    cfg = load("qwen3_4b", overrides=TINY + ["train.seed=5"])
    trained = tiny_build(cfg)
    activate_memory_rows(trained)                          # differ from a fresh build
    save_outer(tmp_path, trained, cfg)

    model, loaded, step = evals.load_run(tmp_path, ("data.name=random",), device="cpu")
    assert step == 7
    assert loaded.memory.compile is True and loaded.data.name == "random"
    assert loaded.train.seed == 5 and loaded.segment.C == C
    for (name, p), q in zip(model.added_parameters().items(), trained.added_parameters().values()):
        torch.testing.assert_close(p, q, rtol=0, atol=0, msg=name)

    _, off, _ = evals.load_run(tmp_path, ("memory.compile=false",), device="cpu")
    assert off.memory.compile is False


@pytest.mark.parametrize("override", ["segment.C=16", "cms.inner_lr=0", "memory.chunk_size=1"])
def test_load_run_refuses_model_overrides(tmp_path, monkeypatch, override):
    monkeypatch.setattr(evals, "build_model", tiny_build)
    cfg = load("qwen3_4b", overrides=TINY)
    save_outer(tmp_path, tiny_build(cfg), cfg)
    with pytest.raises(ValueError, match="may override only"):
        evals.load_run(tmp_path, (override,), device="cpu")


def test_load_run_refuses_mismatched_parameters(tmp_path, monkeypatch):
    monkeypatch.setattr(evals, "build_model", tiny_build)
    cfg = load("qwen3_4b", overrides=TINY)
    save_outer(tmp_path, tiny_build(cfg), cfg)
    saved = torch.load(tmp_path / "outer.pt", weights_only=False)
    saved["params"].pop(next(iter(saved["params"])))
    saved["params"]["extra"] = torch.zeros(1)
    torch.save(saved, tmp_path / "outer.pt")
    with pytest.raises(ValueError, match="does not match"):
        evals.load_run(tmp_path, device="cpu")


def test_load_step0_turns_compile_on(monkeypatch):
    monkeypatch.setattr(evals, "build_model", tiny_build)
    _, cfg = evals.load_step0("qwen3_4b", overrides=tuple(TINY), device="cpu")
    assert cfg.memory.compile is True
    _, cfg = evals.load_step0("qwen3_4b", overrides=(*TINY, "memory.compile=false"), device="cpu")
    assert cfg.memory.compile is False


def test_write_json_is_atomic(tmp_path):
    path = tmp_path / "out" / "x.json"
    evals.write_json({"a": 1, "b": {3: [1.5]}}, path)
    assert json.loads(path.read_text()) == {"a": 1, "b": {"3": [1.5]}}
    assert list(path.parent.iterdir()) == [path]


# --- Scripts --------------------------------------------------------------------------------

SCRIPT_ARGS = TINY + ["data.name=random", f"train.seq_len={3 * C}", "train.val_sequences=2",
                      "eval.step0_b=[-3, -8]", "memory.compile=false"]


def test_eval_step0_script(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(evals, "build_model", tiny_build)
    module = script("eval_step0")
    monkeypatch.setattr(sys, "argv", ["eval_step0.py", "--run", str(tmp_path), "--device", "cpu", *SCRIPT_ARGS])
    module.main()
    out = json.loads((tmp_path / evals.STEP0_FILE).read_text())
    assert out["step"] == 0 and out["config"]["eval"]["step0_b"] == [-3.0, -8.0]
    assert out["parity"]["within_tolerance"] is True
    assert list(out["by_b"]) == ["-3.0", "-8.0"]
    assert set(out["by_b"]["-3.0"]["loss_by_source"]) == {"random"}
    printed = capsys.readouterr().out
    assert "parity" in printed and "b = -8.0" in printed


def test_eval_short_script_on_a_run_and_at_step0(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(evals, "build_model", tiny_build)
    module = script("eval_short")

    step0_dir = tmp_path / "step0"
    monkeypatch.setattr(sys, "argv", ["eval_short.py", "--run", str(step0_dir), "--step0",
                                      "--device", "cpu", *SCRIPT_ARGS])
    module.main()
    at_step0 = json.loads((step0_dir / evals.SHORT_FILE).read_text())
    assert at_step0["step"] == 0

    run_dir = tmp_path / "run"
    cfg = load("qwen3_4b", overrides=SCRIPT_ARGS)
    trained = tiny_build(cfg)
    activate_memory_rows(trained)
    save_outer(run_dir, trained, cfg, step=11)
    monkeypatch.setattr(sys, "argv", ["eval_short.py", "--run", str(run_dir), "--device", "cpu",
                                      "memory.compile=false"])
    module.main()
    trained_out = json.loads((run_dir / evals.SHORT_FILE).read_text())
    assert trained_out["step"] == 11
    assert trained_out["base_loss"] == pytest.approx(at_step0["base_loss"])   # same base, same data
    assert trained_out["loss"] != at_step0["loss"]
    assert "short gap" in capsys.readouterr().out
