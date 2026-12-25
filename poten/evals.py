"""Evaluations (step 8). Every eval runs the model in eval mode (CMS first order, state
detached after each segment) with memory.compile on, and returns a dict that the
scripts write as one JSON file into the run folder.

8a  eval_step0   step-0 parity and report, against the base run on segments of C:
        parity:  b = b_sink = b_g = -inf and inner_lr = 0  ->  max |logits - logits_base|
                 (inner_lr = 0 because a CMS update would move W_down off 0)
        report, for each initial b = b_sink in eval.step0_b:
            gap      = ppl / ppl_base - 1
            boundary = mean nll at positions p % C < 16, vs the rest
            mass_l   = softmax weight on h rows (and sink rows) in layer l, mean over tokens
8b  eval_short   short_gap = ppl / ppl_base - 1 on the first segment of each validation
                 sequence (on <= C tokens the segmented and the full base are the same)
"""

import dataclasses
import json
import math
import os
from pathlib import Path

import torch
from torch import Tensor

from . import config
from .model import PotenModel, segmented_base_logits
from .train import RunPaths, build_model, model_device, validate

STEP0_FILE = "eval_step0.json"
SHORT_FILE = "eval_short.json"
COMPILE_ON = "memory.compile=true"
# Keys an eval may override on a trained run's saved config; any other change would make
# the model differ from the one that was trained.
EVAL_OVERRIDES = ("data.", "memory.compile")
# The 4B step-0 test's tolerance (tests/test_model.py), reported next to the exact check.
PARITY_ATOL = PARITY_RTOL = 1e-2
NEG_INF = float("-inf")


# --- Loading ----------------------------------------------------------------------------

def load_step0(model: str, exp: str | None = None, overrides: tuple[str, ...] = (), device: str = "cuda") -> tuple[PotenModel, config.Config]:
    """The untrained model (added parameters from train.seed). memory.compile is on unless
    an override turns it off."""
    cfg = config.load(model, exp, (COMPILE_ON, *overrides))
    return build_model(cfg, device), cfg


def load_run(run_dir: str | Path, overrides: tuple[str, ...] = (), device: str = "cuda") -> tuple[PotenModel, config.Config, int]:
    """Rebuild the model from outer.pt's saved config, with memory.compile on and the
    key=value overrides applied (only keys starting with EVAL_OVERRIDES; others raise
    ValueError), copy in every added parameter, and return (model, cfg, step)."""
    for item in overrides:
        key = item.partition("=")[0]
        if not key.startswith(EVAL_OVERRIDES):
            raise ValueError(f"an eval may override only {', '.join(EVAL_OVERRIDES)}; got {key!r}")
    saved = torch.load(RunPaths(Path(run_dir)).outer, map_location="cpu", weights_only=False)
    cfg = config.from_dict(saved["config"], (COMPILE_ON, *overrides))
    model = build_model(cfg, device)
    params = model.added_parameters()
    missing, unexpected = params.keys() - saved["params"].keys(), saved["params"].keys() - params.keys()
    if missing or unexpected:
        raise ValueError(f"outer.pt does not match the model: missing {sorted(missing)}, "
                         f"unexpected {sorted(unexpected)}")
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(saved["params"][name])
    return model, cfg, saved["step"]


def write_json(obj: dict, path: Path) -> None:
    """Write via a temporary file and rename, so a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def run_info(cfg: config.Config, step: int) -> dict:
    return {"step": step, "config": dataclasses.asdict(cfg)}


# --- 8a. Step 0 ---------------------------------------------------------------------------

@torch.no_grad()
def set_score_biases(model: PotenModel, b: float) -> None:
    """Fill b (memory layers) and b_sink (every layer) with b. At step 0 this equals
    building the model with memory_query.b_init = b_sink_init = b."""
    for layer in model.layers:
        layer.attn.b_sink.fill_(b)
        if layer.has_memory:
            layer.attn.b.fill_(b)


def _switch_values(model: PotenModel) -> list[torch.nn.Parameter]:
    """The parameters the parity check sets to -inf: b_sink, b and b_g."""
    out = []
    for layer in model.layers:
        out.append(layer.attn.b_sink)
        if layer.has_memory:
            out += [layer.attn.b, layer.discrepancy.gate.b_g]
    return out


def step0_parity(model: PotenModel, tokens: Tensor, C: int) -> dict:
    """Max |logits - segmented base logits| over tokens (N, L), one sequence at a time,
    with b = b_sink = b_g = -inf and inner_lr = 0; the model's values are restored after.
    Returns {"max_logit_diff": float, "exact": bool, "within_tolerance": bool}."""
    params = _switch_values(model)
    saved = [p.detach().clone() for p in params]
    inner_lrs = [layer.cms.inner_lr for layer in model.layers]
    max_diff, within = 0.0, True
    try:
        with torch.no_grad():
            for p in params:
                p.fill_(NEG_INF)
            for layer in model.layers:
                layer.cms.inner_lr = 0.0
            for i in range(tokens.shape[0]):
                x = tokens[i:i + 1]
                logits, _, _ = model(x)
                ref = segmented_base_logits(model.base, x, C)
                diff = (logits.float() - ref.float()).abs()
                max_diff = max(max_diff, diff.max().item())
                within &= bool((diff <= PARITY_ATOL + PARITY_RTOL * ref.float().abs()).all())
    finally:
        with torch.no_grad():
            for p, value in zip(params, saved):
                p.copy_(value)
        for layer, lr in zip(model.layers, inner_lrs):
            layer.cms.inner_lr = lr
    return {"max_logit_diff": max_diff, "exact": max_diff == 0.0, "within_tolerance": within,
            "tolerance": {"atol": PARITY_ATOL, "rtol": PARITY_RTOL}}


STEP0_KEYS = ("loss", "loss_by_source", "segment_loss", "gap", "boundary", "mass")


def eval_step0(model: PotenModel, tokens: Tensor, C: int, b_values: tuple[float, ...],
               sources: list[str] | None = None) -> dict:
    """{"parity": step0_parity(...), "by_b": {str(b): report}} where each report holds
    validate's loss, loss_by_source, segment_loss, gap, boundary and mass at that b.
    b and b_sink are restored after."""
    tokens = tokens.to(model_device(model))
    out = {"parity": step0_parity(model, tokens, C), "by_b": {}}
    params = _switch_values(model)
    saved = [p.detach().clone() for p in params]
    try:
        for b in b_values:
            set_score_biases(model, b)
            report = validate(model, tokens, C, sources)
            out["by_b"][str(b)] = {key: report[key] for key in STEP0_KEYS}
    finally:
        with torch.no_grad():
            for p, value in zip(params, saved):
                p.copy_(value)
    return out


# --- 8b. Short context -------------------------------------------------------------------

def eval_short(model: PotenModel, tokens: Tensor, C: int, sources: list[str] | None = None) -> dict:
    """validate on tokens[:, :C]: {"loss", "loss_by_source", "base_loss", "short_gap",
    "boundary", "mass"}. base_loss = loss - log(1 + gap), since ppl = exp(mean loss)."""
    report = validate(model, tokens[:, :C].to(model_device(model)), C, sources)
    return {"loss": report["loss"], "loss_by_source": report["loss_by_source"],
            "base_loss": report["loss"] - math.log1p(report["gap"]),
            "short_gap": report["gap"], "boundary": report["boundary"], "mass": report["mass"]}
