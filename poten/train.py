"""Outer training (step 7): train the added parameters through the writes and CMS steps.

One optimiser step accumulates grad_accum batches of (batch_size, seq_len) tokens:

    states = init_state(B)
    for each window w (window_ends: at most K = bptt_segments segments):
        for each segment s in w:
            logits_s, states = forward_segment(x_s, states)      incl. the CMS inner step
        loss_w = sum_{s in w} sum_i CE(logits_{s,i}, x_{s,i+1}) / (B (L - 1) grad_accum)
        loss_w.backward()                                        second order
        states = cut(states)
    clip ||grad|| <= 1;  AdamW step;  scheduler step;  zero grads

Windows (P4): segments are numbered s = 1..S and a window ends after segment s when
(s + 1) mod K = 0, and after the last one; with K = 4, S = 18: {1-3} {4-7} {8-11} {12-15}
{16-18}. CMS updates come after even segments (multiples of C_0 = 2) and apply from s + 1;
with an even K every cut is odd, so no update sits on a cut.

The outer loss covers every position but the sequence's last; a window's last position
predicts the next window's first token. cut keeps every value and frees the graph, but
keeps a direct path to the initial values:

    M   <- M_0 + (M - M_0).detach()          each memory layer
    W_l <- W_l0 + (W_l - W_l0).detach()      each CMS level
    U, G_l, S_l <- detached

Parameter groups (AdamW, betas (0.9, 0.95)):
    bias      b, b_sink, h-key gain                           lr_bias, no weight decay
    no_decay  b1, w_s, write-gate bias, b_g, level-gate b     lr, no weight decay
    decay     every other added parameter (matrices, sinks)   lr, weight_decay
Schedule: linear warmup over `warmup` steps, then cosine decay to 10% of the peak at `steps`.

Run folder: train_state.pt (resume), outer.pt (added parameters only, for the evals),
log.jsonl (one JSON object per logged step).
"""

import dataclasses
import json
import math
import os
import random
import signal
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from . import config
from .block import LayerState
from .cms import CMSState
from .data import TokenSource, build_source
from .memory import MemoryState
from .metrics import boundary_loss, layer_means, mean_mass, relative_gap, segment_means, token_nll
from .model import PotenModel, segmented_base_logits

BETAS = (0.9, 0.95)
BIAS_SUFFIXES = (".attn.b", ".attn.b_sink", ".attn.h_key_gain")
NO_DECAY_SUFFIXES = (".memory.b1", ".query.w_s", ".gates.proj.bias", ".gate.b_g", ".cms.gates.b")
# Diagnostic gradient norms: name suffixes per group.
DIAGNOSTICS = {"M_0": (".memory.W1", ".memory.b1", ".memory.W2"), "Wq": (".query.Wq",),
               "read": (".attn.Wk_h", ".attn.Wv_h"), "write": (".Wk_w", ".Wv_w")}
CLIP = 1.0
FINAL_LR_FRACTION = 0.1


@dataclass
class RunPaths:
    root: Path

    @property
    def train_state(self) -> Path:
        return self.root / "train_state.pt"

    @property
    def outer(self) -> Path:
        return self.root / "outer.pt"

    @property
    def log(self) -> Path:
        return self.root / "log.jsonl"


def build_model(cfg: config.Config, device: str = "cpu") -> PotenModel:
    """Load the frozen base, then seed with train.seed just before the added modules are built."""
    return PotenModel.from_pretrained(cfg, device=device)


def model_device(model: PotenModel) -> torch.device:
    return model.base.lm_head.weight.device


# --- Optimiser ------------------------------------------------------------------------

def param_groups(model: PotenModel, cfg: config.Train) -> list[dict]:
    """The three AdamW groups (bias, no_decay, decay), each {"name", "params", "lr", "weight_decay"}.

    Every added parameter is in exactly one group; the frozen base is in none.
    """
    if cfg.lr is None or cfg.lr_bias is None or cfg.weight_decay is None:
        raise ValueError("train.lr, train.lr_bias and train.weight_decay must be set")
    groups = {"bias": [], "no_decay": [], "decay": []}
    for name, p in model.added_parameters().items():
        if name.endswith(BIAS_SUFFIXES):
            groups["bias"].append(p)
        elif name.endswith(NO_DECAY_SUFFIXES):
            groups["no_decay"].append(p)
        else:
            groups["decay"].append(p)
    settings = {"bias": (cfg.lr_bias, 0.0), "no_decay": (cfg.lr, 0.0), "decay": (cfg.lr, cfg.weight_decay)}
    return [{"name": k, "params": v, "lr": settings[k][0], "weight_decay": settings[k][1]}
            for k, v in groups.items() if v]


def lr_factor(step: int, cfg: config.Train) -> float:
    """Multiplier on each group's lr: (step + 1) / warmup during warmup, then cosine from 1
    down to FINAL_LR_FRACTION at cfg.steps."""
    if step < cfg.warmup:
        return (step + 1) / cfg.warmup
    progress = min(1.0, (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup))
    return FINAL_LR_FRACTION + (1 - FINAL_LR_FRACTION) * 0.5 * (1 + math.cos(math.pi * progress))


def build_optimizer(model: PotenModel, cfg: config.Train
                    ) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    """AdamW over param_groups with BETAS, and a LambdaLR scheduler using lr_factor."""
    optimizer = torch.optim.AdamW(param_groups(model, cfg), betas=BETAS)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(step, cfg))
    return optimizer, scheduler


# --- One step ----------------------------------------------------------------------------

def cut(model: PotenModel, states: list[LayerState]) -> list[LayerState]:
    """The window cut: same values, no graph, direct path to M_0 and the initial level weights."""
    out = []
    for layer, st in zip(model.layers, states):
        memory = None
        if st.memory is not None:
            M = tuple(p0 + (p - p0).detach() for p, p0 in zip(st.memory.M_params, layer.memory.initial()))
            memory = MemoryState(M, tuple(u.detach() for u in st.memory.U))
        initial = zip(layer.cms.W_gate, layer.cms.W_up, layer.cms.W_down)
        levels = tuple(tuple(w0 + (w - w0).detach() for w, w0 in zip(params, init))
                       for params, init in zip(st.cms.levels, initial))
        grad_sum = None
        if st.cms.grad_sum is not None:
            grad_sum = tuple(tuple(G.detach() for G in G_l) for G_l in st.cms.grad_sum)
        ratio = None if st.cms.ratio is None else tuple(r.detach() for r in st.cms.ratio)
        out.append(LayerState(memory, CMSState(levels, grad_sum, st.cms.segment, ratio)))
    return out


def window_ends(n_segments: int, K: int) -> list[int]:
    """The last segment (1-indexed) of each window: every s with (s + 1) % K == 0, and the
    last segment. Each window has at most K segments; the first has K - 1 (K = 1: one each)."""
    if K < 1:
        raise ValueError("K must be at least 1")
    ends = [s for s in range(1, n_segments) if (s + 1) % K == 0]
    return ends + [n_segments] if n_segments else []


def backward_sequences(model: PotenModel, tokens: Tensor, K: int, scale: float) -> dict:
    """Forward one batch (B, L) in the windows of window_ends (at most K segments each),
    backward each window's loss times `scale`, cut between windows.

    Returns {"loss": mean outer CE over the batch's predictions (float),
             "segment_loss": mean CE per segment index (list of floats)}.
    """
    B, L = tokens.shape
    C, n_pred = model.C, B * (L - 1)
    starts = list(range(0, L, C))
    states = model.init_state(B)
    total, segment_loss = 0.0, []
    first = 0
    for last in window_ends(len(starts), K):
        window_loss = 0.0
        for s in starts[first:last]:
            seg = tokens[:, s:s + C]
            # The training segment, as in PotenModel.forward.
            states = model.segment_level_views(states)
            logits, states, _ = model.forward_segment(seg, states)
            states = model.cms_inner_step(logits, seg, states, model.second_order)
            # Predictions from positions s .. end-1; the last one targets the next segment's first token.
            end = min(s + C, L - 1)
            target = tokens[:, s + 1:end + 1]
            ce = F.cross_entropy(logits[:, :end - s].float().flatten(0, 1), target.flatten(), reduction="sum")
            window_loss = window_loss + ce
            segment_loss.append(ce.item() / target.numel())
        (window_loss * (scale / n_pred)).backward()
        total += window_loss.item()
        states = cut(model, states)
        first = last
    return {"loss": total / n_pred, "segment_loss": segment_loss}


def train_step(model: PotenModel, optimizer: torch.optim.Optimizer,
               scheduler: torch.optim.lr_scheduler.LambdaLR, source: TokenSource,
               cfg: config.Train) -> dict:
    """One optimiser step: grad_accum batches through backward_sequences (scale 1/grad_accum),
    clip to CLIP, optimizer and scheduler step, zero grads.

    Returns the mean loss, the per-segment loss, the gradient norm before clipping, the
    learning rates and the gradient norms of the diagnostic parameters (M_0, Wq, the read
    and write projections).
    """
    device = model_device(model)
    optimizer.zero_grad(set_to_none=True)
    results = [backward_sequences(model, source.next_batch(cfg.batch_size).to(device),
                                  cfg.bptt_segments, 1.0 / cfg.grad_accum)
               for _ in range(cfg.grad_accum)]
    diagnostics = diagnostic_grad_norms(model)
    params = [p for group in optimizer.param_groups for p in group["params"]]
    grad_norm = torch.nn.utils.clip_grad_norm_(params, CLIP).item()
    lrs = {group["name"]: group["lr"] for group in optimizer.param_groups}
    optimizer.step()
    scheduler.step()
    n = len(results)
    return {"loss": sum(r["loss"] for r in results) / n,
            "segment_loss": [sum(v) / n for v in zip(*(r["segment_loss"] for r in results))],
            "grad_norm": grad_norm, "lr": lrs, "grad_norms": diagnostics}


def diagnostic_grad_norms(model: PotenModel) -> dict[str, float]:
    """Gradient norm of each DIAGNOSTICS group over all layers (0 where no gradient)."""
    sums = dict.fromkeys(DIAGNOSTICS, 0.0)
    for name, p in model.added_parameters().items():
        for group, suffixes in DIAGNOSTICS.items():
            if name.endswith(suffixes) and p.grad is not None:
                sums[group] += p.grad.float().pow(2).sum().item()
    return {k: math.sqrt(v) for k, v in sums.items()}


# --- Validation ---------------------------------------------------------------------------

def validate(model: PotenModel, tokens: Tensor, C: int, sources: list[str] | None = None) -> dict:
    """Eval forward (no outer graph) on fixed sequences (N, L), one sequence at a time.

    sources: the source of each row (TokenSource.validation_sources), for "loss_by_source".

    Returns the mean loss, the loss per source, the loss per segment index, the relative gap to the segmented
    base, the boundary-token loss, h and sink mass per layer, gate means (the injection
    gate g, the level gates g_l, and eta, theta, alpha of the write), the h keys
        h_keys        {"gain", "score_std"}: {memory layer: the h-key gain s, and the std of
                      the h scores across the queries that see each row (mean over segments)}
    and the state:
        recall        {"before", "after"}: {memory layer: relative recall error of the
                      segment's own (k, v) under M_{t-1} and M_t, mean over segments}
        memory_drift  {memory layer: [||M_t - M_0|| per segment index]}
        level_drift   [per segment index: (L,) ||W_l - W_l0|| of the weights it used, mean
                      over layers]
        level_ratio   {layer: (L,) max_i ||phi_l(n_i)|| / ||x_i|| per segment, mean over segments}
    """
    nll, ref_nll, masses = [], [], []
    with torch.no_grad():
        for i in range(tokens.shape[0]):
            x = tokens[i:i + 1]
            logits, _, mass = model(x)                     # eval path: first order, fresh leaves
            nll.append(token_nll(logits, x))
            ref_nll.append(token_nll(segmented_base_logits(model.base, x, C), x))
            masses.extend(mass)
    nll, ref_nll = torch.cat(nll), torch.cat(ref_nll)     # (N, L - 1)
    starts = range(0, nll.shape[1], C)
    n_segments = math.ceil(tokens.shape[1] / C)
    level_drift = segment_means(masses, "level_drift", n_segments)   # {layer: [S x (L,)]}
    by_source = {}
    for name in dict.fromkeys(sources or []):
        rows = [i for i, s in enumerate(sources) if s == name]
        by_source[name] = nll[rows].mean().item()
    return {"loss": nll.mean().item(), "loss_by_source": by_source,
            "segment_loss": [nll[:, s:s + C].mean().item() for s in starts],
            "gap": relative_gap(nll, ref_nll),
            "boundary": boundary_loss(nll, C),
            "mass": mean_mass(masses, model.memory_layers),
            "gates": {key: layer_means(masses, key) for key in ("g", "level_gates", "eta", "theta", "alpha")},
            "level_ratio": layer_means(masses, "level_ratio"),
            "h_keys": {"gain": layer_means(masses, "h_key_gain"), "score_std": layer_means(masses, "h_score_std")},
            "recall": {key: layer_means(masses, f"recall_{key}") for key in ("before", "after")},
            "memory_drift": segment_means(masses, "memory_drift", n_segments),
            "level_drift": [torch.tensor([v[s] for v in level_drift.values()]).mean(0).tolist()
                            for s in range(n_segments)] if level_drift else []}


# --- Checkpoints --------------------------------------------------------------------------

def added_state_dict(model: PotenModel) -> dict[str, Tensor]:
    """Every added parameter by name, trained or not (for outer.pt)."""
    return {n: p.detach().clone() for n, p in model.added_parameters().items()}


def save_checkpoint(paths: RunPaths, model: PotenModel, optimizer: torch.optim.Optimizer,
                    scheduler: torch.optim.lr_scheduler.LambdaLR, step: int,
                    source: TokenSource, cfg: config.Config) -> None:
    """Write train_state.pt (parameters, optimiser, scheduler, step, RNG states, data
    position, config as a dict) and outer.pt (added parameters only). Write to a temporary
    file first and rename, so an interrupted save never leaves a broken checkpoint."""
    paths.root.mkdir(parents=True, exist_ok=True)
    params = added_state_dict(model)
    rng = {"torch": torch.get_rng_state(), "python": random.getstate(),
           "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
    state = {"params": params, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
             "step": step, "rng": rng, "data": source.state_dict(), "config": dataclasses.asdict(cfg)}
    _atomic_save(state, paths.train_state)
    _atomic_save({"params": params, "config": dataclasses.asdict(cfg), "step": step}, paths.outer)


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_checkpoint(paths: RunPaths, model: PotenModel, optimizer: torch.optim.Optimizer,
                    scheduler: torch.optim.lr_scheduler.LambdaLR, source: TokenSource,
                    cfg: config.Config) -> int:
    """Restore everything save_checkpoint wrote and return the step to continue from.
    Raises ValueError if the saved config differs from cfg."""
    state = torch.load(paths.train_state, map_location="cpu", weights_only=False)
    saved, current = _flatten(state["config"]), _flatten(dataclasses.asdict(cfg))
    changed = sorted(k for k in saved.keys() | current.keys() if saved.get(k) != current.get(k))
    if changed:
        raise ValueError("config differs from the saved run: " + ", ".join(
            f"{k} ({saved.get(k)!r} -> {current.get(k)!r})" for k in changed))
    with torch.no_grad():
        for name, p in model.added_parameters().items():
            p.copy_(state["params"][name])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    source.load_state_dict(state["data"])
    torch.set_rng_state(state["rng"]["torch"])
    random.setstate(state["rng"]["python"])
    if state["rng"]["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["rng"]["cuda"])
    return state["step"]


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        else:
            out[prefix + k] = v
    return out


# --- Memory measurement and the run --------------------------------------------------------

def measure_peak_memory(model: PotenModel, source: TokenSource, cfg: config.Train,
                        Ks: tuple[int, ...] = (1, 2, 4, 8)) -> dict[int, float | None]:
    """Peak CUDA memory (GB) of one backward_sequences call at batch_size 1 for each K, or
    None where it ran out of memory. Parameter gradients are cleared after each K.
    Optimiser state (2 float32 tensors per added parameter) is not included."""
    if not torch.cuda.is_available():
        raise RuntimeError("measure_peak_memory needs CUDA")
    batch = source.next_batch(1).to(model_device(model))
    out = {}
    for K in Ks:
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            backward_sequences(model, batch, K, 1.0)
            out[K] = torch.cuda.max_memory_allocated() / 1e9
        except torch.cuda.OutOfMemoryError:
            out[K] = None
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    return out


def train(cfg: config.Config, run_dir: str | Path, resume: bool = False,
          device: str = "cuda", model: PotenModel | None = None) -> None:
    """The run: build model, source and optimiser; resume if asked; loop train_step up to
    cfg.train.steps, logging every step, validating every eval_every and saving every
    save_every steps, at the end, and on SIGINT/SIGTERM (then exit).

    `model` replaces build_model (tests pass a tiny model). A signal ends the run after the
    current step, which is then saved.
    """
    paths = RunPaths(Path(run_dir))
    if not resume and paths.train_state.exists():
        raise FileExistsError(f"{paths.train_state} exists; pass --resume or use a new run folder")
    paths.root.mkdir(parents=True, exist_ok=True)
    if model is None:
        model = build_model(cfg, device)
    source = build_source(cfg, model.base.config.vocab_size)
    optimizer, scheduler = build_optimizer(model, cfg.train)
    step = load_checkpoint(paths, model, optimizer, scheduler, source, cfg) if resume else 0
    val_tokens = source.validation(cfg.train.val_sequences).to(model_device(model))
    val_sources = source.validation_sources(cfg.train.val_sequences)

    stop = []
    previous = {sig: signal.signal(sig, lambda signum, frame: stop.append(signum))
                for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        cuda = model_device(model).type == "cuda"
        step_tokens = cfg.train.grad_accum * cfg.train.batch_size * cfg.train.seq_len
        while step < cfg.train.steps and not stop:
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            start = time.time()
            record = train_step(model, optimizer, scheduler, source, cfg.train)
            if cuda:
                torch.cuda.synchronize()
            seconds = time.time() - start
            step += 1
            # Peak memory (GB) and throughput of the training step alone, before validation.
            record = {"step": step, "seconds": seconds, "tokens_per_second": step_tokens / seconds,
                      "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else None,
                      **record}
            if step % cfg.train.eval_every == 0 or step == cfg.train.steps:
                record["val"] = validate(model, val_tokens, cfg.segment.C, val_sources)
            with open(paths.log, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            print(f"step {step}: loss {record['loss']:.4f}, grad norm {record['grad_norm']:.3f}, "
                  f"{record['seconds']:.1f} s, {record['tokens_per_second']:.0f} tok/s"
                  + (f", peak {record['peak_memory_gb']:.1f} GB" if cuda else "")
                  + (f", val {record['val']['loss']:.4f}" if "val" in record else ""))
            if step % cfg.train.save_every == 0 or step == cfg.train.steps or stop:
                save_checkpoint(paths, model, optimizer, scheduler, step, source, cfg)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
