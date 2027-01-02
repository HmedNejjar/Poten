"""One wrapped Qwen3 decoder layer: memory query, attention over [sink ; h ; x], write, MLP.

Memory layer, one segment:

    x~      = input_layernorm(x)                        frozen
    q, vis  = query(x~)                                 x if memory_query.pool_input = raw
    h       = memory.query(M_{t-1}, q)                  read before the write
    o, mass = attn(x~, cos, sin, h, vis)
    a       = x + o
    a~      = post_attention_layernorm(a)               frozen
    k, v    = a~ Wk_w^T, a~ Wv_w^T                      (B, T, d_k)
    eta, theta, alpha = gates(a~)
    M_t     = write(M_{t-1}, k, v, eta, theta, alpha, chunk_size)
    d       = discrepancy(a, input_layernorm(a), Wq, M_{t-1})   causal prefix, pre-write memory
    g       = gate(a~, rms_normalize(d))
    z       = a + g * d                                 cast to the base dtype
    n       = post_attention_layernorm(z)               frozen
    out     = a + CMS(n, mlp(n))                        mlp frozen; CMS levels per sequence;
                                                        CMS also updates S_l from x (cms.py)

A layer without memory skips the query, h, the write and d: o, mass = attn(x~, cos, sin),
z = a, so n = a~.
State is passed in and returned, never stored in the module.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from . import config
from .attention import PotenAttention
from .cms import CMS, CMSState, Discrepancy, rms_normalize
from .gates import WriteGates
from .mem_query import MemoryQuery
from .memory import MemoryState, build_memory, compiled_write, write


@dataclass
class LayerState:
    """One layer's per-sequence state. `memory` is None in layers without memory."""
    memory: MemoryState | None
    cms: CMSState


class PotenLayer(nn.Module):
    def __init__(self, base_layer: nn.Module, d: int, cfg: config.Config, has_memory: bool):
        super().__init__()
        self.base = base_layer          # the frozen Qwen3DecoderLayer: norms, self_attn, mlp
        self.has_memory = has_memory
        d_k = cfg.memory.d_k if has_memory else None
        self.attn = PotenAttention(base_layer.self_attn, d_k, cfg.memory_query)
        self.cms = CMS(d, cfg.cms)
        if has_memory:
            if d_k is None:
                raise ValueError("memory.d_k must be set")
            self.pool_input = cfg.memory_query.pool_input
            self.chunk_size = cfg.memory.chunk_size
            # memory.compile: torch.compile the write (CUDA only; the evals turn it on).
            self.write = compiled_write() if cfg.memory.compile and torch.cuda.is_available() else write
            self.query = MemoryQuery(d, d_k, cfg.segment, cfg.memory_query)
            self.memory = build_memory(cfg.memory)
            self.gates = WriteGates(d, cfg.memory.gates)
            # Write projections, d -> d_k, read the normed attention output a~.
            self.Wk_w = nn.Parameter(torch.randn(d_k, d, dtype=torch.float32) / math.sqrt(d))
            self.Wv_w = nn.Parameter(torch.randn(d_k, d, dtype=torch.float32) / math.sqrt(d))
            self.discrepancy = Discrepancy(d, d_k, cfg.discrepancy)

    def init_state(self, batch: int) -> LayerState:
        memory = self.memory.init_state(batch) if self.has_memory else None
        return LayerState(memory, self.cms.init_state(batch))

    @torch.no_grad()
    def memory_stats(self, before: MemoryState, after: MemoryState, k: Tensor, v: Tensor
                     ) -> dict[str, Tensor]:
        """Write diagnostics for one segment, on its own keys k and values v (B, T, d_k):

            recall_before = sum ||M_{t-1}(k_i) - v_i||^2 / sum ||v_i||^2    (1 while M = M_0)
            recall_after  = sum ||M_t(k_i) - v_i||^2 / sum ||v_i||^2
            memory_drift  = mean over the batch of ||M_t - M_0||, over all of M's weights
        """
        v_sq = v.pow(2).sum()
        recall = [(self.memory.query(s, k) - v).pow(2).sum() / v_sq for s in (before, after)]
        drift_sq = sum((p - p0).pow(2).flatten(1).sum(1)
                       for p, p0 in zip(after.M_params, self.memory.initial()))
        return {"recall_before": recall[0], "recall_after": recall[1],
                "memory_drift": drift_sq.sqrt().mean()}

    def forward(self, x: Tensor, state: LayerState, cos: Tensor, sin: Tensor, stats: bool = True
                ) -> tuple[Tensor, LayerState, dict]:
        """x: (B, T, d) in the base dtype -> out (B, T, d), the new state, and per-layer stats.

        Stats (all detached): "sink", "h" attention mass; "h_key_gain", "h_score_std" (memory
        layers, see PotenAttention.forward); "eta", "theta", "alpha" write-gate
        means, "g" injection-gate mean, "recall_before", "recall_after", "memory_drift"
        (memory layers, see memory_stats); "level_gates", "level_drift" and "level_ratio" (L,)
        when CMS has levels. stats=False computes none of them and returns an empty dict.
        """
        base = self.base
        # 1. Pre-norm the input.
        x_norm = base.input_layernorm(x)

        if self.has_memory:
            pooled = x_norm if self.pool_input == "normed" else x
            q, visible = self.query(pooled)                       # extract query and visibility
            h = self.memory.query(state.memory, q)                # read M_{t-1}, before the write
            # 2. Attention over [sink ; h ; x].
            o, mass = self.attn(x_norm, cos, sin, h, visible, stats=stats)
        else:
            # 2. Plain attention, no memory context.
            o, mass = self.attn(x_norm, cos, sin, stats=stats)
        # 3. Residual + post-norm.
        attn = x + o
        attn_norm = base.post_attention_layernorm(attn)

        memory = None
        if self.has_memory:
            # 4. Write the new segment into M_t (float32).
            attn32 = attn_norm.float()
            k, v = attn32 @ self.Wk_w.T, attn32 @ self.Wv_w.T          # (B, T, d_k)
            eta, theta, alpha = self.gates(attn32)
            memory = self.write(state.memory, k, v, eta, theta, alpha, self.chunk_size)
            if stats:
                mass.update(eta=eta.mean().detach(), theta=theta.mean().detach(), alpha=alpha.mean().detach())
                mass.update(self.memory_stats(state.memory, memory, k, v))

            # 5. Discrepancy from M_{t-1} (pre-write), injected into this segment.
            d = self.discrepancy(attn.float(), base.input_layernorm(attn).float(),
                                 self.query.Wq, self.memory, state.memory)
            g = self.discrepancy.gate(attn32, rms_normalize(d))
            if stats:
                mass["g"] = g.mean().detach()
            z = (attn.float() + g * d).to(attn.dtype)
            z_norm = base.post_attention_layernorm(z)
        else:
            z_norm = attn_norm

        # 6. CMS: the frozen MLP plus the gated adaptive levels.
        cms_out, cms_state = self.cms(z_norm, base.mlp(z_norm), state.cms, x, stats=mass if stats else None)
        out = attn + cms_out.to(attn.dtype)
        return (out, LayerState(memory, cms_state), mass)