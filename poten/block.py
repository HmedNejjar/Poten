"""One wrapped Qwen3 decoder layer: memory query, attention over [sink ; h ; x], write, MLP.

Memory layer, one segment (step 5; CMS replaces the MLP in step 6):

    x~      = input_layernorm(x)                        frozen
    q, vis  = query(x~)                                 x if memory_query.pool_input = raw
    h       = memory.query(M_{t-1}, q)                  read before the write
    o, mass = attn(x~, cos, sin, h, vis)
    a       = x + o
    a~      = post_attention_layernorm(a)               frozen
    k, v    = a~ Wk_w^T, a~ Wv_w^T                      (B, T, d_k)
    eta, theta, alpha = gates(a~)
    M_t     = write(M_{t-1}, k, v, eta, theta, alpha, chunk_size)
    out     = a + mlp(a~)                               frozen

A layer without memory skips the query, h and the write: o, mass = attn(x~, cos, sin).
State is passed in and returned, never stored in the module.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from . import config
from .attention import PotenAttention
from .gates import WriteGates
from .mem_query import MemoryQuery
from .memory import MemoryState, build_memory, write


@dataclass
class LayerState:
    """One layer's per-sequence state. `memory` is None in layers without memory."""
    memory: MemoryState | None


class PotenLayer(nn.Module):
    def __init__(self, base_layer: nn.Module, d: int, cfg: config.Config, has_memory: bool):
        super().__init__()
        self.base = base_layer          # the frozen Qwen3DecoderLayer: norms, self_attn, mlp
        self.has_memory = has_memory
        d_k = cfg.memory.d_k if has_memory else None
        self.attn = PotenAttention(base_layer.self_attn, d_k, cfg.memory_query)
        if has_memory:
            if d_k is None:
                raise ValueError("memory.d_k must be set")
            self.pool_input = cfg.memory_query.pool_input
            self.chunk_size = cfg.memory.chunk_size
            self.query = MemoryQuery(d, d_k, cfg.segment, cfg.memory_query)
            self.memory = build_memory(cfg.memory)
            self.gates = WriteGates(d, cfg.memory.gates)
            # Write projections, d -> d_k, read the normed attention output a~.
            self.Wk_w = nn.Parameter(torch.randn(d_k, d, dtype=torch.float32) / math.sqrt(d))
            self.Wv_w = nn.Parameter(torch.randn(d_k, d, dtype=torch.float32) / math.sqrt(d))

    def init_state(self, batch: int) -> LayerState:
        return LayerState(self.memory.init_state(batch) if self.has_memory else None)

    def forward(self, x: Tensor, state: LayerState, cos: Tensor, sin: Tensor
                ) -> tuple[Tensor, LayerState, dict]:
        """x: (B, T, d) in the base dtype -> out (B, T, d), the new state, and the attention mass.
        """
        base = self.base
        # 1. Pre-norm the input.
        x_norm = base.input_layernorm(x)

        if self.has_memory:
            pooled = x_norm if self.pool_input == "normed" else x
            q, visible = self.query(pooled)                       # extract query and visibility
            h = self.memory.query(state.memory, q)                # read M_{t-1}, before the write
            # 2. Attention over [sink ; h ; x].
            o, mass = self.attn(x_norm, cos, sin, h, visible)
        else:
            # 2. Plain attention, no memory context.
            o, mass = self.attn(x_norm, cos, sin)
        # 3. Residual + post-norm.
        attn = x + o
        attn_norm = base.post_attention_layernorm(attn)

        memory = None
        if self.has_memory:
            # 4. Write the new segment into M_t (float32).
            attn32 = attn_norm.float()
            k, v = attn32 @ self.Wk_w.T, attn32 @ self.Wv_w.T          # (B, T, d_k)
            eta, theta, alpha = self.gates(attn32)
            memory = write(state.memory, k, v, eta, theta, alpha, self.chunk_size)

        # 5. Final residual with the (frozen) MLP.
        out = attn + base.mlp(attn_norm)
        return (out, LayerState(memory), mass)