"""The frozen Qwen3 with Poten layers, run one segment at a time.

    for each segment t (T <= C tokens):
        x = embed_tokens(tokens_t)
        cos, sin = rotary_emb(x, positions 0 .. T-1)       positions restart each segment
        for each layer l:  x, state_l, mass_l = layer_l(x, state_l, cos, sin)
        logits_t = lm_head(norm(x))

`transformers` is used only to load the base model.
"""

import torch
from torch import Tensor, nn
from transformers import AutoModelForCausalLM
from . import config
from .block import LayerState, PotenLayer


def memory_layer_ids(n_layers: int, layers: config.Layers) -> list[int]:
    """0-indexed layers with memory: start, start + every, ... (3, 7, ..., 35 for Qwen3-4B)."""
    return list(range(layers.start, n_layers, layers.every))


class PotenModel(nn.Module):
    def __init__(self, base_lm: nn.Module, cfg: config.Config):
        """base_lm: a Qwen3ForCausalLM. Its parameters are frozen here."""
        super().__init__()
        
        if cfg.segment.C >= base_lm.config.max_position_embeddings:
            raise ValueError("segment.C must stay below max_position_embeddings")
        
        base_lm.requires_grad_(False)   # freeze the base model
        
        self.base = base_lm
        self.C = cfg.segment.C
        
        n_layers = base_lm.config.num_hidden_layers
        self.memory_layers = memory_layer_ids(n_layers, cfg.memory.layers)
        d = base_lm.config.hidden_size
        self.layers = nn.ModuleList(PotenLayer(base_lm.model.layers[i], d, cfg, has_memory=i in self.memory_layers) for i in range(n_layers))

    @classmethod
    def from_pretrained(cls, cfg: config.Config, device="cpu") -> "PotenModel":
        """Load cfg.model.name in cfg.model.dtype; added parameters stay float32."""
        if cfg.model.name is None or cfg.model.dtype is None:
            raise ValueError("model.name and model.dtype must be set")
        
        base = AutoModelForCausalLM.from_pretrained(cfg.model.name, torch_dtype=getattr(torch, cfg.model.dtype), attn_implementation="eager")
        return cls(base.to(device).eval(), cfg).to(device)

    def added_parameters(self) -> dict[str, nn.Parameter]:
        """Every trainable (added) parameter, by name."""
        return {n: p for n, p in self.named_parameters() if p.requires_grad}

    def init_state(self, batch: int) -> list[LayerState]:
        return [layer.init_state(batch) for layer in self.layers]

    def forward_segment(self, tokens: Tensor, states: list[LayerState]) -> tuple[Tensor, list[LayerState], list[dict]]:
        """One segment, tokens (B, T) with T <= C -> logits (B, T, vocab), new states, mass per layer.
        """
        inner = self.base.model
        B, T = tokens.shape
        if T > self.C:
            raise ValueError(f"segment has {T} tokens, more than C = {self.C}")
        
        # 1. Embed the segment's tokens.
        x = inner.embed_tokens(tokens)
        
        # 2. Rotary embeddings; positions restart from 0 each segment.
        positions = torch.arange(T, device=tokens.device)[None].expand(B, -1)
        cos, sin = inner.rotary_emb(x, positions)

        # 3. Run each Poten layer, threading the hidden state and memory state.
        new_states, masses = [], []
        for layer, state in zip(self.layers, states):
            x, state, mass = layer(x, state, cos, sin)
            new_states.append(state)
            masses.append(mass)
            
        # 4. Final norm and projection to logits.
        return self.base.lm_head(inner.norm(x)), new_states, masses

    def forward(self, tokens: Tensor, states: list[LayerState] | None = None) -> tuple[Tensor, list[LayerState], list[list[dict]]]:
        """tokens (B, L) -> logits (B, L, vocab), final states, and mass per segment per layer."""
        
        # Initialize states if not provided.
        if states is None:
            states = self.init_state(tokens.shape[0])
            
        logits, masses = [], [] # logits and masses for each segment
        # Process each segment of C tokens.
        for start in range(0, tokens.shape[1], self.C):
            seg_logits, states, mass = self.forward_segment(tokens[:, start:start + self.C], states)
            logits.append(seg_logits)
            masses.append(mass)
        return (torch.cat(logits, dim=1), states, masses)


@torch.no_grad()
def segmented_base_logits(base_lm: nn.Module, tokens: Tensor, C: int) -> Tensor:
    """The step-0 reference: the unmodified base run on each segment of C tokens on its own."""
    return torch.cat([base_lm(tokens[:, s:s + C]).logits for s in range(0, tokens.shape[1], C)], dim=1)