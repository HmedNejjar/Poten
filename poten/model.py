"""The frozen Qwen3 with Poten layers, run one segment at a time.

    for each segment t (T <= C tokens):
        x = embed_tokens(tokens_t)
        cos, sin = rotary_emb(x, positions 0 .. T-1)       positions restart each segment
        for each layer l:  x, state_l, mass_l = layer_l(x, state_l, cos, sin)
        logits_t = lm_head(norm(x))

`transformers` is used only to load the base model.
"""

from dataclasses import replace

import torch
from torch import Tensor, nn
from transformers import AutoModelForCausalLM
from . import config
from .block import LayerState, PotenLayer
from .cms import CMSState, inner_loss
from .memory import MemoryState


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
        self.second_order = cfg.cms.second_order
        
        n_layers = base_lm.config.num_hidden_layers
        self.memory_layers = memory_layer_ids(n_layers, cfg.memory.layers)
        d = base_lm.config.hidden_size
        self.layers = nn.ModuleList(PotenLayer(base_lm.model.layers[i], d, cfg, has_memory=i in self.memory_layers) for i in range(n_layers))

    @classmethod
    def from_pretrained(cls, cfg: config.Config, device="cpu") -> "PotenModel":
        """Load cfg.model.name in cfg.model.dtype; added parameters stay float32 and are
        initialised from train.seed (seeded after the base is loaded, just before they are built)."""
        if cfg.model.name is None or cfg.model.dtype is None:
            raise ValueError("model.name and model.dtype must be set")
        
        base = AutoModelForCausalLM.from_pretrained(cfg.model.name, torch_dtype=getattr(torch, cfg.model.dtype), attn_implementation="eager")
        base = base.to(device).eval()
        torch.manual_seed(cfg.train.seed)
        return cls(base, cfg).to(device)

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

    def cms_inner_step(self, logits: Tensor, tokens: Tensor, states: list[LayerState],
                       create_graph: bool) -> list[LayerState]:
        """The CMS inner step after one segment, for every layer at once.

        L_s = inner_loss(logits, tokens); one autograd.grad gives grad_{W_l} L_s for every
        layer's level weights; each layer's cms.inner_update accumulates and updates.
        create_graph=True keeps the graph (second order); False detaches the gradients.
        Returns the states unchanged when there are no levels, inner_lr = 0 or T = 1.
        """
        cms = self.layers[0].cms
        if not states[0].cms.levels or cms.inner_lr == 0:
            return states
        loss = inner_loss(logits, tokens)
        if loss is None:
            return states

        # 1. One backward for every layer's level weights. retain_graph: the outer loss still
        #    needs this segment's graph in training (in eval the caller detaches afterwards).
        weights = [W for st in states for params in st.cms.levels for W in params]
        grads = torch.autograd.grad(loss, weights, create_graph=create_graph, retain_graph=True)

        # 2. Split the flat gradients back into (layer, level, matrix) and update each layer.
        new_states, i = [], 0
        for layer, st in zip(self.layers, states):
            per_level = []
            for params in st.cms.levels:
                per_level.append(tuple(grads[i:i + len(params)]))
                i += len(params)
            new_states.append(LayerState(st.memory, layer.cms.inner_update(st.cms, tuple(per_level))))
        return new_states

    @staticmethod
    def segment_level_views(states: list[LayerState]) -> list[LayerState]:
        """Training only: alias every level weight as a new graph node for this segment.

        The inner gradient is then taken w.r.t. this segment's use of the weights only. Without
        it, a weight shared with earlier segments would also pass gradient back through them
        (into M_{s-1}, which they wrote), unlike eval, and at a cost growing with s.
        The outer gradient still flows through the alias to the initial weights.
        """
        return [replace(st, cms=replace(st.cms, levels=tuple(tuple(W.view_as(W) for W in params) for params in st.cms.levels))) for st in states]

    @staticmethod
    def fresh_level_leaves(states: list[LayerState]) -> list[LayerState]:
        """Eval only: detach every layer's level weights into new leaves that require grad,
        so the inner gradient can be taken without a graph back to the initial weights."""
        return [replace(st, cms=replace(st.cms, levels=tuple(tuple(W.detach().requires_grad_() for W in params) for params in st.cms.levels))) for st in states]

    @staticmethod
    def detach_states(states: list[LayerState]) -> list[LayerState]:
        """Eval only: detach all state (M, level weights, G_l) so no graph grows across segments."""
        def detach(group):
            return None if group is None else tuple(tuple(t.detach() for t in params) for params in group)

        out = []
        for st in states:
            memory = None
            if st.memory is not None:
                memory = MemoryState(tuple(t.detach() for t in st.memory.M_params), tuple(t.detach() for t in st.memory.U))
            ratio = None if st.cms.ratio is None else tuple(r.detach() for r in st.cms.ratio)
            out.append(LayerState(memory, CMSState(detach(st.cms.levels), detach(st.cms.grad_sum), st.cms.segment, ratio)))
        return out

    def forward(self, tokens: Tensor, states: list[LayerState] | None = None) -> tuple[Tensor, list[LayerState], list[list[dict]]]:
        """tokens (B, L) -> logits (B, L, vocab), final states, and mass per segment per layer."""
        
        # Initialize states if not provided.
        if states is None:
            states = self.init_state(tokens.shape[0])
            
        # Eval (autograd off): first order, fresh leaves per segment, state detached after it.
        training = torch.is_grad_enabled()
        create_graph = training and self.second_order

        logits, masses = [], [] # logits and masses for each segment
        # Process each segment of C tokens, then take the CMS inner step on its own targets.
        for start in range(0, tokens.shape[1], self.C):
            seg = tokens[:, start:start + self.C]
            if training:
                states = self.segment_level_views(states)
                seg_logits, states, mass = self.forward_segment(seg, states)
                states = self.cms_inner_step(seg_logits, seg, states, create_graph)
            else:
                states = self.fresh_level_leaves(states)
                with torch.enable_grad():
                    seg_logits, states, mass = self.forward_segment(seg, states)
                    states = self.cms_inner_step(seg_logits, seg, states, create_graph=False)
                states = self.detach_states(states)
                seg_logits = seg_logits.detach()
            logits.append(seg_logits)
            masses.append(mass)
        return (torch.cat(logits, dim=1), states, masses)


@torch.no_grad()
def segmented_base_logits(base_lm: nn.Module, tokens: Tensor, C: int) -> Tensor:
    """The step-0 reference: the unmodified base run on each segment of C tokens on its own."""
    return torch.cat([base_lm(tokens[:, s:s + C]).logits for s in range(0, tokens.shape[1], C)], dim=1)