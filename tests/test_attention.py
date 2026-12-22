"""Step 4: attention over [sink ; h ; x] on a tiny random Qwen3."""

import math

import pytest
import torch
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Attention,
    Qwen3RotaryEmbedding,
    apply_rotary_pos_emb,
)
from transformers.models.qwen3.modeling_qwen3 import repeat_kv as hf_repeat_kv

from poten.attention import PotenAttention, apply_rope, masked_column_std, repeat_kv
from poten.config import load
from poten.mem_query import visibility_mask, window_ends

T, D, D_K = 8, 64, 8
NEG_INF = float("-inf")


def tiny_config():
    return Qwen3Config(hidden_size=D, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                       intermediate_size=128, num_hidden_layers=2, vocab_size=100,
                       attn_implementation="eager")


@pytest.fixture
def setup():
    torch.manual_seed(0)
    cfg = tiny_config()
    base = Qwen3Attention(cfg, 0).eval()
    x = torch.randn(2, T, D)
    cos, sin = Qwen3RotaryEmbedding(cfg)(x, torch.arange(T)[None].expand(2, -1))
    return base, x, cos, sin


def hf_output(base, x, cos, sin):
    causal = torch.zeros(T, T).masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), NEG_INF)
    return base(x, (cos, sin), causal[None, None])[0]


def poten(base, memory=True, **overrides):
    cfg = load("qwen3_4b", overrides=[f"memory_query.{k}={v}" for k, v in overrides.items()]).memory_query
    return PotenAttention(base, D_K if memory else None, cfg)


def memory_inputs(seed=1):
    g = torch.Generator().manual_seed(seed)
    ends = window_ends(T, 0.25, T)          # windows end at 3 and 7
    return torch.randn(2, len(ends), D_K, generator=g), visibility_mask(ends, T)


# --- Parity with the base -------------------------------------------------------------

@torch.no_grad()
def test_parity_without_extra_rows(setup):
    base, x, cos, sin = setup
    attn = poten(base, memory=False, n_sink=0)
    out, mass = attn(x, cos, sin)
    torch.testing.assert_close(out, hf_output(base, x, cos, sin))
    assert mass["sink"] == 0 and mass["h"] == 0


@torch.no_grad()
def test_parity_with_rows_switched_off(setup):
    base, x, cos, sin = setup
    attn = poten(base)
    attn.b.fill_(NEG_INF)
    attn.b_sink.fill_(NEG_INF)
    attn.Wk_h.normal_()
    attn.h_key_gain.fill_(1.0)
    attn.Wv_h.normal_()                      # nonzero rows still contribute nothing at -inf
    h, visible = memory_inputs()
    out, mass = attn(x, cos, sin, h, visible)
    torch.testing.assert_close(out, hf_output(base, x, cos, sin))
    assert mass["sink"] == 0 and mass["h"] == 0


def test_rope_and_repeat_match_hf(setup):
    _, _, cos, sin = setup
    q, k = torch.randn(2, 4, T, 16), torch.randn(2, 2, T, 16)
    hf_q, hf_k = apply_rotary_pos_emb(q, k, cos, sin)
    torch.testing.assert_close(apply_rope(q, cos, sin), hf_q)
    torch.testing.assert_close(apply_rope(k, cos, sin), hf_k)
    torch.testing.assert_close(repeat_kv(k, 2), hf_repeat_kv(k, 2))


def test_gqa_each_kv_head_serves_its_query_group():
    k = torch.randn(1, 2, 5, 16)
    out = repeat_kv(k, 3)
    for g in range(2):
        for r in range(3):
            torch.testing.assert_close(out[:, g * 3 + r], k[:, g])


# --- Step-0 behaviour -----------------------------------------------------------------

def test_initial_parameters(setup):
    base, *_ = setup
    attn = poten(base)
    for name in ("K_sink", "V_sink", "Wv_h", "h_key_gain"):
        assert getattr(attn, name).abs().sum() == 0, name
        assert getattr(attn, name).dtype == torch.float32, name
    assert attn.Wk_h.abs().sum() > 0 and attn.Wk_h.dtype == torch.float32
    assert attn.b.item() == -5.0 and attn.b_sink.item() == -5.0
    assert attn.K_sink.shape == (2, 2, 16) and attn.Wk_h.shape == (32, D_K)
    names = {n for n, _ in poten(base, memory=False).named_parameters() if not n.startswith("base.")}
    assert names == {"K_sink", "V_sink", "b_sink"}


def test_bias_layout(setup):
    base, *_ = setup
    attn = poten(base)
    _, visible = memory_inputs()
    bias = attn.score_bias(T, 2, visible, "cpu")
    assert bias.shape == (T, 2 + 2 + T) and bias.dtype == torch.float32
    assert (bias[:, :2] == -5).all()                                   # sinks always visible
    assert bias[:, 2].tolist() == [NEG_INF] * 3 + [-5.0] * 5           # h_0 from token 3
    assert bias[:, 3].tolist() == [NEG_INF] * 7 + [-5.0]               # h_1 from token 7
    x_block = bias[:, 4:]
    assert (x_block.tril() == 0).all() and (x_block.triu(1) == NEG_INF).sum() == T * (T - 1) // 2


def test_bias_keeps_small_updates_to_b(setup):
    base, *_ = setup
    attn = poten(base)
    with torch.no_grad():
        attn.b.add_(3e-4)                   # one Adam-sized step: lost in bf16 near 5
    _, visible = memory_inputs()
    bias = attn.score_bias(T, 2, visible, "cpu")
    assert bias[7, 2].item() == attn.b.item() != -5.0


@torch.no_grad()
def test_initial_mass_matches_formula(setup):
    # Zero keys make every sink and h score exactly b, so per row
    # mass = n_rows * e^b / (n_rows * e^b + sum over visible tokens of exp(s_x)).
    base, x, cos, sin = setup
    attn = poten(base)
    h, visible = memory_inputs()
    _, mass = attn(x, cos, sin, h, visible)

    Q, K_x, _ = attn.base_qkv(x, cos, sin)
    s_x = (Q @ repeat_kv(K_x, attn.n_rep).transpose(-1, -2)) * attn.scaling
    s_x = s_x.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), NEG_INF)
    token_sum = s_x.exp().sum(-1)                                          # (B, H, T)
    n_h = visible.sum(-1).float()                                          # visible h rows per token
    e_b = math.exp(-5.0)
    Z = token_sum + (2 + n_h) * e_b
    torch.testing.assert_close(mass["sink"], (2 * e_b / Z).mean())
    torch.testing.assert_close(mass["h"], (n_h * e_b / Z).mean())


# --- Masks and causality ----------------------------------------------------------------

@torch.no_grad()
def test_h_row_reaches_only_tokens_after_its_window(setup):
    base, x, cos, sin = setup
    attn = poten(base)
    attn.Wk_h.normal_()
    attn.h_key_gain.fill_(1.0)
    attn.Wv_h.normal_()
    h, visible = memory_inputs()
    out, _ = attn(x, cos, sin, h, visible)
    for j, end in enumerate([3, 7]):
        h2 = h.clone()
        h2[:, j] += 1.0
        changed = (attn(x, cos, sin, h2, visible)[0] - out).abs().amax(dim=(0, 2)) > 1e-6
        assert changed.tolist() == [i >= end for i in range(T)]


@torch.no_grad()
def test_tokens_are_causal(setup):
    base, x, cos, sin = setup
    attn = poten(base)
    attn.Wk_h.normal_()
    attn.h_key_gain.fill_(1.0)
    attn.Wv_h.normal_()
    attn.K_sink.normal_()
    attn.V_sink.normal_()
    h, visible = memory_inputs()
    out, _ = attn(x, cos, sin, h, visible)
    for j in range(T):
        x2 = x.clone()
        x2[:, j] += 1.0
        changed = (attn(x2, cos, sin, h, visible)[0] - out).abs().amax(dim=(0, 2)) > 1e-6
        assert not changed[:j].any()


# --- h-key soft norm ----------------------------------------------------------------------

def gain_and_gamma(attn, gain=0.7, seed=3):
    """A nonzero gain and a non-trivial frozen k_norm weight gamma (ones in a fresh Qwen3)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        attn.h_key_gain.fill_(gain)
        attn.base.k_norm.weight.copy_(torch.rand(16, generator=g) * 2 + 0.1)
    return attn.base.k_norm.weight.detach()


@torch.no_grad()
def test_h_keys_follow_the_soft_norm(setup):
    base, *_ = setup
    attn = poten(base, h_key_eps=0.5)
    gamma = gain_and_gamma(attn)
    h, _ = memory_inputs()
    x = (h @ attn.Wk_h.T).view(2, 2, 2, 16)                      # (B, n_kept, H_kv, hd)
    expected = 0.7 * gamma * x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 0.5)
    torch.testing.assert_close(attn.h_keys(h), expected)
    K, _ = attn.sink_h_rows(h, 2, torch.float32)
    torch.testing.assert_close(K[:, :, 2:], expected.transpose(1, 2))


@torch.no_grad()
def test_h_keys_are_zero_at_init_whatever_h(setup):
    base, *_ = setup
    attn = poten(base)
    h, _ = memory_inputs()
    assert attn.h_key_gain.item() == 0.0
    assert (attn.h_keys(h * 1e6) == 0).all()                    # every h score is exactly b


@torch.no_grad()
def test_h_keys_bounded_for_large_h_and_linear_near_zero(setup):
    base, *_ = setup
    attn = poten(base)                                          # eps = 1
    gamma = gain_and_gamma(attn)
    h, _ = memory_inputs()
    bound = 0.7 * math.sqrt(16) * gamma.abs().max()
    for scale in (1.0, 1e3, 1e6):
        assert (attn.h_keys(h * scale).norm(dim=-1) <= bound * (1 + 1e-5)).all()
    # Large h: the key saturates at s * gamma * x / rms(x), whatever the scale.
    x = (h @ attn.Wk_h.T).view(2, 2, 2, 16)
    limit = 0.7 * gamma * x / x.pow(2).mean(-1, keepdim=True).sqrt()
    torch.testing.assert_close(attn.h_keys(h * 1e6), limit, rtol=1e-5, atol=1e-6)
    # Near h = 0 the norm is the identity up to 1/sqrt(eps): K_h ~ s * gamma * x / sqrt(eps).
    tiny = h * 1e-4
    x = (tiny @ attn.Wk_h.T).view(2, 2, 2, 16)
    torch.testing.assert_close(attn.h_keys(tiny), 0.7 * gamma * x, rtol=1e-4, atol=0)


def test_h_key_gradient_near_zero_is_bounded(setup):
    base, *_ = setup
    attn = poten(base, h_key_eps=0.25)
    gamma = gain_and_gamma(attn)
    # d K_h / d x at x = 0 is diag(s * gamma / sqrt(eps)); check it through a direction in h.
    h = torch.zeros(1, 1, D_K, requires_grad=True)
    K = attn.h_keys(h).flatten()
    jac = torch.stack([torch.autograd.grad(K[i], h, retain_graph=True)[0].flatten() for i in range(K.numel())])
    expected = (0.7 * gamma / 0.5).repeat(2)[:, None] * attn.Wk_h.detach()
    torch.testing.assert_close(jac, expected)


def test_h_key_gain_starts_learning_first(setup):
    base, x, cos, sin = setup
    attn = poten(base)
    h, visible = memory_inputs()
    with torch.no_grad():
        attn.Wv_h.normal_()                                     # values give the h rows a gradient
    out, _ = attn(x, cos, sin, h, visible)
    out.square().sum().backward()
    assert attn.h_key_gain.grad.abs() > 0                       # s moves first ...
    assert attn.Wk_h.grad.abs().sum() == 0                      # ... Wk_h only once s != 0


@torch.no_grad()
def test_masked_column_std():
    scores = torch.tensor([[1.0, 5.0], [3.0, 7.0], [5.0, 0.0]])  # (T = 3, n = 2)
    visible = torch.tensor([[True, False], [True, True], [True, True]])
    # Column 0: std of {1, 3, 5} = 2; column 1: std of {7, 0} = 7 / sqrt(2).
    torch.testing.assert_close(masked_column_std(scores, visible), torch.tensor((2 + 7 / math.sqrt(2)) / 2))
    one_row = torch.tensor([[True, False], [False, False], [False, False]])
    assert masked_column_std(scores, one_row) == 0              # no column has 2 visible rows


@torch.no_grad()
def test_h_key_stats(setup):
    base, x, cos, sin = setup
    attn = poten(base)
    h, visible = memory_inputs()
    _, mass = attn(x, cos, sin, h, visible)
    assert mass["h_key_gain"] == 0 and mass["h_score_std"] == 0  # every h score is exactly b
    gain_and_gamma(attn)
    _, mass = attn(x, cos, sin, h, visible)
    Q, _, _ = attn.base_qkv(x, cos, sin)
    K_h = attn.h_keys(h).transpose(1, 2)
    scores = Q @ repeat_kv(K_h, attn.n_rep).transpose(-1, -2) * attn.scaling
    torch.testing.assert_close(mass["h_score_std"], masked_column_std(scores, visible))
    assert mass["h_key_gain"].item() == pytest.approx(0.7) and mass["h_score_std"] > 0
    _, plain = poten(base, memory=False)(x, cos, sin)
    assert "h_key_gain" not in plain and "h_score_std" not in plain


# --- Training and precision ------------------------------------------------------------

def test_gradients_reach_added_parameters(setup):
    base, x, cos, sin = setup
    attn = poten(base)
    h, visible = memory_inputs()
    out, _ = attn(x, cos, sin, h, visible)
    out.square().sum().backward()
    for name in ("K_sink", "V_sink", "b_sink", "h_key_gain", "Wv_h", "b"):
        grad = getattr(attn, name).grad
        assert grad is not None and grad.abs().sum() > 0, name


@torch.no_grad()
def test_bf16_base_keeps_float32_parameters(setup):
    base, x, cos, sin = setup
    base = base.to(torch.bfloat16)
    attn = poten(base)
    h, visible = memory_inputs()
    out, mass = attn(x.bfloat16(), cos.bfloat16(), sin.bfloat16(), h, visible)
    assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()
    assert attn.b.dtype == attn.K_sink.dtype == attn.Wk_h.dtype == torch.float32
    assert mass["h"].dtype == torch.float32


# --- Errors ------------------------------------------------------------------------------

def test_rejects_sliding_window(setup):
    base, *_ = setup
    base.sliding_window = 4
    with pytest.raises(ValueError):
        poten(base)


def test_h_required_exactly_in_memory_layers(setup):
    base, x, cos, sin = setup
    h, visible = memory_inputs()
    with pytest.raises(ValueError):
        poten(base)(x, cos, sin)
    with pytest.raises(ValueError):
        poten(base, memory=False)(x, cos, sin, h, visible)
