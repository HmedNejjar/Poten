"""Step 3: MemQuery - windows, weighted pooling and the causal h-row mask."""

import math

import pytest
import torch

from poten.config import load
from poten.mem_query import MemoryQuery, n_windows, pool_windows, visibility_mask, window_ends

DT = torch.float64


def window_slices(ends):
    starts = [0] + [e + 1 for e in ends[:-1]]
    return list(zip(starts, ends))


def build(C=8, rho=0.25, pool="weighted", d=6, d_k=4):
    cfg = load("qwen3_4b", overrides=[f"segment.C={C}", f"segment.rho={rho}", f"memory_query.pool={pool}"])
    return MemoryQuery(d, d_k, cfg.segment, cfg.memory_query)


# --- Windows ----------------------------------------------------------------------------

@pytest.mark.parametrize("C, rho, expected", [
    (256, 0.25, 64), (256, 1 / 16, 16), (256, 1.0, 256), (256, 0.5, 128),
    (8, 0.25, 2), (10, 0.3, 3), (100, 0.07, 7), (5, 0.01, 1),
])
def test_n_windows(C, rho, expected):
    assert n_windows(C, rho) == expected


@pytest.mark.parametrize("C, rho", [(8, 0.25), (10, 0.3), (10, 0.35), (7, 0.5), (256, 0.25), (256, 1 / 16), (100, 0.07)])
def test_full_segment_windows(C, rho):
    ends = window_ends(C, rho, C).tolist()
    assert len(ends) == n_windows(C, rho)
    assert ends[-1] == C - 1
    sizes = [e - s + 1 for s, e in window_slices(ends)]
    assert min(sizes) >= 1 and max(sizes) - min(sizes) <= 1
    assert ends == [math.ceil((j + 1) * C / len(ends)) - 1 for j in range(len(ends))]


def test_hand_values():
    assert window_ends(8, 0.25, 8).tolist() == [3, 7]
    assert window_ends(10, 0.3, 10).tolist() == [3, 6, 9]


@pytest.mark.parametrize("T, expected", [(8, [3, 7]), (5, [3, 4]), (4, [3]), (3, [2]), (1, [0])])
def test_short_segment_drops_and_clips(T, expected):
    assert window_ends(8, 0.25, T).tolist() == expected


def test_short_segment_keeps_full_segment_edges():
    full = window_ends(256, 0.25, 256).tolist()
    short = window_ends(256, 0.25, 10).tolist()
    assert short == [3, 7, 9]
    assert short[:-1] == full[:len(short) - 1]  # same edges, so the wait is the same in every segment


# --- Mask -------------------------------------------------------------------------------

def test_mask_hand_check():
    visible = visibility_mask(window_ends(8, 0.25, 8), 8)
    assert visible.shape == (8, 2) and visible.dtype == torch.bool
    assert visible[:, 0].tolist() == [False] * 3 + [True] * 5
    assert visible[:, 1].tolist() == [False] * 7 + [True]


def test_mask_rho_one_is_lower_triangular():
    T = 12
    ends = window_ends(T, 1.0, T)
    assert ends.tolist() == list(range(T))
    visible = visibility_mask(ends, T)
    assert torch.equal(visible, torch.ones(T, T, dtype=torch.bool).tril())


@pytest.mark.parametrize("C, rho, T", [(8, 0.25, 8), (10, 0.3, 10), (16, 0.25, 11)])
def test_no_token_sees_a_window_closing_after_it(C, rho, T):
    ends = window_ends(C, rho, T)
    visible = visibility_mask(ends, T)
    for i in range(T):
        for j, e in enumerate(ends.tolist()):
            assert visible[i, j].item() == (i >= e)


# --- Pooling ----------------------------------------------------------------------------

def test_pooling_matches_window_loop():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(3, 10, 5, generator=g, dtype=DT)
    scores = torch.randn(3, 10, generator=g, dtype=DT)
    ends = window_ends(10, 0.3, 10)
    xbar = pool_windows(x, scores, ends)
    assert xbar.shape == (3, 3, 5)
    for j, (s, e) in enumerate(window_slices(ends.tolist())):
        weights = torch.exp(scores[:, s:e + 1])
        weights = weights / weights.sum(-1, keepdim=True)
        torch.testing.assert_close(xbar[:, j], (weights[..., None] * x[:, s:e + 1]).sum(1))


@pytest.mark.parametrize("T", [10, 6, 1])
def test_pooling_gradients_match_window_loop(T):
    # Full and short segments: the masked softmax passes the same gradient to x and the scores.
    def pooled(fn):
        g = torch.Generator().manual_seed(1)
        x = torch.randn(2, T, 5, generator=g, dtype=DT, requires_grad=True)
        scores = torch.randn(2, T, generator=g, dtype=DT, requires_grad=True)
        out = fn(x, scores, window_ends(10, 0.3, T))
        return torch.autograd.grad((out ** 2).sum(), (x, scores))

    def loop(x, scores, ends):
        return torch.stack([(scores[:, s:e + 1].softmax(-1)[..., None] * x[:, s:e + 1]).sum(1)
                            for s, e in window_slices(ends.tolist())], dim=1)

    for a, b in zip(pooled(pool_windows), pooled(loop)):
        torch.testing.assert_close(a, b)


def test_zero_scores_give_window_mean():
    x = torch.randn(2, 8, 4, dtype=DT)
    xbar = pool_windows(x, torch.zeros(2, 8, dtype=DT), window_ends(8, 0.25, 8))
    torch.testing.assert_close(xbar[:, 0], x[:, :4].mean(1))
    torch.testing.assert_close(xbar[:, 1], x[:, 4:].mean(1))


# --- Module ------------------------------------------------------------------------------

def test_module_shapes_and_init():
    cfg = load("qwen3_4b")
    module = MemoryQuery(2560, cfg.memory.d_k, cfg.segment, cfg.memory_query)
    assert module.w_s.abs().sum() == 0
    assert module.Wq.shape == (256, 2560) and module.Wq.dtype == torch.float32
    assert abs(module.Wq.std().item() - 1 / math.sqrt(2560)) < 0.001
    q, visible = module(torch.randn(2, 256, 2560, dtype=torch.bfloat16))
    assert q.shape == (2, 64, 256) and q.dtype == torch.float32
    assert visible.shape == (256, 64)


def test_short_segment_through_module():
    module = build(C=8, rho=0.25)
    q, visible = module(torch.randn(2, 5, 6))
    assert q.shape == (2, 2, 4) and visible.shape == (5, 2)
    assert visible[:, 1].tolist() == [False] * 4 + [True]  # clipped window closes at the last token


def test_initial_weighted_equals_mean_pool():
    weighted, mean = build(pool="weighted"), build(pool="mean")
    mean.load_state_dict(weighted.state_dict())
    x = torch.randn(2, 8, 6)
    torch.testing.assert_close(weighted(x)[0], mean(x)[0])  # w_s = 0 starts as the window mean


def test_mean_pool_ignores_w_s():
    module = build(pool="mean")
    x = torch.randn(2, 8, 6)
    before = module(x)[0]
    with torch.no_grad():
        module.w_s.normal_()
    torch.testing.assert_close(module(x)[0], before)


def test_perturbing_a_token_changes_only_its_window():
    module = build(C=8, rho=0.25)
    with torch.no_grad():
        module.w_s.normal_()
    x = torch.randn(1, 8, 6)
    q, visible = module(x)
    for i in range(8):
        x2 = x.clone()
        x2[0, i] += 1.0
        changed = (module(x2)[0] - q).abs().amax(dim=(0, 2)) > 0   # which query rows changed
        assert changed.tolist() == [i <= 3, i >= 4]
        # Every token that may see a changed row comes at or after the perturbed token.
        for j in torch.nonzero(changed).flatten().tolist():
            assert (torch.nonzero(visible[:, j]).flatten() >= i).all()


def test_gradients_reach_w_s_and_Wq():
    module = build()
    module(torch.randn(2, 8, 6))[0].square().sum().backward()
    assert module.w_s.grad.abs().sum() > 0 and module.Wq.grad.abs().sum() > 0


def test_rejects_segment_longer_than_C():
    with pytest.raises(ValueError):
        build(C=8)(torch.randn(1, 9, 6))


def test_rejects_missing_rho():
    cfg = load("qwen3_4b", overrides=["segment.rho=null"])
    with pytest.raises(ValueError):
        MemoryQuery(6, 4, cfg.segment, cfg.memory_query)
