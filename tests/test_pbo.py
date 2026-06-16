"""Tests for validation/pbo.py -- Probability of Backtest Overfitting via CSCV.

PBO (Bailey, Borwein, Lopez de Prado, Zhu 2014) measures how often the
configuration that looks BEST in-sample fails to persist out-of-sample. These
tests pin down the two qualitative regimes the metric must distinguish:

  (a) pure-noise configs  -> the IS-best wins by luck and does NOT persist OOS
                             -> PBO should be HIGH (> 0.5);
  (b) one genuinely dominant config -> consistently top IS and OOS
                             -> PBO should be LOW (< 0.5);

plus bounds, the combinatorial count, and determinism.

Hermetic: synthetic matrices only, fixed numpy seed -- no network, no disk.
"""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import pytest

from validation.pbo import pbo, sharpe


# ── synthetic data builders ─────────────────────────────────────────────────────

_T = 256          # time observations (rows)
_N = 20           # candidate configs (columns)
_N_GROUPS = 10    # CSCV groups (even). Small for fast tests (C(10,5)=252);
                  # the production pbo() default is 16 (C(16,8)=12870).
_SEED = 12345


def _noise_matrix(T: int = _T, N: int = _N, seed: int = _SEED) -> np.ndarray:
    """N independent pure-noise return streams (no genuine edge).

    Used for bounds / count / determinism checks. NOTE: fully independent noise
    has an *expected* PBO of ~0.5 (the IS-best is equally likely to land anywhere
    OOS), so it is a coin-flip and not a reliable HIGH-PBO fixture -- for that see
    :func:`_overfit_matrix`, which encodes an actual reversion mechanism.
    """
    rng = np.random.default_rng(seed)
    return rng.standard_normal((T, N))


def _overfit_matrix(T: int = _T, N: int = _N, seed: int = _SEED) -> np.ndarray:
    """The textbook OVERFIT regime: apparent IS edge that REVERTS out-of-sample.

    Each config gets a strong drift in the first half of the sample and the
    OPPOSITE drift in the second half (sign alternating by column). Whichever
    config looks best over an in-sample collection of groups therefore tends to
    look *worst* over the complementary out-of-sample groups -- exactly the
    selection-overfitting CSCV is built to catch. PBO must come out HIGH (> 0.5).
    """
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((T, N)) * 0.3
    half = T // 2
    for j in range(N):
        sign = 1.0 if (j % 2 == 0) else -1.0
        M[:half, j] += sign * 0.8
        M[half:, j] -= sign * 0.8
    return M


def _dominant_matrix(T: int = _T, N: int = _N, seed: int = _SEED) -> np.ndarray:
    """N noise configs plus ONE genuinely dominant config (column 0).

    Column 0 carries a strong positive drift with small noise, giving it a high
    Sharpe over ANY sub-sample. It is therefore the IS-best AND the OOS-best on
    essentially every split, so the selection does NOT overfit: low PBO.
    """
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((T, N)) * 0.5
    # Strong, persistent edge: large drift relative to its own noise -> high
    # Sharpe in every region.
    M[:, 0] = 2.0 + rng.standard_normal(T) * 0.1
    return M


# ── (a) overfit / pure noise -> PBO HIGH ────────────────────────────────────────

def test_overfit_matrix_has_high_pbo():
    M = _overfit_matrix()
    result = pbo(M, n_groups=_N_GROUPS)
    assert result["pbo"] > 0.5, (
        f"IS edge that reverts OOS should overfit (PBO > 0.5); "
        f"got {result['pbo']:.3f}"
    )


# ── (b) genuine edge -> PBO LOW ─────────────────────────────────────────────────

def test_dominant_config_has_low_pbo():
    M = _dominant_matrix()
    result = pbo(M, n_groups=_N_GROUPS)
    assert result["pbo"] < 0.5, (
        f"a genuinely dominant config should NOT overfit (PBO < 0.5); "
        f"got {result['pbo']:.3f}"
    )


def test_noise_pbo_exceeds_dominant_pbo():
    """Cross-check: the overfit regime must score strictly higher than the
    genuine-edge regime, not merely clear an absolute threshold."""
    pbo_overfit = pbo(_overfit_matrix(), n_groups=_N_GROUPS)["pbo"]
    pbo_edge = pbo(_dominant_matrix(), n_groups=_N_GROUPS)["pbo"]
    assert pbo_overfit > pbo_edge


# ── (c) bounds and combinatorial count ──────────────────────────────────────────

def test_pbo_in_unit_interval():
    for M in (_noise_matrix(), _dominant_matrix()):
        result = pbo(M, n_groups=_N_GROUPS)
        assert 0.0 <= result["pbo"] <= 1.0


def test_n_combinations_matches_choose():
    result = pbo(_noise_matrix(), n_groups=_N_GROUPS)
    expected = math.comb(_N_GROUPS, _N_GROUPS // 2)
    assert result["n_combinations"] == expected
    assert len(result["logits"]) == expected


def test_n_combinations_for_other_group_counts():
    M = _noise_matrix(T=120)
    for g in (4, 6, 8, 10):
        result = pbo(M, n_groups=g)
        assert result["n_combinations"] == math.comb(g, g // 2)


# ── (d) determinism ─────────────────────────────────────────────────────────────

def test_deterministic_given_fixed_seed():
    a = pbo(_noise_matrix(seed=_SEED), n_groups=_N_GROUPS)
    b = pbo(_noise_matrix(seed=_SEED), n_groups=_N_GROUPS)
    assert a["pbo"] == b["pbo"]
    assert a["logits"] == b["logits"]
    assert a["n_combinations"] == b["n_combinations"]


# ── helper / metric & validation behaviour ──────────────────────────────────────

def test_sharpe_constant_series_is_zero():
    """std == 0 must map to 0.0, never inf/nan."""
    assert sharpe(np.full(10, 3.14)) == 0.0
    assert sharpe(np.zeros(5)) == 0.0


def test_logits_sign_matches_pbo():
    """PBO is exactly the fraction of non-positive logits, by definition."""
    result = pbo(_noise_matrix(), n_groups=_N_GROUPS)
    frac_nonpos = np.mean([lam <= 0.0 for lam in result["logits"]])
    assert result["pbo"] == pytest.approx(frac_nonpos)


def test_custom_performance_fn_is_used():
    """A custom metric (mean return) is threaded through instead of Sharpe."""
    M = _dominant_matrix()
    result = pbo(M, n_groups=8, performance_fn=lambda col: float(np.mean(col)))
    assert 0.0 <= result["pbo"] <= 1.0
    assert result["n_combinations"] == math.comb(8, 4)


def test_remainder_rows_are_dropped_cleanly():
    """T not divisible by n_groups: extra rows are dropped, no crash, valid PBO."""
    M = _noise_matrix(T=_T + 7)   # 7 leftover rows
    result = pbo(M, n_groups=_N_GROUPS)
    assert 0.0 <= result["pbo"] <= 1.0
    assert result["n_combinations"] == math.comb(_N_GROUPS, _N_GROUPS // 2)


@pytest.mark.parametrize("bad_groups", [3, 0, 1, 15])
def test_odd_or_tiny_n_groups_rejected(bad_groups):
    with pytest.raises(ValueError):
        pbo(_noise_matrix(), n_groups=bad_groups)


def test_single_config_rejected():
    with pytest.raises(ValueError):
        pbo(np.random.default_rng(0).standard_normal((100, 1)), n_groups=4)
