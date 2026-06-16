"""Tests for validation.deflated_sharpe -- Probabilistic / Deflated Sharpe Ratio.

Hermetic: numpy only, no network, no heavy deps. Asserts the qualitative behaviour
that makes PSR/DSR useful as anti-overfitting tools:

  (a) PSR rises with sample size n and with the observed Sharpe sr.
  (b) PSR ~ 0.5 when sr == sr_benchmark (with large n and normal moments).
  (c) DSR < PSR(sr, benchmark=0) when n_trials > 1 (multiple-testing deflation).
  (d) E[max SR] increases with the number of trials.
  (e) Negative skew / fat tails (kurt > 3) REDUCE PSR vs the normal case.
  (f) PSR/DSR outputs are finite and bounded in [0, 1].
"""
from __future__ import annotations

import numpy as np
import pytest

from validation.deflated_sharpe import (
    deflated_sharpe_from_returns,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
)


def test_psr_rises_with_n():
    """More observations -> more confidence in a positive Sharpe."""
    low = probabilistic_sharpe_ratio(sr=0.1, n=50)
    high = probabilistic_sharpe_ratio(sr=0.1, n=5000)
    assert high > low
    assert 0.0 <= low <= high <= 1.0


def test_psr_rises_with_sr():
    """A higher observed Sharpe -> higher PSR, holding everything else fixed."""
    low = probabilistic_sharpe_ratio(sr=0.05, n=500)
    high = probabilistic_sharpe_ratio(sr=0.20, n=500)
    assert high > low


def test_psr_half_when_sr_equals_benchmark():
    """With sr == benchmark, large n and normal moments, PSR collapses to ~0.5."""
    psr = probabilistic_sharpe_ratio(
        sr=0.15, n=10000, skew=0.0, kurt=3.0, sr_benchmark=0.15
    )
    assert psr == pytest.approx(0.5, abs=1e-6)


def test_dsr_below_psr_under_multiple_testing():
    """Deflation for n_trials > 1 lowers confidence below the naive PSR(bench=0)."""
    sr, n = 0.18, 1000
    psr0 = probabilistic_sharpe_ratio(sr, n, skew=0.0, kurt=3.0, sr_benchmark=0.0)
    dsr = deflated_sharpe_ratio(
        sr, n, skew=0.0, kurt=3.0, n_trials=50, var_sr=0.01
    )
    assert dsr < psr0
    assert 0.0 <= dsr <= 1.0


def test_expected_max_sharpe_increases_with_trials():
    """The best-of-N Sharpe benchmark grows as you try more strategies."""
    few = expected_max_sharpe(n_trials=5, var_sr=0.01)
    many = expected_max_sharpe(n_trials=500, var_sr=0.01)
    assert many > few
    assert few > 0.0


def test_negative_skew_reduces_psr():
    """Negative skew makes a given Sharpe less trustworthy -> lower PSR."""
    base = probabilistic_sharpe_ratio(sr=0.15, n=1000, skew=0.0, kurt=3.0)
    skewed = probabilistic_sharpe_ratio(sr=0.15, n=1000, skew=-1.0, kurt=3.0)
    assert skewed < base


def test_fat_tails_reduce_psr():
    """Excess kurtosis (kurt > 3) hides risk -> lower PSR than the normal case."""
    base = probabilistic_sharpe_ratio(sr=0.15, n=1000, skew=0.0, kurt=3.0)
    fat = probabilistic_sharpe_ratio(sr=0.15, n=1000, skew=0.0, kurt=9.0)
    assert fat < base


def test_outputs_finite_and_bounded():
    """PSR/DSR must be finite probabilities in [0, 1] across a grid of inputs."""
    rng = np.random.default_rng(7)
    for _ in range(200):
        sr = float(rng.uniform(-0.5, 0.5))
        n = int(rng.integers(2, 5000))
        skew = float(rng.uniform(-2.0, 2.0))
        kurt = float(rng.uniform(1.5, 12.0))
        psr = probabilistic_sharpe_ratio(sr, n, skew, kurt)
        assert np.isfinite(psr)
        assert 0.0 <= psr <= 1.0

        n_trials = int(rng.integers(1, 1000))
        var_sr = float(rng.uniform(0.0, 0.05))
        dsr = deflated_sharpe_ratio(sr, n, skew, kurt, n_trials, var_sr)
        assert np.isfinite(dsr)
        assert 0.0 <= dsr <= 1.0


def test_from_returns_roundtrip():
    """deflated_sharpe_from_returns returns a coherent {sr,psr,dsr,e_max_sr} dict."""
    rng = np.random.default_rng(42)
    # A genuinely positive-edge series: positive mean, modest noise.
    returns = rng.normal(loc=0.001, scale=0.01, size=2000)
    out = deflated_sharpe_from_returns(returns, n_trials=20, var_sr=0.005)

    assert set(out) == {"sr", "psr", "dsr", "e_max_sr"}
    for key in out:
        assert np.isfinite(out[key])
    assert 0.0 <= out["psr"] <= 1.0
    assert 0.0 <= out["dsr"] <= 1.0
    assert out["e_max_sr"] > 0.0
    # Deflation can only lower (or equal) confidence relative to the zero benchmark.
    assert out["dsr"] <= out["psr"]
    # Positive realized mean -> positive observed Sharpe.
    assert out["sr"] > 0.0


def test_single_trial_has_zero_benchmark():
    """With n_trials == 1 there is no selection bias, so DSR == PSR(bench=0)."""
    sr, n = 0.12, 800
    psr0 = probabilistic_sharpe_ratio(sr, n, skew=0.0, kurt=3.0, sr_benchmark=0.0)
    dsr = deflated_sharpe_ratio(sr, n, skew=0.0, kurt=3.0, n_trials=1, var_sr=0.01)
    assert expected_max_sharpe(1, 0.01) == 0.0
    assert dsr == pytest.approx(psr0)
