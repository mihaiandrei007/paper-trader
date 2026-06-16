"""Tests for validation/validate.py -- the real-money GO/NO-GO verdict layer."""
from __future__ import annotations

import numpy as np

from validation.validate import assess_strategy, assess_config_selection


def test_strong_strategy_is_tradeable():
    """A series with a real positive drift and many observations clears the DSR bar."""
    rng = np.random.default_rng(1)
    returns = rng.standard_normal(800) * 0.01 + 0.003    # strong daily edge
    res = assess_strategy(returns, n_trials=50)
    assert res["verdict"] == "TRADEABLE"
    assert res["dsr"] >= 0.95
    assert res["sr_per_period"] > 0


def test_noise_strategy_is_not_tradeable():
    """Pure noise (no drift) must not be declared tradeable."""
    rng = np.random.default_rng(2)
    returns = rng.standard_normal(800) * 0.01
    res = assess_strategy(returns, n_trials=50)
    assert res["verdict"] in ("NOT_TRADEABLE", "MARGINAL")
    assert res["dsr"] < 0.95


def test_more_trials_lowers_confidence():
    """The SAME returns judged against MORE trials must be deflated (lower DSR)."""
    rng = np.random.default_rng(3)
    returns = rng.standard_normal(600) * 0.01 + 0.0006
    few = assess_strategy(returns, n_trials=2, var_sr=0.02)
    many = assess_strategy(returns, n_trials=500, var_sr=0.02)
    assert many["dsr"] <= few["dsr"]


def test_zero_dispersion_is_not_tradeable():
    res = assess_strategy(np.full(100, 0.001), n_trials=10)
    assert res["verdict"] == "NOT_TRADEABLE"


def test_overfit_config_matrix_flagged():
    rng = np.random.default_rng(4)
    M = rng.standard_normal((256, 20)) * 0.3
    for j in range(20):
        s = 1.0 if j % 2 == 0 else -1.0
        M[:128, j] += s * 0.8
        M[128:, j] -= s * 0.8
    res = assess_config_selection(M, n_groups=10)
    assert res["overfit"] is True and res["verdict"] == "OVERFIT_SELECTION"


def test_dominant_config_not_flagged():
    rng = np.random.default_rng(5)
    M = rng.standard_normal((256, 20)) * 0.5
    M[:, 0] = 2.0 + rng.standard_normal(256) * 0.1   # one persistent winner
    res = assess_config_selection(M, n_groups=10)
    assert res["overfit"] is False and res["verdict"] == "SELECTION_OK"
