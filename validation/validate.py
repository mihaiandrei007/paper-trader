"""Turn the validation primitives into a real-money GO / NO-GO verdict.

Before risking real money you want ONE honest answer: does this strategy have genuine,
multiple-testing-corrected, out-of-sample edge -- or is the backtest overfit noise?
This module combines the Deflated Sharpe Ratio (is the edge real after you tried N
configs?) and PBO (does the SELECTION process overfit?) into conservative verdicts.

Wire-up after you have OOS results (needs data downloaded + models retrained):
  * Per-window OOS returns from scripts/walk_forward_ga.py or scripts/backtest_compare.py
        -> assess_strategy(returns, n_trials=<number of configs/strategies you tried>)
  * The (T x N) per-config performance matrix produced while evolving the GA
        -> assess_config_selection(matrix)

Quick demo:  python -m validation.validate
"""
from __future__ import annotations

import numpy as np

from validation.deflated_sharpe import (
    deflated_sharpe_from_returns,
    probabilistic_sharpe_ratio,
)
from validation.pbo import pbo

# Conservative real-money thresholds. DSR is P(true SR > expected-best-of-N-trials),
# i.e. the probability the edge survives multiple testing.
DSR_TRADEABLE = 0.95   # >= -> confident the edge is real
DSR_MARGINAL  = 0.90   # [0.90, 0.95) -> borderline, treat with suspicion
PBO_MAX       = 0.50   # > -> the selection process overfits


def _sharpe_estimator_var(sr: float, n: int, skew: float, kurt: float) -> float:
    """Asymptotic variance of THIS strategy's Sharpe estimator -- a conservative
    fallback for the cross-trial Sharpe variance when the real one is unknown."""
    return (1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr) / max(1, (n - 1))


def assess_strategy(returns, n_trials: int, var_sr: float | None = None,
                    periods_per_year: float = 252.0) -> dict:
    """Deflated-Sharpe verdict for a strategy's per-period return series.

    Parameters
    ----------
    returns : array-like
        Per-period (e.g. per-bar) OOS returns.
    n_trials : int
        How many configurations / strategies you tried before keeping this one
        (the multiple-testing count). Be honest -- the GA alone tries many.
    var_sr : float, optional
        Variance of the Sharpe ratios ACROSS those trials. If None, a conservative
        proxy (this strategy's own Sharpe-estimator variance) is used.
    periods_per_year : float
        For annualizing the reported Sharpe only (the verdict uses per-period SR).
    """
    r = np.asarray(returns, dtype=float).ravel()
    n = r.size
    if n < 2:
        return {"verdict": "INSUFFICIENT_DATA", "reason": "need >= 2 returns", "n_obs": n}

    mean = float(r.mean())
    std = float(r.std(ddof=0))
    if not np.isfinite(std) or std <= 1e-10:
        # Effectively-zero dispersion (a constant series has std ~1e-19 from FP, not
        # exactly 0). Treat as no information, never a (spurious) infinite Sharpe.
        return {"verdict": "NOT_TRADEABLE", "reason": "zero/degenerate return dispersion",
                "sr_per_period": 0.0, "n_obs": n}

    sr = mean / std
    z = (r - mean) / std
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))   # non-excess (normal == 3)

    if var_sr is None:
        var_sr = _sharpe_estimator_var(sr, n, skew, kurt)

    psr = probabilistic_sharpe_ratio(sr, n, skew, kurt, sr_benchmark=0.0)
    res = deflated_sharpe_from_returns(r, n_trials, var_sr)
    dsr = res["dsr"]

    if dsr >= DSR_TRADEABLE:
        verdict = "TRADEABLE"
    elif dsr >= DSR_MARGINAL:
        verdict = "MARGINAL"
    else:
        verdict = "NOT_TRADEABLE"

    return {
        "verdict": verdict,
        "sr_per_period": sr,
        "sr_annualized": sr * float(np.sqrt(periods_per_year)),
        "psr": psr,                 # P(true SR > 0), no multiple-testing correction
        "dsr": dsr,                 # P(true SR > expected best of n_trials)
        "e_max_sr": res["e_max_sr"],
        "n_obs": n,
        "n_trials": n_trials,
        "skew": skew,
        "kurtosis": kurt,
    }


def assess_config_selection(performance_matrix, n_groups: int = 16) -> dict:
    """PBO verdict for a (T x N) per-config performance matrix.

    A high PBO means the configuration that looks best in-sample tends NOT to
    persist out-of-sample -- your selection process is overfitting.
    """
    res = pbo(performance_matrix, n_groups=n_groups)
    overfit = res["pbo"] > PBO_MAX
    return {
        "pbo": res["pbo"],
        "overfit": overfit,
        "verdict": "OVERFIT_SELECTION" if overfit else "SELECTION_OK",
        "n_combinations": res["n_combinations"],
    }


def main() -> None:
    rng = np.random.default_rng(7)
    print("=== Validation harness demo (synthetic) ===\n")

    strong = rng.standard_normal(750) * 0.01 + 0.003    # real positive drift
    print("Strong strategy  ->", assess_strategy(strong, n_trials=50)["verdict"])
    print("  ", {k: round(v, 4) if isinstance(v, float) else v
                 for k, v in assess_strategy(strong, n_trials=50).items()})

    noise = rng.standard_normal(750) * 0.01              # no edge
    print("\nNoise strategy   ->", assess_strategy(noise, n_trials=50)["verdict"])

    # Overfit config matrix: apparent IS edge that reverts OOS.
    M = rng.standard_normal((256, 20)) * 0.3
    for j in range(20):
        s = 1.0 if j % 2 == 0 else -1.0
        M[:128, j] += s * 0.8
        M[128:, j] -= s * 0.8
    print("\nConfig selection ->", assess_config_selection(M, n_groups=10))


if __name__ == "__main__":
    main()
