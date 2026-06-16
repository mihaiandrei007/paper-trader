"""Probabilistic / Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2012/2014).

A raw, observed Sharpe ratio overstates a strategy's true edge for three reasons,
each of which these functions correct for:

  (a) Sample length  -- a Sharpe from few observations is noisy; confidence in it
                        should scale with sqrt(n - 1).
  (b) Non-normality  -- negative skew and fat tails (excess kurtosis) make a given
                        Sharpe LESS trustworthy (the return distribution hides risk).
  (c) Multiple testing -- if you tried N strategies and kept the best, the winner's
                        Sharpe is inflated by selection. The Deflated Sharpe Ratio
                        benchmarks the observed SR against the Sharpe you'd EXPECT
                        the best of N independent random trials to achieve.

All Sharpe values here are PER-PERIOD (not annualized). Kurtosis is NON-excess
(a normal distribution has kurt == 3).

Pure functions. Uses ``scipy.stats.norm`` when importable; otherwise falls back to a
stdlib implementation of the standard-normal CDF (via ``math.erf``) and its inverse
(Acklam's rational approximation). The ``_norm_cdf`` / ``_norm_ppf`` helpers hide
which path is in use.

References
----------
Bailey, D. & Lopez de Prado, M. (2012). "The Sharpe Ratio Efficient Frontier."
    Journal of Risk, 15(2).
Bailey, D. & Lopez de Prado, M. (2014). "The Deflated Sharpe Ratio: Correcting for
    Selection Bias, Backtest Overfitting and Non-Normality." Journal of Portfolio
    Management, 40(5).
"""
from __future__ import annotations

import math
from typing import Sequence

# --- Euler-Mascheroni constant (for the Gumbel expected-maximum approximation) ----
_EULER_GAMMA = 0.5772156649015329

# --- Standard-normal CDF / inverse-CDF: scipy if available, else stdlib fallback ---
try:  # pragma: no cover - exercised by whichever branch the host environment takes
    from scipy.stats import norm as _scipy_norm

    _HAVE_SCIPY = True

    def _norm_cdf(x: float) -> float:
        """Standard-normal cumulative distribution function P(Z <= x)."""
        return float(_scipy_norm.cdf(x))

    def _norm_ppf(p: float) -> float:
        """Inverse standard-normal CDF (quantile function) for probability ``p``."""
        return float(_scipy_norm.ppf(p))

except Exception:  # pragma: no cover - fallback path when scipy is absent
    _HAVE_SCIPY = False

    def _norm_cdf(x: float) -> float:
        """Standard-normal CDF via the error function (stdlib only)."""
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    # Acklam's rational approximation to the inverse normal CDF.
    # Absolute error < 1.15e-9 over the open interval (0, 1).
    _ACKLAM_A = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    _ACKLAM_B = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    _ACKLAM_C = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    _ACKLAM_D = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )

    def _norm_ppf(p: float) -> float:
        """Inverse standard-normal CDF via Acklam's algorithm (stdlib only)."""
        if p <= 0.0:
            return float("-inf")
        if p >= 1.0:
            return float("inf")

        # Define break-points.
        p_low = 0.02425
        p_high = 1.0 - p_low
        a, b, c, d = _ACKLAM_A, _ACKLAM_B, _ACKLAM_C, _ACKLAM_D

        if p < p_low:
            # Lower region.
            q = math.sqrt(-2.0 * math.log(p))
            x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
                (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
            )
        elif p <= p_high:
            # Central region.
            q = p - 0.5
            r = q * q
            x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
                ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
            )
        else:
            # Upper region.
            q = math.sqrt(-2.0 * math.log(1.0 - p))
            x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
                (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
            )

        # One Halley refinement step to squeeze the last bit of accuracy.
        e = _norm_cdf(x) - p
        u = e * math.sqrt(2.0 * math.pi) * math.exp(x * x / 2.0)
        x = x - u / (1.0 + x * u / 2.0)
        return x


def probabilistic_sharpe_ratio(
    sr: float,
    n: int,
    skew: float = 0.0,
    kurt: float = 3.0,
    sr_benchmark: float = 0.0,
) -> float:
    """Probabilistic Sharpe Ratio: P(true SR > ``sr_benchmark``).

    PSR estimates the probability that the strategy's *true* per-period Sharpe ratio
    exceeds a benchmark, given the observed Sharpe, the sample size, and the higher
    moments of the return distribution.

        PSR(SR*) = norm_cdf(
            (SR - SR*) * sqrt(n - 1)
            / sqrt(1 - skew*SR + ((kurt - 1) / 4) * SR**2)
        )

    Parameters
    ----------
    sr : float
        Observed per-period Sharpe ratio.
    n : int
        Number of return observations (must be >= 2).
    skew : float, default 0.0
        Skewness of the returns. Negative skew lowers PSR.
    kurt : float, default 3.0
        NON-excess kurtosis (a normal distribution has kurt == 3). Fat tails
        (kurt > 3) lower PSR.
    sr_benchmark : float, default 0.0
        Benchmark Sharpe SR* to test against.

    Returns
    -------
    float
        A probability in [0, 1].
    """
    if n < 2:
        raise ValueError("probabilistic_sharpe_ratio requires n >= 2")

    denom_var = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr
    if denom_var <= 0.0:
        # Degenerate variance estimate -- the moment correction has blown up. Fall
        # back to a definite verdict based on the sign of the excess Sharpe.
        if sr > sr_benchmark:
            return 1.0
        if sr < sr_benchmark:
            return 0.0
        return 0.5

    z = (sr - sr_benchmark) * math.sqrt(n - 1.0) / math.sqrt(denom_var)
    return _norm_cdf(z)


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """Expected maximum Sharpe across ``n_trials`` independent trials (Gumbel approx).

        E[max SR] = sqrt(var_sr) * (
            (1 - gamma) * norm_ppf(1 - 1/N)
            + gamma     * norm_ppf(1 - 1/(N*e))
        )

    where gamma is the Euler-Mascheroni constant and var_sr is the variance of the
    trial Sharpe ratios. This is the benchmark a strategy must clear to be credible
    once you account for having tried many strategies.

    Parameters
    ----------
    n_trials : int
        Number of independent trials N (must be >= 1). For N == 1 there is no
        multiple-testing selection, so the expected maximum is 0.
    var_sr : float
        Variance of the Sharpe ratios across trials (must be >= 0).

    Returns
    -------
    float
        Expected maximum per-period Sharpe ratio.
    """
    if n_trials < 1:
        raise ValueError("expected_max_sharpe requires n_trials >= 1")
    if var_sr < 0.0:
        raise ValueError("expected_max_sharpe requires var_sr >= 0")

    if n_trials == 1 or var_sr == 0.0:
        # A single trial cannot be "the best of many"; with no dispersion in trial
        # Sharpes the expected maximum collapses to 0.
        return 0.0

    sqrt_var = math.sqrt(var_sr)
    gamma = _EULER_GAMMA
    e = math.e
    term1 = (1.0 - gamma) * _norm_ppf(1.0 - 1.0 / n_trials)
    term2 = gamma * _norm_ppf(1.0 - 1.0 / (n_trials * e))
    return sqrt_var * (term1 + term2)


def deflated_sharpe_ratio(
    sr: float,
    n: int,
    skew: float,
    kurt: float,
    n_trials: int,
    var_sr: float,
) -> float:
    """Deflated Sharpe Ratio: PSR benchmarked against the expected best of N trials.

    Identical to :func:`probabilistic_sharpe_ratio` except the benchmark SR* is set to
    :func:`expected_max_sharpe`, which deflates the observed Sharpe for the fact that
    it is the best (or a survivor) of ``n_trials`` attempts.

    Parameters
    ----------
    sr : float
        Observed per-period Sharpe ratio.
    n : int
        Number of return observations.
    skew : float
        Skewness of the returns.
    kurt : float
        NON-excess kurtosis (normal == 3).
    n_trials : int
        Number of independent trials performed.
    var_sr : float
        Variance of the Sharpe ratios across those trials.

    Returns
    -------
    float
        A probability in [0, 1].
    """
    benchmark = expected_max_sharpe(n_trials, var_sr)
    return probabilistic_sharpe_ratio(sr, n, skew, kurt, sr_benchmark=benchmark)


def deflated_sharpe_from_returns(
    returns: Sequence[float],
    n_trials: int,
    var_sr: float,
) -> dict:
    """Compute SR, PSR (vs 0), DSR, and E[max SR] directly from a returns array.

    The per-period Sharpe and the higher moments (skew, non-excess kurtosis) are
    estimated from ``returns`` and fed into the PSR / DSR machinery.

    Parameters
    ----------
    returns : sequence of float
        Per-period returns (must contain at least 2 observations with non-zero
        dispersion).
    n_trials : int
        Number of independent trials performed.
    var_sr : float
        Variance of the Sharpe ratios across those trials.

    Returns
    -------
    dict
        ``{"sr", "psr", "dsr", "e_max_sr"}`` -- the observed Sharpe, the Probabilistic
        Sharpe Ratio against a zero benchmark, the Deflated Sharpe Ratio, and the
        expected maximum Sharpe used as the DSR benchmark.
    """
    import numpy as np

    r = np.asarray(returns, dtype=float).ravel()
    n = r.size
    if n < 2:
        raise ValueError("deflated_sharpe_from_returns requires at least 2 returns")

    mean = float(r.mean())
    # Population standard deviation (ddof=0), consistent with the moment estimators.
    std = float(r.std(ddof=0))
    if std == 0.0:
        raise ValueError("deflated_sharpe_from_returns requires non-zero return std")

    sr = mean / std

    z = (r - mean) / std
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))  # NON-excess kurtosis (normal == 3)

    psr = probabilistic_sharpe_ratio(sr, n, skew, kurt, sr_benchmark=0.0)
    e_max_sr = expected_max_sharpe(n_trials, var_sr)
    dsr = probabilistic_sharpe_ratio(sr, n, skew, kurt, sr_benchmark=e_max_sr)

    return {"sr": sr, "psr": psr, "dsr": dsr, "e_max_sr": e_max_sr}


__all__ = [
    "probabilistic_sharpe_ratio",
    "expected_max_sharpe",
    "deflated_sharpe_ratio",
    "deflated_sharpe_from_returns",
    "_norm_cdf",
    "_norm_ppf",
]
