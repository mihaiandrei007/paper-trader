"""Probability of Backtest Overfitting (PBO) via CSCV.

CSCV = Combinatorially Symmetric Cross-Validation
(Bailey, Borwein, Lopez de Prado, Zhu, 2014 -- "The Probability of Backtest
Overfitting").

The question this answers is NOT "is configuration X overfit?" but rather
"does my strategy-SELECTION process overfit?" -- i.e. if I pick the configuration
that looks BEST in-sample, how often does it fail to persist out-of-sample?

Method
------
Given a performance matrix M of shape (T, N): T time observations (rows) by N
candidate configurations (columns), each cell a per-period performance (e.g. a
per-period return):

  1. Split the T rows into ``n_groups`` (= S) contiguous, equal-size groups.
     Any remainder rows (T mod S) are dropped from the *end* so groups are equal.
  2. For EVERY way to choose S/2 of those groups as the IN-SAMPLE (train) set
     (``itertools.combinations``; the complementary S/2 groups are the
     OUT-OF-SAMPLE / test set):
       * IS performance of each config = ``performance_fn`` over the IS rows
         (default: Sharpe = mean/std of that config's IS column; std==0 -> 0).
       * n* = argmax of IS performance  (the config you WOULD have chosen).
       * Rank n* among all N configs by their OOS performance over the OOS rows.
         Relative rank omega in (0, 1):  omega = rank(n*) / (N + 1),
         where rank is in 1..N (1 = worst OOS, N = best OOS).
       * Logit:  lambda = ln( omega / (1 - omega) ).
         lambda > 0  => IS-best beat the OOS median (held up).
         lambda <= 0 => IS-best fell at/below the OOS median (overfit).
  3. PBO = fraction of combinations with lambda <= 0.

A high PBO means the configuration that looks best in-sample tends to land in
the bottom half out-of-sample -- the selection procedure is overfitting noise.

Pure numpy + itertools. No network, no heavy deps.
"""
from __future__ import annotations

import itertools
import math
from typing import Callable, Optional

import numpy as np

__all__ = ["pbo", "sharpe"]


def sharpe(col: np.ndarray) -> float:
    """Default per-config performance metric: Sharpe = mean / std.

    Population std (ddof=0) is used; a degenerate (constant) series has std==0
    and is mapped to 0.0 performance rather than +/-inf or nan.
    """
    col = np.asarray(col, dtype=float)
    if col.size == 0:
        return 0.0
    sd = float(col.std())
    if sd == 0.0 or not np.isfinite(sd):
        return 0.0
    return float(col.mean() / sd)


def _performance_vector(
    rows: np.ndarray, performance_fn: Callable[[np.ndarray], float]
) -> np.ndarray:
    """Apply ``performance_fn`` to each column of a (subset, N) block.

    Returns a length-N vector of per-config performances. Non-finite results are
    coerced to -inf so they can never win an argmax and rank worst on OOS.
    """
    n_cols = rows.shape[1]
    out = np.empty(n_cols, dtype=float)
    for j in range(n_cols):
        val = performance_fn(rows[:, j])
        out[j] = val if np.isfinite(val) else -np.inf
    return out


def pbo(
    performance_matrix,
    n_groups: int = 16,
    performance_fn: Optional[Callable[[np.ndarray], float]] = None,
) -> dict:
    """Probability of Backtest Overfitting via CSCV.

    Parameters
    ----------
    performance_matrix : array-like, shape (T, N)
        T time observations (rows) x N candidate configurations (columns). Each
        cell is a per-period performance (e.g. a return).
    n_groups : int, default 16
        Number S of contiguous, equal-size groups the T rows are split into.
        Must be even and >= 2. Remainder rows (T mod S) are dropped from the end.
    performance_fn : callable (1-D ndarray) -> float, optional
        Per-config performance metric applied to a column over a row-subset.
        Defaults to :func:`sharpe` (mean/std, std==0 -> 0).

    Returns
    -------
    dict
        ``{"pbo": float, "logits": list[float], "n_combinations": int}``.

    Raises
    ------
    ValueError
        If the matrix is not 2-D, n_groups is < 2 or odd, there are fewer than
        two configs, or fewer than n_groups time observations.
    """
    if performance_fn is None:
        performance_fn = sharpe

    M = np.asarray(performance_matrix, dtype=float)
    if M.ndim != 2:
        raise ValueError(f"performance_matrix must be 2-D (T, N); got shape {M.shape}")

    T, N = M.shape
    if N < 2:
        raise ValueError(f"need at least 2 candidate configs (columns); got N={N}")
    if n_groups < 2 or n_groups % 2 != 0:
        raise ValueError(f"n_groups must be an even integer >= 2; got {n_groups}")
    if T < n_groups:
        raise ValueError(
            f"need at least n_groups={n_groups} time observations; got T={T}"
        )

    S = n_groups
    group_size = T // S
    usable = group_size * S
    # Drop remainder rows from the END so all S groups are equal-size & contiguous.
    M = M[:usable]

    # Contiguous, equal groups: groups[g] holds the row-indices of group g.
    row_index = np.arange(usable)
    groups = [row_index[g * group_size : (g + 1) * group_size] for g in range(S)]

    half = S // 2
    logits: list[float] = []

    for is_groups in itertools.combinations(range(S), half):
        is_set = set(is_groups)
        is_rows = np.concatenate([groups[g] for g in is_groups])
        oos_rows = np.concatenate([groups[g] for g in range(S) if g not in is_set])

        # In-sample: pick the config that looks best.
        is_perf = _performance_vector(M[is_rows], performance_fn)
        n_star = int(np.argmax(is_perf))  # first max on ties (numpy default)

        # Out-of-sample: where does that chosen config rank among all N configs?
        oos_perf = _performance_vector(M[oos_rows], performance_fn)

        # Rank of n* in 1..N (1 = worst OOS, N = best OOS). Ties: count configs
        # strictly worse, plus those tied at-or-below position -> "average" style
        # via (strictly-less + 1). Using strictly-less keeps a clean 1..N integer
        # rank; ties on the chosen value share the lower rank, which is the
        # conservative (treat-as-not-better) reading.
        rank = int(np.sum(oos_perf < oos_perf[n_star]) + 1)  # 1..N

        # Relative rank omega in (0, 1): n*/N would touch 1.0 for the top config,
        # so the BLZ convention divides by (N + 1) to keep omega strictly interior.
        omega = rank / (N + 1)

        # Logit. omega is in [1/(N+1), N/(N+1)] so it is always strictly interior
        # and ln is finite; clamp defensively anyway.
        eps = 1e-12
        omega = min(max(omega, eps), 1.0 - eps)
        lam = math.log(omega / (1.0 - omega))
        logits.append(lam)

    n_combinations = len(logits)
    # PBO = fraction of combinations where the IS-best config landed at or below
    # the OOS median (lambda <= 0 <=> omega <= 0.5).
    overfit = sum(1 for lam in logits if lam <= 0.0)
    pbo_value = overfit / n_combinations if n_combinations else 0.0

    return {
        "pbo": float(pbo_value),
        "logits": logits,
        "n_combinations": int(n_combinations),
    }
