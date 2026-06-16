"""Combinatorial Purged Cross-Validation (CPCV).

Reference
---------
Marcos Lopez de Prado, *Advances in Financial Machine Learning* (Wiley, 2018),
chapters 7 (Cross-Validation in Finance) and 12 (Backtesting through CPCV).

Why CPCV instead of a single walk-forward split?
-------------------------------------------------
A single train/test split (or one walk-forward path) gives you exactly ONE
estimate of out-of-sample performance, so you cannot tell whether the result is
skill or luck. CPCV instead:

  1. Partitions the timeline into ``n_groups`` contiguous blocks and tests on
     EVERY combination of ``n_test_groups`` blocks. That yields
     ``C(n_groups, n_test_groups)`` distinct train/test partitions and, by
     recombining the per-group test predictions, a whole DISTRIBUTION of
     backtest paths rather than a single point estimate.
  2. PURGES and EMBARGOES the training set so that information from the test
     period cannot leak into training, which is the dominant source of
     optimistic bias in financial ML where labels span multiple bars and
     features are serially correlated.

Leakage controls implemented here
---------------------------------
* PURGE -- In finance a single label at bar ``t`` is typically built from a
  window of future bars (e.g. a triple-barrier label, an n-bar forward return).
  Any training observation whose label window overlaps a test block is
  contaminated. We drop every training observation within ``label_span`` bars on
  EITHER side of every test-group boundary. ``label_span`` is the number of bars
  a single label spans (default 1 = a label depends only on its own bar, so we
  still purge the immediately adjacent bars to be safe). The two-sided purge
  covers both a test label reaching back into train and a train label reaching
  forward into test.
* EMBARGO -- Serial correlation means bars just AFTER a test block still carry
  test-period information forward. We additionally drop
  ``ceil(embargo_pct * n_obs)`` training observations immediately following each
  test block. The embargo is forward-only by construction.

Assumptions
-----------
* Observations are indexed ``0 .. n_obs-1`` in chronological order, one label
  per observation, no gaps.
* Groups are CONTIGUOUS in time and roughly equal in size. When ``n_obs`` is not
  divisible by ``n_groups`` the first ``n_obs % n_groups`` groups get one extra
  observation (numpy.array_split semantics), so group sizes differ by at most 1.
* ``label_span`` is expressed in bars and is symmetric around each test
  boundary. ``embargo_pct`` is a fraction of the TOTAL sample length, matching
  de Prado's convention, not a fraction of a single group.
* The returned ``train_idx`` and ``test_idx`` are always disjoint and sorted
  ascending. ``test_idx`` is exactly the union of the chosen contiguous groups
  (purge/embargo only ever remove from the TRAIN side, never the test side).

This module is a pure-numpy function with no pandas, scipy, network or I/O
dependencies, so it is fully deterministic and unit-testable.
"""

from __future__ import annotations

import itertools
import math
from typing import Iterator, List, Tuple

import numpy as np

__all__ = ["cpcv_splits"]


def cpcv_splits(
    n_obs: int,
    n_groups: int,
    n_test_groups: int,
    embargo_pct: float = 0.0,
    label_span: int = 1,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Combinatorial Purged Cross-Validation splits.

    Parameters
    ----------
    n_obs : int
        Number of chronological observations, indexed ``0 .. n_obs-1``.
    n_groups : int
        Number of contiguous, roughly-equal time blocks to partition into
        (``N`` in de Prado's notation).
    n_test_groups : int
        Number of blocks assigned to the test set in each combination
        (``k`` in de Prado's notation). Must satisfy
        ``1 <= n_test_groups <= n_groups``.
    embargo_pct : float, default 0.0
        Embargo length as a fraction of ``n_obs``. The number of bars embargoed
        after each test block is ``ceil(embargo_pct * n_obs)``.
    label_span : int, default 1
        Number of bars a single label spans. Training observations within
        ``label_span`` bars on either side of every test-group boundary are
        purged.

    Returns
    -------
    list of (train_idx, test_idx)
        One tuple per combination, ``C(n_groups, n_test_groups)`` in total.
        Both arrays are 1-D ``int`` numpy arrays, sorted ascending, and
        guaranteed disjoint. ``test_idx`` equals exactly the chosen contiguous
        group(s).

    Notes
    -----
    See the module docstring for the full purge/embargo definition and the list
    of modelling assumptions.
    """
    if n_obs <= 0:
        raise ValueError("n_obs must be positive")
    if n_groups <= 0:
        raise ValueError("n_groups must be positive")
    if n_groups > n_obs:
        raise ValueError("n_groups cannot exceed n_obs")
    if not (1 <= n_test_groups <= n_groups):
        raise ValueError("n_test_groups must be in [1, n_groups]")
    if not (0.0 <= embargo_pct <= 1.0):
        raise ValueError("embargo_pct must be in [0, 1]")
    if label_span < 0:
        raise ValueError("label_span must be non-negative")

    # Partition 0..n_obs-1 into n_groups contiguous, roughly-equal groups.
    # np.array_split front-loads the remainder so sizes differ by at most 1.
    group_arrays = np.array_split(np.arange(n_obs, dtype=int), n_groups)
    # Inclusive [start, end] bar bounds for each group.
    group_bounds = [(int(g[0]), int(g[-1])) for g in group_arrays]

    embargo_bars = int(math.ceil(embargo_pct * n_obs))

    splits: List[Tuple[np.ndarray, np.ndarray]] = []

    for test_combo in itertools.combinations(range(n_groups), n_test_groups):
        # Test set: exactly the chosen contiguous groups, in time order.
        test_idx = np.concatenate(
            [group_arrays[g] for g in sorted(test_combo)]
        )
        test_idx = np.sort(test_idx)

        # Build the boolean mask of bars to exclude from the train set:
        # the test bars themselves plus their purge + embargo neighbourhoods.
        excluded = np.zeros(n_obs, dtype=bool)
        excluded[test_idx] = True

        for g in test_combo:
            start, end = group_bounds[g]

            # PURGE: label_span bars on EITHER side of the test block.
            lo = max(0, start - label_span)
            hi = min(n_obs - 1, end + label_span)
            excluded[lo : hi + 1] = True

            # EMBARGO: embargo_bars immediately AFTER the test block.
            if embargo_bars > 0:
                emb_lo = end + 1
                emb_hi = min(n_obs - 1, end + embargo_bars)
                if emb_lo <= emb_hi:
                    excluded[emb_lo : emb_hi + 1] = True

        # Train = everything not excluded. Disjoint from test by construction.
        train_idx = np.flatnonzero(~excluded)

        splits.append((train_idx, test_idx))

    return splits


def cpcv_splits_iter(
    n_obs: int,
    n_groups: int,
    n_test_groups: int,
    embargo_pct: float = 0.0,
    label_span: int = 1,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Generator variant of :func:`cpcv_splits` (lazy iteration)."""
    yield from cpcv_splits(
        n_obs, n_groups, n_test_groups, embargo_pct, label_span
    )
