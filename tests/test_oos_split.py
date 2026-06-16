"""Regression tests for C4 (audit 2026-06-15): genuine train/test split.

BUG (C4): scripts/backtest_compare.py evaluated PPO/GA on windows drawn at random
from the FULL CSV history — the SAME history the models train on — via
agents.teacher_agent._RealDataBackend.load(), which picked a random window over the
entire common date range with NO train/test partition. So the "held-out" Sharpe was
actually in-sample.

FIX: a chronological holdout. Each symbol's common date range is cut at
`boundary = floor(len * (1 - OOS_TEST_FRACTION))`. The earlier portion is the TRAIN
region; the most-recent `OOS_TEST_FRACTION` is the TEST (out-of-sample) region.
`_RealDataBackend(..., region="train"|"test"|"all")` samples its window ONLY from the
requested region; training opts into "train", backtest_compare opts into "test", and
the legacy default "all" preserves the 3-positional call signature used by the
tests/test_teacher_buffer_lookahead.py monkeypatch.

These tests assert:
  (a) the TRAIN and TEST date-ranges a window may be drawn from are DISJOINT;
  (b) evaluation ("test") windows fall ENTIRELY inside the TEST region;
  (c) the TRAIN region excludes every TEST timestamp (and vice versa);
  (d) the split (and a seeded window choice within a region) is DETERMINISTIC.

Hermetic: a synthetic in-memory OHLCV history is injected into the backend's
class-level CSV cache, so there is no network, no real CSVs, and no heavy deps.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from agents.teacher_agent import (
    OOS_TEST_FRACTION,
    _chronological_split_index,
    _RealDataBackend,
)


# ── Synthetic in-memory history ────────────────────────────────────────────────

_SYMBOLS = ["AAA", "BBB", "CCC"]
_HISTORY_BARS = 400          # plenty for a 60-bar window in either region
_WINDOW_BARS = 60


def _make_history(n: int = _HISTORY_BARS, start: str = "2018-01-02") -> pd.DataFrame:
    """A single symbol's clean daily OHLCV frame (index=Date, cols=ohlcv).

    Strictly increasing close so any reindex/ffill is well-defined; the exact path
    is irrelevant — these tests only assert on the SET of timestamps a window can be
    drawn from, never on returns.
    """
    idx = pd.bdate_range(start, periods=n)
    level = 100.0 + np.arange(n, dtype=float)
    return pd.DataFrame(
        {
            "open": level,
            "high": level * 1.01,
            "low": level * 0.99,
            "close": level,
            "volume": np.full(n, 1e9),
        },
        index=idx,
    )


@pytest.fixture
def seeded_cache(monkeypatch):
    """Inject a synthetic history for every test symbol into _RealDataBackend's
    class-level CSV cache so load() never touches disk. Returns the common index all
    symbols share (here: identical for each, so the intersection is the full index).
    """
    hist = {sym: _make_history() for sym in _SYMBOLS}
    # Replace the process-wide cache with our synthetic one (monkeypatch restores it).
    monkeypatch.setattr(_RealDataBackend, "_CSV_CACHE", dict(hist), raising=True)
    # available_tickers is only consulted in the pad-when-scarce path; keep it honest.
    monkeypatch.setattr(_RealDataBackend, "available_tickers",
                        classmethod(lambda cls: list(_SYMBOLS)))
    common = _make_history().index
    return common


def _expected_boundary(common: pd.DatetimeIndex,
                       frac: float = OOS_TEST_FRACTION) -> int:
    return int(np.floor(len(common) * (1.0 - frac)))


# ── (a) + (c) TRAIN and TEST date-ranges are disjoint ───────────────────────────

def test_train_test_index_ranges_are_disjoint(seeded_cache):
    common = seeded_cache
    train_idx = _chronological_split_index(common, _WINDOW_BARS, region="train")
    test_idx = _chronological_split_index(common, _WINDOW_BARS, region="test")

    train_set = set(train_idx)
    test_set = set(test_idx)

    # Disjoint: no timestamp appears in both regions.
    assert train_set.isdisjoint(test_set), (
        "TRAIN and TEST regions overlap — the holdout would leak training data"
    )
    # Chronologically ordered: every train bar strictly precedes every test bar.
    assert train_idx.max() < test_idx.min(), (
        "TRAIN must lie entirely before TEST in time"
    )
    # Together they partition the full common index (no bar lost, none duplicated).
    assert train_set | test_set == set(common)
    assert len(train_idx) + len(test_idx) == len(common)


def test_boundary_matches_documented_fraction(seeded_cache):
    common = seeded_cache
    boundary = _expected_boundary(common)
    train_idx = _chronological_split_index(common, _WINDOW_BARS, region="train")
    test_idx = _chronological_split_index(common, _WINDOW_BARS, region="test")

    assert len(train_idx) == boundary
    assert len(test_idx) == len(common) - boundary
    # Default reserves ~30% of history as the most-recent OOS slice.
    assert pytest.approx(len(test_idx) / len(common), abs=0.01) == OOS_TEST_FRACTION


def test_region_all_returns_full_index(seeded_cache):
    common = seeded_cache
    full = _chronological_split_index(common, _WINDOW_BARS, region="all")
    assert list(full) == list(common), "region='all' must be a no-op (legacy path)"


# ── (b) evaluation windows fall entirely inside the TEST region ─────────────────

def _backend_window(region: str, seed: int) -> pd.DatetimeIndex:
    b = _RealDataBackend(_SYMBOLS, _WINDOW_BARS, seed, region=region)
    b.load()
    return b.get_timestamps()


def test_test_windows_lie_entirely_inside_test_region(seeded_cache):
    common = seeded_cache
    test_idx = _chronological_split_index(common, _WINDOW_BARS, region="test")
    test_set = set(test_idx)

    # Sample several seeds — EVERY bar of EVERY eval window must be in TEST.
    for seed in (1000, 1001, 1002, 7, 42):
        win = _backend_window("test", seed)
        assert len(win) == _WINDOW_BARS
        assert set(win).issubset(test_set), (
            f"eval window (seed={seed}) escaped the TEST region — in-sample leak"
        )


def test_train_windows_lie_entirely_inside_train_region(seeded_cache):
    common = seeded_cache
    train_idx = _chronological_split_index(common, _WINDOW_BARS, region="train")
    train_set = set(train_idx)

    for seed in (1000, 1001, 1002, 7, 42):
        win = _backend_window("train", seed)
        assert len(win) == _WINDOW_BARS
        assert set(win).issubset(train_set), (
            f"train window (seed={seed}) escaped the TRAIN region"
        )


def test_train_and_eval_windows_never_share_a_bar(seeded_cache):
    """The whole point of C4: a window used for training and a window used for
    evaluation can never share a timestamp, across many seed pairs."""
    for seed in (1000, 1001, 1002, 7, 42, 123, 999):
        train_win = set(_backend_window("train", seed))
        test_win = set(_backend_window("test", seed))
        assert train_win.isdisjoint(test_win), (
            f"train and eval windows shared bars at seed={seed} — evaluation leaked"
        )


# ── (d) determinism ─────────────────────────────────────────────────────────────

def test_split_index_is_deterministic_no_rng(seeded_cache):
    common = seeded_cache
    # The boundary depends only on len(common) and the fraction — never a seed.
    a = _chronological_split_index(common, _WINDOW_BARS, region="test")
    b = _chronological_split_index(common, _WINDOW_BARS, region="test")
    assert list(a) == list(b)


def test_seeded_window_choice_is_deterministic(seeded_cache):
    """Same region + same seed → identical window every time."""
    first = _backend_window("test", 1001)
    second = _backend_window("test", 1001)
    assert list(first) == list(second), "window choice must be deterministic per seed"


def test_different_seeds_explore_the_region(seeded_cache):
    """Distinct seeds should generally pick distinct windows (the region is wide
    enough that the start positions differ) — guards against a degenerate sampler
    that ignores the seed."""
    windows = {tuple(_backend_window("test", s)) for s in range(1000, 1010)}
    assert len(windows) > 1, "seed is being ignored — sampler is not exploring TEST"


# ── custom fraction wiring ───────────────────────────────────────────────────────

def test_custom_test_fraction_is_respected(seeded_cache):
    common = seeded_cache
    frac = 0.5
    train_idx = _chronological_split_index(common, _WINDOW_BARS, region="train",
                                           test_fraction=frac)
    test_idx = _chronological_split_index(common, _WINDOW_BARS, region="test",
                                          test_fraction=frac)
    assert set(train_idx).isdisjoint(set(test_idx))
    assert len(test_idx) == len(common) - int(np.floor(len(common) * (1.0 - frac)))


def test_backend_threads_test_fraction(seeded_cache):
    """A backend built with a custom test_fraction draws from the correspondingly
    sized TEST region, not the default-30% one."""
    common = seeded_cache
    frac = 0.5
    test_idx = _chronological_split_index(common, _WINDOW_BARS, region="test",
                                          test_fraction=frac)
    b = _RealDataBackend(_SYMBOLS, _WINDOW_BARS, 1001, region="test",
                         test_fraction=frac)
    b.load()
    assert set(b.get_timestamps()).issubset(set(test_idx))


# ── backward-compatibility with the 3-positional monkeypatch ────────────────────

def test_three_positional_construction_still_works(seeded_cache):
    """tests/test_teacher_buffer_lookahead.py patches _RealDataBackend with
    `lambda requested, n_bars, seed: ...`. The real class must therefore remain
    constructible with exactly three positional args and default to region='all'."""
    b = _RealDataBackend(_SYMBOLS, _WINDOW_BARS, 1001)   # no region kwarg
    assert b._region == "all"
    b.load()
    common = seeded_cache
    # region='all' → window may come from anywhere in the full history.
    assert set(b.get_timestamps()).issubset(set(common))
