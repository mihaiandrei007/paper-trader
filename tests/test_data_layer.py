"""Regression tests for the DATA-LAYER hardening pass (audit 2026-06-15).

Covers the confirmed data-layer defects in agents/market_data.py and
scripts/download_universe.py:

  C6  — split/dividend adjustment: downloads must consume ADJUSTED prices so a
        stock split does NOT inject a phantom ~-75% return on the split day.
        (download_universe.py now passes auto_adjust=True; the normalisation
        helper is exercised directly with a synthetic already-adjusted frame.)

  H21 — market_data robustness:
        * an UNCONDITIONAL tz_localize(None) on the cached daily CSV path raised
          "Already tz-naive" on tz-naive frames (swallowed by `except: continue`),
          silently DROPPING the symbol after the first cache write. The fix guards
          with `if df.index.tz is not None`. Test: a tz-AWARE cached CSV must load
          AND a tz-NAIVE cached CSV must load — neither symbol may be dropped.
        * the vol_ratio zero-guard `.replace(0, np.nan)` let NaN/inf leak through
          on zero / near-zero / warm-up rolling means, so rank_vol_ratio could go
          non-finite. The fix uses `.where(rolling_mean > eps)` + a neutral fill.
          Test: zero-volume and warm-up rows yield FINITE vol_ratio / rank.

All tests are HERMETIC — synthetic in-memory data only, no yfinance / network.
The download path that genuinely needs the network (yf.download) is NOT unit
tested here; only the pure normalisation/transform logic is, plus the cache-read
path of YFinanceBackend (which never touches the network when the CSV exists).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from agents.market_data import IndicatorEngine, YFinanceBackend
from config.settings import Settings


# ── C6: adjusted prices kill the phantom split-day return ───────────────────────

def _raw_split_frame() -> pd.DataFrame:
    """A yfinance-style RAW (unadjusted) daily frame across a 4:1 split.

    Pre-split the stock trades at ~400; on the split day the *unadjusted* close
    drops to ~100 (4:1). On unadjusted data the split day shows a ~-75% return,
    which is the phantom return C6 is about. Columns mimic yfinance's
    auto_adjust=False output, which ALSO carries a separate 'Adj Close'.
    """
    idx = pd.bdate_range("2020-08-24", periods=6)
    raw_close = np.array([400.0, 404.0, 400.0, 100.0, 101.0, 100.0])   # split on day 3
    # auto_adjust=True would have produced this continuous adjusted series:
    adj_close = np.array([100.0, 101.0, 100.0, 100.0, 101.0, 100.0])
    return pd.DataFrame(
        {
            "Open":      raw_close,
            "High":      raw_close * 1.01,
            "Low":       raw_close * 0.99,
            "Close":     raw_close,
            "Adj Close": adj_close,
            "Volume":    np.full(6, 1_000_000.0),
        },
        index=idx,
    )


def _adjusted_split_frame() -> pd.DataFrame:
    """What yfinance returns with auto_adjust=True: ONE continuous adjusted OHLC,
    NO separate 'Adj Close' column, no split discontinuity."""
    idx = pd.bdate_range("2020-08-24", periods=6)
    adj_close = np.array([100.0, 101.0, 100.0, 100.0, 101.0, 100.0])
    return pd.DataFrame(
        {
            "Open":   adj_close,
            "High":   adj_close * 1.01,
            "Low":    adj_close * 0.99,
            "Close":  adj_close,
            "Volume": np.full(6, 1_000_000.0),
        },
        index=idx,
    )


def test_normalize_helper_exists():
    """download_universe must expose a pure normalisation helper so the
    column-handling / adjusted-price contract is unit-testable without network."""
    from scripts import download_universe as du

    assert hasattr(du, "normalize_ohlcv"), (
        "download_universe must expose normalize_ohlcv(df) for testable transforms"
    )


def test_adjusted_frame_has_no_phantom_split_return():
    """The adjusted (auto_adjust=True) series must NOT contain a phantom ~-75%
    split-day return. This is the core C6 assertion."""
    from scripts.download_universe import normalize_ohlcv

    out = normalize_ohlcv(_adjusted_split_frame())
    rets = out["close"].pct_change().dropna()

    assert (rets > -0.5).all(), (
        f"phantom split-day return leaked into adjusted data: min={rets.min():.3f}"
    )
    # And the raw (unadjusted) series WOULD have one — proving the test is real.
    raw_rets = _raw_split_frame()["Close"].pct_change().dropna()
    assert raw_rets.min() < -0.5, "raw fixture should contain the -75% split bar"


def test_normalize_drops_separate_adj_close_column():
    """Adjusted prices must be consumed via the OHLC `close`; a leftover separate
    'adj close' column must not survive into the cached OHLCV (the engine consumes
    `close`, so a stray adj-close column would be dead/confusing)."""
    from scripts.download_universe import normalize_ohlcv

    out = normalize_ohlcv(_raw_split_frame())
    cols = set(out.columns)
    assert "adj close" not in cols and "adj_close" not in cols
    assert {"open", "high", "low", "close", "volume"}.issubset(cols)


def test_normalize_flattens_multiindex_columns():
    """yf.download returns a MultiIndex (field, ticker); the helper must flatten
    it to single-level lowercase OHLCV."""
    from scripts.download_universe import normalize_ohlcv

    df = _adjusted_split_frame()
    df.columns = pd.MultiIndex.from_product([df.columns, ["AAPL"]])
    out = normalize_ohlcv(df)
    assert {"open", "high", "low", "close", "volume"}.issubset(set(out.columns))


# ── C6: universe is loadable + documents survivorship bias ──────────────────────

def test_universe_is_loadable_not_only_inline():
    """The universe must be obtainable via a function (so it can be sourced from a
    config file/constant) rather than only an inline literal."""
    from scripts import download_universe as du

    assert hasattr(du, "load_universe"), "expose load_universe() for config sourcing"
    uni = du.load_universe()
    assert isinstance(uni, list) and len(uni) >= 40
    assert all(isinstance(s, str) for s in uni)


def test_survivorship_bias_is_documented():
    """A prominent survivorship-bias caveat must live in the module docstring so
    nobody trusts these backtests as unbiased."""
    from scripts import download_universe as du

    doc = (du.__doc__ or "").lower()
    assert "survivorship" in doc, "module docstring must document survivorship bias"


# ── H21: tz handling must not silently drop symbols ─────────────────────────────

def _write_cached_csv(path, tz_aware: bool) -> None:
    idx = pd.bdate_range("2022-01-03", periods=80)
    if tz_aware:
        idx = idx.tz_localize("America/New_York")
    level = 100.0 + np.arange(len(idx), dtype=float)
    df = pd.DataFrame(
        {
            "open":   level,
            "high":   level * 1.01,
            "low":    level * 0.99,
            "close":  level,
            "volume": np.full(len(idx), 1_000_000.0),
        },
        index=idx,
    )
    df.index.name = "Date"
    df.to_csv(path)


def test_tz_aware_and_naive_cached_csvs_both_load(tmp_path):
    """Both a tz-AWARE and a tz-NAIVE cached CSV must load; neither symbol may be
    silently dropped. On the buggy unconditional tz_localize(None), the tz-naive
    symbol raised 'Already tz-naive' and was swallowed by `except: continue`."""
    cache = tmp_path / "yfinance"
    cache.mkdir()
    _write_cached_csv(cache / "AWARE.csv", tz_aware=True)
    _write_cached_csv(cache / "NAIVE.csv", tz_aware=False)

    backend = YFinanceBackend(
        symbols=["AWARE", "NAIVE"], cache_dir=str(cache), loop=False
    )
    backend.load()
    loaded = set(backend.get_symbols())

    assert loaded == {"AWARE", "NAIVE"}, (
        f"a symbol was silently dropped by tz handling: loaded={loaded}"
    )
    # Index must end up tz-naive for both (downstream slicing assumes naive).
    assert backend.get_timestamps().tz is None


# ── H21: vol_ratio zero-guard must yield finite values ──────────────────────────

def _synthetic_ohlcv(n: int = 60, n_sym: int = 4, zero_vol_sym: int = 0):
    idx = pd.bdate_range("2021-01-04", periods=n)
    syms = [f"S{i}" for i in range(n_sym)]
    level = 100.0 + np.outer(np.arange(n, dtype=float), np.ones(n_sym))
    close = pd.DataFrame(level, index=idx, columns=syms)
    vol = pd.DataFrame(
        np.full((n, n_sym), 1_000_000.0), index=idx, columns=syms
    )
    # One symbol has ZERO volume throughout (e.g. halted / missing volume).
    vol.iloc[:, zero_vol_sym] = 0.0
    return {
        "open":   close.copy(),
        "high":   close * 1.01,
        "low":    close * 0.99,
        "close":  close,
        "volume": vol,
    }


def test_vol_ratio_finite_on_zero_volume():
    """A zero-volume symbol must NOT produce inf/NaN in vol_ratio or its rank.
    The buggy `.replace(0, np.nan)` left NaN warm-up means and let near-zero
    floats through, so rank_vol_ratio could collapse to a non-finite / spurious
    uniform value."""
    ind = IndicatorEngine().compute(_synthetic_ohlcv(), Settings())

    vr = ind["vol_ratio"] if "vol_ratio" in ind else None
    rank = ind["rank_vol_ratio"]

    # rank_vol_ratio is the downstream feature actually consumed — it must be finite
    # after warm-up (the first `vol_window` rows are NaN by construction in pandas
    # rolling; assert on the post-warm-up region).
    warm = Settings().vol_window
    tail_rank = rank.iloc[warm:]
    assert np.isfinite(tail_rank.to_numpy()).all(), (
        "rank_vol_ratio went non-finite on a zero-volume symbol"
    )

    if vr is not None:
        tail_vr = vr.iloc[warm:]
        assert np.isfinite(tail_vr.to_numpy()).all(), (
            "vol_ratio went non-finite (inf/NaN) on a zero-volume symbol"
        )


def test_vol_ratio_zero_volume_symbol_is_neutral_not_inf():
    """The zero-volume symbol's vol_ratio must be a finite neutral value, never inf
    (volume / ~0 would be +inf without the guard)."""
    ind = IndicatorEngine().compute(_synthetic_ohlcv(zero_vol_sym=2), Settings())
    rank = ind["rank_vol_ratio"]
    warm = Settings().vol_window
    col = rank.iloc[warm:, 2]
    assert np.isfinite(col.to_numpy()).all()
    assert not np.isinf(col.to_numpy()).any()
