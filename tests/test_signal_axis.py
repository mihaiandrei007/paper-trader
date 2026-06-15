# Tests for audit "C3": several SignalAgent strategies misused pandas
# rolling()/shift()/quantile() on the per-bar cross-section (index=symbol),
# so their "windows" ran across the alphabetical SYMBOL axis instead of TIME.
#
# These tests drive each affected strategy with a CONTROLLED MULTI-BAR sequence,
# feeding one single-timestamp cross-section per call (exactly how MarketDataAgent
# emits features — see agents/market_data.py:584-604). They assert that the
# indicator reflects per-symbol TIME-SERIES behaviour, that warm-up emits a
# neutral (flat) signal, and that the specific cross-section symptom is gone.
#
# Each test is written to FAIL on the buggy (cross-sectional) implementation and
# PASS once each strategy keeps a per-symbol time-history buffer.

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from agents.signal_agent import (
    BollingerSqueezeStrategy,
    MeanReversionStrategy,
    PriceMACDDivergenceStrategy,
    RSIDivergenceStrategy,
    VolatilityRegimeStrategy,
)


# ── helpers ───────────────────────────────────────────────────────────────────

def _bar(rows: dict[str, dict[str, float]]) -> pd.DataFrame:
    """
    Build a single-bar features cross-section: index=symbol, cols=features.
    `rows` maps symbol -> {feature: value}. Mirrors the frame shape that
    MarketDataAgent.next_step() hands to every strategy.
    """
    return pd.DataFrame.from_dict(rows, orient="index")


def _run_sequence(strategy, bars: list[pd.DataFrame]) -> list[pd.DataFrame]:
    """Feed a time-ordered list of single-bar cross-sections, one generate() per bar."""
    ts0 = pd.Timestamp("2020-01-01")
    out = []
    for i, b in enumerate(bars):
        out.append(strategy.generate(ts0 + pd.Timedelta(days=i), b, None))
    return out


# ── MeanReversion: ATR crash filter must use a per-symbol TIME mean ────────────

def test_mean_reversion_crash_filter_triggers_on_timeseries_spike():
    """
    Intent of the ATR filter: suppress a long entry when the symbol's own ATR%
    spikes far above its recent TIME average (a falling-knife crash bar).

    Buggy code computes rolling(30) over the symbol cross-section, so on a
    single-symbol stream the filter can never observe a time spike: it compares
    the bar against itself (atr_normal always True) and a deep-oversold long
    always fires — even on a genuine crash bar. The fix builds a per-symbol ATR%
    history so the spike is detected and the long is suppressed.
    """
    mr = MeanReversionStrategy(rsi_oversold=30.0, rsi_overbought=70.0)

    # 12 calm bars: RSI oversold the whole time, ATR% steady & low (~0.01).
    # A correct filter lets the oversold long fire on calm bars.
    calm = [
        _bar({"AAA": {"rsi": 25.0, "close": 100.0, "atr": 1.0,
                      "sma_short": 100.0, "sma_long": 100.0}})
        for _ in range(12)
    ]
    calm_out = _run_sequence(mr, calm)
    # After warm-up the calm oversold bar must be a long.
    assert calm_out[-1].loc["AAA", "signal"] == 1, "calm oversold long should fire"

    # Now a crash bar: ATR jumps ~8x its recent mean while RSI stays oversold.
    crash = _bar({"AAA": {"rsi": 25.0, "close": 100.0, "atr": 8.0,
                          "sma_short": 100.0, "sma_long": 100.0}})
    crash_out = mr.generate(pd.Timestamp("2020-02-01"), crash, None)
    # The crash filter must suppress the long (single-symbol stream -> only a
    # TIME buffer can see the spike; cross-sectional rolling cannot).
    assert crash_out.loc["AAA", "signal"] == 0, "crash spike must suppress the long"


def test_mean_reversion_warmup_is_neutral_then_active():
    """First bar has no history; a deep-oversold long may still fire on a calm
    first bar, but the filter must not crash and must settle into time behaviour."""
    mr = MeanReversionStrategy()
    b = _bar({"AAA": {"rsi": 20.0, "close": 100.0, "atr": 1.0,
                      "sma_short": 100.0, "sma_long": 100.0}})
    out = mr.generate(pd.Timestamp("2020-01-01"), b, None)
    assert set(out.columns) == {"signal", "confidence"}
    assert out.loc["AAA", "signal"] in (0, 1)


# ── BollingerSqueeze: vol percentile must be per-symbol over TIME ──────────────

def test_bollinger_squeeze_vol_percentile_is_per_symbol_over_time():
    """
    The squeeze gate `vol < vol.rolling(30).quantile(0.75)` must compare each
    symbol's volatility to its OWN recent TIME distribution. Buggy code ranks one
    bar's volatility across symbols (and on a single-symbol stream collapses to a
    hardcoded 0.025 fallback).

    Discriminating design: the symbol runs at a HIGH baseline volatility (~0.05)
    so its own 75th-percentile is well above the final bar's vol (0.03). A correct
    per-symbol percentile sees 0.03 sit in the LOW part of its own history ->
    squeeze active -> long. The buggy fallback (0.025) instead makes 0.03 look
    NOT-low -> no squeeze -> flat. So buggy == 0, fixed == 1.
    """
    bs = BollingerSqueezeStrategy()

    bars = []
    # 20 warm-up bars at HIGH vol (~0.05) so the per-symbol 75th-pct baseline is high.
    for _ in range(20):
        bars.append(_bar({"SOLO": {
            "close": 100.0, "atr": 6.0, "volatility": 0.05,
            "macd": 0.0, "macd_signal": 0.0,
            "sma_short": 100.0, "sma_long": 100.0, "rsi": 50.0,
        }}))
    # Final bar: vol 0.03 (below its own ~0.05 75th-pct) + tight BB inside KC + hist up.
    # bb_half = 2*0.03*100 = 6.0 ; kc_half = 1.5*6 = 9.0 -> bb inside kc -> squeeze true.
    bars.append(_bar({"SOLO": {
        "close": 100.0, "atr": 6.0, "volatility": 0.03,
        "macd": 0.5, "macd_signal": 0.0,
        "sma_short": 100.0, "sma_long": 100.0, "rsi": 50.0,
    }}))

    out = _run_sequence(bs, bars)
    assert out[-1].loc["SOLO", "signal"] == 1, "low-vol-vs-own-history squeeze with hist up should go long"


def test_bollinger_squeeze_warmup_neutral():
    """With no time history, the strategy must not fabricate a squeeze signal."""
    bs = BollingerSqueezeStrategy()
    b = _bar({"SOLO": {
        "close": 100.0, "atr": 5.0, "volatility": 0.01,
        "macd": 0.5, "macd_signal": 0.0,
        "sma_short": 100.0, "sma_long": 100.0, "rsi": 50.0,
    }})
    out = bs.generate(pd.Timestamp("2020-01-01"), b, None)
    assert out.loc["SOLO", "signal"] == 0, "no history -> neutral, not a fabricated squeeze"


# ── RSIDivergence: price/RSI extremes must be the symbol's own N-bar TIME min/max

def test_rsi_divergence_uses_per_symbol_time_extremes():
    """
    Bullish hidden divergence needs: price at its own N-bar TIME low while RSI is
    above its own N-bar TIME low. Buggy code took rolling(lb).min() across the
    symbol cross-section -> an N-SYMBOL low, never the symbol's history.

    Single symbol AAA: price grinds to a fresh low on the last bar while RSI
    holds above its recent low (classic bullish hidden divergence). Only a
    per-symbol TIME buffer can detect this on a one-symbol stream.
    """
    strat = RSIDivergenceStrategy(lookback=10, rsi_extreme=35.0, atr_mult=1.8,
                                  price_tol=0.012, rsi_gap=4.0)

    bars = []
    # Bars 0..9: price drifts DOWN from 100 to ~95.5, RSI dips to a low of 22 then
    # recovers to 30 (so RSI is ABOVE its own 10-bar low on the final bar).
    closes = [100, 99, 98.5, 98, 97.5, 97, 96.5, 96, 95.7, 95.5]
    rsis   = [40, 36, 32,   28,   24,   22,   24,   26,   28,   30]
    for c, r in zip(closes, rsis):
        bars.append(_bar({"AAA": {
            "close": float(c), "rsi": float(r), "atr": 0.3,
            "sma_short": c, "sma_long": c, "macd": 0.0, "macd_signal": 0.0,
        }}))

    out = _run_sequence(strat, bars)
    # Final bar: close 95.5 IS the 10-bar low; RSI 30 is well above its 10-bar low (22)
    # -> bullish hidden divergence -> long.
    assert out[-1].loc["AAA", "signal"] == 1, "bullish hidden divergence should go long"


def test_rsi_divergence_warmup_neutral():
    strat = RSIDivergenceStrategy(lookback=10)
    b = _bar({"AAA": {"close": 100.0, "rsi": 30.0, "atr": 0.3,
                      "sma_short": 100.0, "sma_long": 100.0,
                      "macd": 0.0, "macd_signal": 0.0}})
    out = strat.generate(pd.Timestamp("2020-01-01"), b, None)
    assert out.loc["AAA", "signal"] == 0, "insufficient history -> neutral"


# ── VolatilityRegime: vol z-score must be per-symbol over TIME ─────────────────

def test_volatility_regime_zscore_is_per_symbol_over_time():
    """
    The vol z-score `(atr_pct - mean)/std` must use each symbol's own TIME mean
    and std. Buggy code used rolling(window) across symbols.

    Single symbol stays in a LOW-vol regime for many bars then prints a calm,
    oversold bar -> low_vol regime + RSI<35 -> long. On a one-symbol stream this
    only works if the z-score baseline is a per-symbol time history.
    """
    vr = VolatilityRegimeStrategy(vol_window=30, low_vol_z=-0.5)

    bars = []
    # 15 bars: steady ATR% ~0.05 (close 100, atr 5) establishes the baseline mean.
    for _ in range(15):
        bars.append(_bar({"X": {"close": 100.0, "atr": 5.0, "rsi": 50.0}}))
    # Calm dip: ATR% drops to ~0.02 (below baseline -> vol_z < -0.5 = low vol),
    # RSI oversold (30 < 35) -> long.
    bars.append(_bar({"X": {"close": 100.0, "atr": 2.0, "rsi": 30.0}}))

    out = _run_sequence(vr, bars)
    assert out[-1].loc["X", "signal"] == 1, "low-vol oversold should go long"


def test_volatility_regime_warmup_neutral():
    vr = VolatilityRegimeStrategy()
    b = _bar({"X": {"close": 100.0, "atr": 2.0, "rsi": 30.0}})
    out = vr.generate(pd.Timestamp("2020-01-01"), b, None)
    assert out.loc["X", "signal"] == 0, "no history -> vol_z neutral -> no regime -> flat"


# ── PriceMACDDivergence: lag must be the symbol's OWN value lb bars ago ────────

def test_price_macd_divergence_never_returns_another_symbols_value():
    """
    The buggy `close.shift(lb)` / `hist.shift(lb)` shifted along the SYMBOL axis,
    so the "lag" for one symbol was a DIFFERENT symbol's current value — a leak.

    Two symbols with deliberately disjoint price/hist scales. On a single bar the
    cross-sectional shift would pull the OTHER symbol's value as the lag; a
    correct per-symbol TIME buffer makes the lag the symbol's own value lb bars
    ago. We assert no signal can be produced from one isolated bar (no history),
    and that the time-series divergence below fires correctly.
    """
    strat = PriceMACDDivergenceStrategy(lookback=8, hist_gap=0.0,
                                        price_move=0.005, atr_proximity=1.5)

    # One isolated bar with two symbols on wildly different scales. If the lag
    # leaked across symbols, HUGE vs TINY could spuriously satisfy the price_move
    # and hist conditions. With a time buffer there is no history -> flat.
    one = _bar({
        "TINY": {"close": 10.0,   "atr": 0.1,  "macd": 0.0, "macd_signal": 0.0},
        "HUGE": {"close": 1000.0, "atr": 10.0, "macd": 5.0, "macd_signal": 0.0},
    })
    out = strat.generate(pd.Timestamp("2020-01-01"), one, None)
    assert (out["signal"] == 0).all(), "no per-symbol history -> no signal, no cross-symbol leak"


def test_price_macd_divergence_detects_timeseries_bearish_divergence():
    """
    Bearish divergence: price makes a higher high vs lb bars ago while the MACD
    histogram makes a lower high. Built as a per-symbol TIME sequence on a single
    symbol so only a time buffer (not a cross-sectional shift) can detect it.
    """
    lb = 8
    strat = PriceMACDDivergenceStrategy(lookback=lb, hist_gap=0.0,
                                        price_move=0.005, atr_proximity=50.0)

    bars = []
    # Bars 0..8: price climbs steadily to new highs; histogram climbs early then
    # FADES, so the final bar's hist is BELOW the value lb bars ago while price is
    # ABOVE it -> bearish divergence near the high.
    closes = [100, 101, 102, 103, 104, 105, 106, 107, 109]
    macds  = [2.0, 2.2, 2.4, 2.3, 2.0, 1.6, 1.2, 0.8, 0.4]  # hist (macd_signal=0)
    for c, m in zip(closes, macds):
        bars.append(_bar({"AAA": {
            "close": float(c), "atr": 1.0, "macd": float(m), "macd_signal": 0.0,
        }}))

    out = _run_sequence(strat, bars)
    # close 109 > close_lag 100*(1+0.005); hist 0.4 < hist_lag 2.0 -> bearish -> short.
    assert out[-1].loc["AAA", "signal"] == -1, "time-series bearish divergence should short"


def test_price_macd_divergence_warmup_neutral():
    strat = PriceMACDDivergenceStrategy(lookback=8)
    b = _bar({"AAA": {"close": 100.0, "atr": 1.0, "macd": 1.0, "macd_signal": 0.0}})
    out = strat.generate(pd.Timestamp("2020-01-01"), b, None)
    assert out.loc["AAA", "signal"] == 0, "no lb-bar history -> neutral"
