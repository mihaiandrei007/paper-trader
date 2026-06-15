"""
Cross-sectional strategies — rank symbols against the universe at each bar.

Per the published evidence (Jegadeesh-Titman 1993 momentum, Frazzini-Pedersen
2014 low-vol, Gu-Kelly-Xiu 2020 ML in finance), rank-based features are far
more stationary across regimes than absolute-value features. They are the
single highest-leverage feature transformation for multi-asset strategies.

These strategies all consume `features_df` (index=symbol, cols=indicator
snapshot at current bar) and rank cross-sectionally per call. Stateless;
no historical data needed beyond what's in features_df at this bar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from agents.signal_agent import BaseStrategy


def _rank_signal(
    score:       pd.Series,
    long_pct:    float,
    short_pct:   float,
    long_high:   bool = True,
) -> tuple[pd.Series, pd.Series]:
    """
    Rank `score` cross-sectionally; return (signal, confidence).
      long_high=True  → high rank gets +1 (e.g., momentum: high return = long)
      long_high=False → low  rank gets +1 (e.g., RSI reversion: low RSI = long)
    Confidence = rank distance from median, normalized to [0,1].
    """
    score = score.dropna()
    if len(score) < 4:
        return (pd.Series(dtype=int), pd.Series(dtype=float))
    rank_pct = score.rank(pct=True)
    signal = pd.Series(0, index=score.index, dtype=int)
    if long_high:
        signal[rank_pct >= (1.0 - long_pct)] =  1
        signal[rank_pct <=  short_pct]       = -1
    else:
        signal[rank_pct <=  long_pct]        =  1
        signal[rank_pct >= (1.0 - short_pct)] = -1
    confidence = ((rank_pct - 0.5).abs() / 0.5).clip(upper=1.0).fillna(0.0)
    confidence = confidence.where(signal != 0, other=0.0)
    return signal, confidence


def _empty_for(features_df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "signal":     pd.Series(0,   index=features_df.index, dtype=int),
        "confidence": pd.Series(0.0, index=features_df.index, dtype=float),
    })


class CrossSectionalRSIReversion(BaseStrategy):
    """
    Long bottom quintile RSI (oversold), short top quintile (overbought).
    Cross-sectional mean-reversion on RSI: trade against extreme RSI ranks.
    """

    def __init__(self, long_pct: float = 0.20, short_pct: float = 0.20,
                 min_symbols: int = 4) -> None:
        self.long_pct    = long_pct
        self.short_pct   = short_pct
        self.min_symbols = min_symbols

    def generate(self, _t, features_df, _portfolio_state=None):
        f = features_df
        if len(f) < self.min_symbols or "rsi" not in f.columns:
            return _empty_for(f)
        sig, conf = _rank_signal(f["rsi"], self.long_pct, self.short_pct,
                                 long_high=False)
        return pd.DataFrame({
            "signal":     sig.reindex(f.index, fill_value=0),
            "confidence": conf.reindex(f.index, fill_value=0.0),
        })


class CrossSectionalLowVol(BaseStrategy):
    """
    Long bottom quintile by volatility, short top.
    Frazzini-Pedersen (2014) "Betting Against Beta" — low-vol stocks
    deliver risk-adjusted alpha across markets.
    """

    def __init__(self, long_pct: float = 0.20, short_pct: float = 0.20,
                 min_symbols: int = 4) -> None:
        self.long_pct    = long_pct
        self.short_pct   = short_pct
        self.min_symbols = min_symbols

    def generate(self, _t, features_df, _portfolio_state=None):
        f = features_df
        if len(f) < self.min_symbols or "volatility" not in f.columns:
            return _empty_for(f)
        sig, conf = _rank_signal(f["volatility"], self.long_pct, self.short_pct,
                                 long_high=False)
        return pd.DataFrame({
            "signal":     sig.reindex(f.index, fill_value=0),
            "confidence": conf.reindex(f.index, fill_value=0.0),
        })


class CrossSectionalMACDDivergence(BaseStrategy):
    """
    Cross-sectional MACD-vs-signal divergence ranking.
    Long top quintile (most bullish MACD divergence above signal),
    short bottom quintile (most bearish below signal).
    """

    def __init__(self, long_pct: float = 0.20, short_pct: float = 0.20,
                 min_symbols: int = 4) -> None:
        self.long_pct    = long_pct
        self.short_pct   = short_pct
        self.min_symbols = min_symbols

    def generate(self, _t, features_df, _portfolio_state=None):
        f = features_df
        needed = ("macd", "macd_signal")
        if len(f) < self.min_symbols or not all(c in f.columns for c in needed):
            return _empty_for(f)
        divergence = f["macd"] - f["macd_signal"]
        sig, conf  = _rank_signal(divergence, self.long_pct, self.short_pct,
                                  long_high=True)
        return pd.DataFrame({
            "signal":     sig.reindex(f.index, fill_value=0),
            "confidence": conf.reindex(f.index, fill_value=0.0),
        })


class CrossSectionalReturnMomentum(BaseStrategy):
    """
    Jegadeesh-Titman relative momentum on TRUE lookback returns.

    Score = ret_60d − ret_5d: 3-month momentum, skipping the most recent week
    to sidestep the short-term reversal effect (the daily-scale analog of the
    classic 12-2 momentum construction). Long the top quintile, short the
    bottom quintile, flat in between.

    This replaces the SMA-gap proxy that CrossSectionalMomentumStrategy uses —
    actual lookback returns are the textbook momentum input and need the
    ret_5d / ret_60d columns added to IndicatorEngine (falls back to ret_20d
    during the first 60 warmup bars of a window, then to flat if neither
    column exists, so it degrades gracefully on old feature pipelines).
    """

    def __init__(self, long_pct: float = 0.20, short_pct: float = 0.20,
                 min_symbols: int = 4) -> None:
        self.long_pct    = long_pct
        self.short_pct   = short_pct
        self.min_symbols = min_symbols

    def generate(self, _t, features_df, _portfolio_state=None):
        f = features_df

        if "ret_60d" in f.columns and f["ret_60d"].notna().sum() >= self.min_symbols:
            skip  = f["ret_5d"].fillna(0.0) if "ret_5d" in f.columns else 0.0
            score = f["ret_60d"] - skip
        elif "ret_20d" in f.columns and f["ret_20d"].notna().sum() >= self.min_symbols:
            score = f["ret_20d"]              # early-window fallback
        else:
            return _empty_for(f)

        sig, conf = _rank_signal(score, self.long_pct, self.short_pct,
                                 long_high=True)
        return pd.DataFrame({
            "signal":     sig.reindex(f.index, fill_value=0),
            "confidence": conf.reindex(f.index, fill_value=0.0),
        })


class BreadthRegimeFilter(BaseStrategy):
    """
    Risk-on / risk-off regime filter.
    Compute breadth = fraction of universe with close > sma_short.
      breadth >= threshold (risk-on)  → long the top long_pct by sma_gap
      breadth <  threshold (risk-off) → flat (no trades)

    This is a regime-conditional momentum strategy. Filters out the
    "buy in falling market" mistake the pure momentum strategy makes.
    """

    def __init__(self, threshold: float = 0.55, long_pct: float = 0.25,
                 min_symbols: int = 4) -> None:
        self.threshold   = threshold
        self.long_pct    = long_pct
        self.min_symbols = min_symbols

    def generate(self, _t, features_df, _portfolio_state=None):
        f = features_df
        needed = ("close", "sma_short", "sma_long")
        if len(f) < self.min_symbols or not all(c in f.columns for c in needed):
            return _empty_for(f)

        # Breadth: fraction of universe trading above its short SMA
        breadth = (f["close"] > f["sma_short"]).mean()

        if breadth < self.threshold:
            return _empty_for(f)   # risk-off → stay flat

        # Risk-on: long top long_pct by SMA gap (momentum)
        sma_long_safe = f["sma_long"].replace(0, np.nan)
        sma_gap       = (f["sma_short"] - sma_long_safe) / sma_long_safe
        sig, conf     = _rank_signal(sma_gap, self.long_pct, 0.0,
                                     long_high=True)   # only longs
        return pd.DataFrame({
            "signal":     sig.reindex(f.index, fill_value=0),
            "confidence": conf.reindex(f.index, fill_value=0.0),
        })
