# STATUS: COMPLETE (Session 7)
#
# Responsibilities:
#   - Score every symbol in the universe each bar using a composite signal
#   - Rank symbols and return the top-N picks with reasoning
#   - Plug into the orchestrator's _step() before risk/execution
#
# Scoring formula (all normalised to 0-1, then weighted):
#   momentum   (30%) — distance of sma_short above sma_long (crossover strength)
#   rsi_room   (25%) — how far RSI is from overbought (buy headroom)
#   volatility (20%) — moderate ATR preferred (not too flat, not too crazy)
#   trend      (15%) — price above sma_long (basic trend filter)
#   macd       (10%) — MACD line above signal line
#
# Interface:
#   selector = StockSelectorAgent(top_n=5)
#   picks = selector.score(features_df)   # -> list[StockPick]

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class StockPick:
    """A single ranked stock recommendation."""
    rank:       int
    symbol:     str
    score:      float       # composite 0-1 score
    signal:     int         # 1=buy, 0=hold, -1=sell
    momentum:   float       # normalised momentum component
    rsi_room:   float       # normalised RSI headroom
    reason:     str         # human-readable explanation


class StockSelectorAgent:
    """
    Scores all symbols each bar and returns the top-N picks.

    All scoring is vectorised across the full universe — no per-symbol loops.
    Scores are normalised cross-sectionally so the ranking is always relative
    to the current universe, not absolute thresholds.
    """

    # Component weights (must sum to 1.0)
    W_MOMENTUM   = 0.30
    W_RSI_ROOM   = 0.25
    W_VOLATILITY = 0.20
    W_TREND      = 0.15
    W_MACD       = 0.10

    def __init__(
        self,
        top_n:           int   = 5,
        rsi_overbought:  float = 70.0,
        rsi_oversold:    float = 30.0,
        vol_sweet_spot:  float = 0.015,   # target daily volatility (1.5%)
    ) -> None:
        self.top_n          = top_n
        self._rsi_ob        = rsi_overbought
        self._rsi_os        = rsi_oversold
        self._vol_target    = vol_sweet_spot

    # ── Public interface ──────────────────────────────────────────────────────

    def score(self, features_df: pd.DataFrame) -> list[StockPick]:
        """
        Score and rank all symbols in features_df.
        Returns top_n StockPick objects sorted best → worst.
        Symbols with NaN indicators are excluded.
        """
        df = features_df.copy()

        required = {"sma_short", "sma_long", "rsi", "macd", "macd_signal",
                    "atr", "volatility", "close"}
        missing = required - set(df.columns)
        if missing:
            return []

        # Drop rows where any key indicator is NaN
        df = df[df[list(required)].notna().all(axis=1)]
        if df.empty:
            return []

        scores = pd.DataFrame(index=df.index)

        # ── Component 1: Momentum (sma_short > sma_long gap) ──────────────
        sma_gap = (df["sma_short"] - df["sma_long"]) / df["sma_long"].replace(0, np.nan)
        scores["momentum"] = self._normalise(sma_gap)

        # ── Component 2: RSI headroom (distance from overbought) ──────────
        rsi_room = (self._rsi_ob - df["rsi"]).clip(lower=0) / self._rsi_ob
        scores["rsi_room"] = self._normalise(rsi_room)

        # ── Component 3: Volatility sweet-spot ────────────────────────────
        # Score peaks at vol_target, drops off on both sides
        vol       = df["volatility"].fillna(0.0)
        vol_score = 1.0 - (vol - self._vol_target).abs() / (self._vol_target + 1e-9)
        scores["volatility"] = self._normalise(vol_score.clip(lower=0))

        # ── Component 4: Trend (price above long SMA) ─────────────────────
        trend = ((df["close"] - df["sma_long"]) / df["sma_long"].replace(0, np.nan)).clip(lower=0)
        scores["trend"] = self._normalise(trend)

        # ── Component 5: MACD above signal ────────────────────────────────
        macd_diff = df["macd"] - df["macd_signal"]
        scores["macd"] = self._normalise(macd_diff)

        # ── Composite score ────────────────────────────────────────────────
        composite = (
            scores["momentum"]   * self.W_MOMENTUM   +
            scores["rsi_room"]   * self.W_RSI_ROOM   +
            scores["volatility"] * self.W_VOLATILITY +
            scores["trend"]      * self.W_TREND       +
            scores["macd"]       * self.W_MACD
        )

        top = composite.nlargest(self.top_n)

        picks: list[StockPick] = []
        for rank, (sym, s) in enumerate(top.items(), start=1):
            rsi_val = float(df.at[sym, "rsi"])
            mom_val = float(scores.at[sym, "momentum"])
            gap_pct = float(sma_gap.at[sym]) * 100 if sym in sma_gap.index else 0.0

            # Derive a simple signal from the composite score
            if s >= 0.55 and rsi_val < self._rsi_ob:
                signal = 1
                reason = f"Strong momentum (+{gap_pct:.1f}% SMA gap), RSI {rsi_val:.0f}"
            elif s <= 0.30 or rsi_val > self._rsi_ob:
                signal = -1
                reason = f"Weak score ({s:.2f}), RSI {rsi_val:.0f}"
            else:
                signal = 0
                reason = f"Neutral — score {s:.2f}, RSI {rsi_val:.0f}"

            picks.append(StockPick(
                rank     = rank,
                symbol   = sym,
                score    = round(float(s), 4),
                signal   = signal,
                momentum = round(float(mom_val), 4),
                rsi_room = round(float(scores.at[sym, "rsi_room"]), 4),
                reason   = reason,
            ))

        return picks

    def best_symbol(self, features_df: pd.DataFrame) -> Optional[str]:
        """Return just the single best symbol, or None if no valid data."""
        picks = self.score(features_df)
        return picks[0].symbol if picks else None

    # ── Internal ──────────────────────────────────────────────────────────────

    @staticmethod
    def _normalise(s: pd.Series) -> pd.Series:
        """Min-max normalise a Series to [0, 1]. Returns 0.5 if all values equal."""
        lo, hi = s.min(), s.max()
        if hi - lo < 1e-12:
            return pd.Series(0.5, index=s.index)
        return (s - lo) / (hi - lo)
