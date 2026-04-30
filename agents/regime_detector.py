# STATUS: COMPLETE
#
# RegimeDetectorAgent — classifies market regime from features each bar.
# Rule-based (no ML dependency) using rolling return, volatility, and breadth.
# Output consumed by SignalAgent (exploration rate) and TeacherAgent (risk scaling).

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class RegimeState:
    regime:          str    # BULL | BEAR | SIDEWAYS | HIGH_VOL | CRISIS
    confidence:      float  # 0.0–1.0
    volatility_z:    float  # current vol as z-score vs 60-bar mean
    trend_strength:  float  # normalised slope of equal-weight index
    breadth:         float  # fraction of symbols above their sma_long


class RegimeDetectorAgent:
    """
    Detects market regime from a features DataFrame (index=symbol, cols=features).
    Stateful — maintains a 60-bar rolling history of cross-sectional ATR% to
    compute a proper vol z-score (current bar vs historical mean/std).

    Rules (in priority order):
      CRISIS   : volatility_z > 2.5  OR  breadth < 0.15
      BULL     : trend_strength > 0.02 AND breadth > 0.55
      BEAR     : trend_strength < -0.02 AND breadth < 0.45
      HIGH_VOL : volatility_z > 1.2
      SIDEWAYS : otherwise
    """

    VOL_WINDOW = 60   # bars of ATR% history for z-score baseline

    def __init__(self) -> None:
        # Rolling buffer of cross-sectional mean ATR% — one entry per bar
        self._atr_history: list[float] = []

    def detect(self, features_df: pd.DataFrame) -> RegimeState:
        if features_df.empty:
            return RegimeState("SIDEWAYS", 0.0, 0.0, 0.0, 0.5)

        # Breadth: fraction of symbols where sma_short > sma_long
        breadth = 0.5
        if "sma_short" in features_df.columns and "sma_long" in features_df.columns:
            valid = features_df[["sma_short", "sma_long"]].dropna()
            if not valid.empty:
                breadth = float((valid["sma_short"] > valid["sma_long"]).mean())

        # Volatility z-score: compare current bar's cross-sectional mean ATR%
        # against the rolling 60-bar historical mean/std (fix: was comparing mean to itself)
        vol_z = 0.0
        if "atr" in features_df.columns and "close" in features_df.columns:
            atr_pct = (features_df["atr"] / features_df["close"].replace(0, np.nan)).dropna()
            if not atr_pct.empty:
                current_mean_atr = float(atr_pct.mean())
                self._atr_history.append(current_mean_atr)
                if len(self._atr_history) > self.VOL_WINDOW:
                    self._atr_history.pop(0)
                if len(self._atr_history) >= 10:   # need some history first
                    hist = np.array(self._atr_history[:-1])  # exclude current bar
                    hist_mean = float(hist.mean())
                    hist_std  = float(hist.std()) + 1e-9
                    vol_z = (current_mean_atr - hist_mean) / hist_std

        # Trend strength: mean RSI normalised to [-1, +1]
        trend_strength = 0.0
        if "rsi" in features_df.columns:
            mean_rsi = float(features_df["rsi"].dropna().mean())
            trend_strength = (mean_rsi - 50.0) / 50.0  # +1 = all overbought, -1 = all oversold

        # Classify
        # BEAR breadth threshold raised to 0.50 (median): half symbols in downtrend
        # is sufficient evidence of a bear regime. Previous 0.45 threshold caused the
        # gradual-bear scenario (breadth ≈ 0.45-0.50) to be misclassified as SIDEWAYS
        # for the first 40-60 bars, triggering MR-dominant weights that go LONG.
        # Secondary: deep oversold (trend_strength < -0.20) overrides breadth check.
        if vol_z > 2.5 or breadth < 0.15:
            regime, conf = "CRISIS",   min(1.0, 0.6 + abs(vol_z) * 0.1)
        elif trend_strength > 0.08 and breadth > 0.55:
            regime, conf = "BULL",     min(1.0, 0.5 + trend_strength)
        elif trend_strength < -0.08 and (breadth < 0.50 or trend_strength < -0.20):
            regime, conf = "BEAR",     min(1.0, 0.5 + abs(trend_strength))
        elif vol_z > 1.2:
            regime, conf = "HIGH_VOL", min(1.0, 0.4 + vol_z * 0.15)
        else:
            regime, conf = "SIDEWAYS", 0.6

        return RegimeState(
            regime         = regime,
            confidence     = round(conf, 3),
            volatility_z   = round(vol_z, 3),
            trend_strength = round(trend_strength, 3),
            breadth        = round(breadth, 3),
        )
