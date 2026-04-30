# STATUS: COMPLETE
#
# AnalyticsResearchAgent — researches market analytics theory and generates
# theory-grounded teaching signals for the TeacherAgent's demo sessions.
#
# Implements 8 classical/quantitative trading theories, all vectorized:
#   1. RSI Divergence         — overbought/oversold with momentum
#   2. MACD Confluence        — crossover + histogram direction
#   3. Bollinger Mean-Rev     — z-score relative to SMA/ATR bands
#   4. SMA Trend Momentum     — short/long SMA alignment + slope
#   5. ATR Volatility Breakout— ATR expansion = directional breakout
#   6. Trend Exhaustion       — parabolic RSI => reversal signal
#   7. Wyckoff Accumulation   — low ATR + oversold = accumulation
#   8. Momentum Confluence    — RSI + MACD + SMA all agree
#
# Each theory returns (signal, confidence) per symbol as a pd.Series.
# Final output is a weighted vote across theories, weighted by scenario type.
#
# Integration with TeacherAgent:
#   - Instantiated once in TeacherAgent.__init__
#   - Called in _run_demo_episode to augment oracle signals
#   - Blended 40% research / 60% oracle for richer demos

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


# ── Theory weights per scenario type ─────────────────────────────────────────
# Map: scenario_type_str → {theory_name: weight}
# Weights are normalised internally — just relative importance.
SCENARIO_THEORY_WEIGHTS: dict[str, dict[str, float]] = {
    "BULL":           {"sma_trend": 0.25, "macd": 0.20, "momentum": 0.20, "price_roc": 0.15,
                       "trend_strength": 0.10, "rsi_div": 0.05, "exhaustion": 0.05},
    "BEAR":           {"rsi_div": 0.20, "exhaustion": 0.20, "macd_zero": 0.15, "rsi_gradient": 0.15,
                       "macd": 0.15, "sma_trend": 0.10, "bollinger": 0.05},
    "CRASH":          {"exhaustion": 0.30, "rsi_div": 0.25, "rsi_gradient": 0.20,
                       "bollinger": 0.15, "price_roc": 0.10},
    "RECOVERY":       {"wyckoff": 0.25, "bollinger": 0.20, "sma_bounce": 0.20,
                       "rsi_div": 0.15, "macd": 0.10, "vol_squeeze": 0.10},
    "SIDEWAYS":       {"bollinger": 0.30, "rsi_div": 0.25, "sma_bounce": 0.20,
                       "wyckoff": 0.15, "vol_squeeze": 0.10},
    "HIGH_VOL":       {"atr_breakout": 0.25, "vol_squeeze": 0.25, "exhaustion": 0.20,
                       "momentum": 0.15, "bollinger": 0.15},
    "CHOPPY":         {"bollinger": 0.30, "rsi_div": 0.25, "sma_bounce": 0.20,
                       "exhaustion": 0.15, "wyckoff": 0.10},
    "FLASH_CRASH":    {"exhaustion": 0.35, "rsi_gradient": 0.25, "rsi_div": 0.20,
                       "price_roc": 0.10, "wyckoff": 0.10},
    "PUMP_DUMP":      {"exhaustion": 0.30, "rsi_gradient": 0.25, "momentum": 0.20,
                       "price_roc": 0.15, "rsi_div": 0.10},
    "TREND_REVERSAL": {"exhaustion": 0.25, "macd_zero": 0.25, "rsi_gradient": 0.20,
                       "macd": 0.15, "rsi_div": 0.15},
    "ACCUMULATION":   {"wyckoff": 0.30, "vol_squeeze": 0.25, "bollinger": 0.20,
                       "sma_bounce": 0.15, "rsi_div": 0.10},
    "DISTRIBUTION":   {"exhaustion": 0.30, "wyckoff": 0.25, "trend_strength": 0.20,
                       "rsi_gradient": 0.15, "macd": 0.10},
    # CONSOLIDATION: tight range, very low vol — mean-reversion and volume-squeeze dominate
    "CONSOLIDATION":  {"bollinger": 0.30, "vol_squeeze": 0.25, "wyckoff": 0.20,
                       "rsi_div": 0.15, "sma_bounce": 0.10},
    # CRISIS: systemic sell-off — exhaustion + gradient agree on downside; wyckoff spots bottom
    "CRISIS":         {"exhaustion": 0.30, "rsi_gradient": 0.25, "rsi_div": 0.20,
                       "bollinger": 0.15, "wyckoff": 0.10},
    "DEFAULT":        {"rsi_div": 0.15, "macd": 0.15, "bollinger": 0.15, "sma_trend": 0.15,
                       "momentum": 0.15, "price_roc": 0.10, "macd_zero": 0.10, "trend_strength": 0.05},
}


@dataclass
class TheorySignal:
    """Output of a single theory for all symbols at one bar."""
    name:       str
    signal:     pd.Series   # index=symbol, values in {-1, 0, 1}
    confidence: pd.Series   # index=symbol, values in [0, 1]
    active:     bool = True  # False when theory lacks enough data


class AnalyticsResearchAgent:
    """
    Researches and applies 8 analytics theories to generate teaching signals
    for the TeacherAgent. Designed to augment oracle demos with theory-grounded
    rationale so the LearningAgent sees *why* trades make sense, not just *what*
    the optimal action was.

    All computation is vectorised over symbols — no per-symbol loops.
    """

    # Minimum bars of history before theories are considered reliable
    MIN_HISTORY = 30

    def __init__(self) -> None:
        # Use deque(maxlen=60) per column for O(1) append/pop
        self._history: dict[str, deque] = {}
        # Symbol names — set on first bar, used to label _hist() columns
        self._symbols: Optional[list] = None
        # Cache: rebuilt once per bar, reused by all theory calls within that bar
        self._hist_cache: dict[str, pd.DataFrame] = {}
        self._bar_count = 0
        self._last_theories: list[TheorySignal] = []     # last bar's theory outputs, for broadcasting

    # ── Public API ────────────────────────────────────────────────────────────

    def reset(self) -> None:
        """Clear history — call at the start of each episode."""
        self._history.clear()
        self._hist_cache.clear()
        self._symbols = None
        self._bar_count = 0
        self._last_theories = []

    # Recompute theories every N bars — heavy pandas ops take ~43ms per call.
    # Priority boost changes slowly, so caching for 10 bars is safe.
    _THEORY_INTERVAL = 10
    # High-volatility scenarios need fresh signals more often — market state
    # flips direction in 2-3 bars, so a 10-bar cache produces stale guidance.
    # TREND_REVERSAL also needs fast refresh — direction flips in 2-3 bars at the pivot.
    # CRISIS added: systemic sell-offs accelerate quickly, stale signals cause missed exits.
    _HIGH_VOL_SCENARIOS = frozenset({"CRASH", "HIGH_VOL", "FLASH_CRASH", "PUMP_DUMP",
                                     "TREND_REVERSAL", "CRISIS"})
    _THEORY_INTERVAL_FAST = 2

    def generate_signals(
        self,
        features: pd.DataFrame,
        scenario_type: str = "DEFAULT",
    ) -> pd.DataFrame:
        """
        Given current bar's feature DataFrame (index=symbol, cols=features),
        return a DataFrame with columns [signal, confidence] indexed by symbol.

        Blends all theories weighted by scenario_type.
        Throttled: theories recomputed every _THEORY_INTERVAL bars; cached otherwise.
        High-volatility scenarios use a shorter interval (_THEORY_INTERVAL_FAST).
        """
        self._update_history(features)
        self._bar_count += 1

        if self._bar_count < self.MIN_HISTORY:
            # Not enough history — return neutral
            syms = features.index
            self._last_signals = pd.DataFrame({"signal": 0, "confidence": 0.0}, index=syms)
            return self._last_signals

        interval = (self._THEORY_INTERVAL_FAST
                    if scenario_type in self._HIGH_VOL_SCENARIOS
                    else self._THEORY_INTERVAL)
        # Return cached result between intervals to avoid per-bar overhead
        if (self._bar_count % interval != 0
                and hasattr(self, "_last_signals")
                and self._last_signals is not None):
            return self._last_signals

        weights = SCENARIO_THEORY_WEIGHTS.get(scenario_type, SCENARIO_THEORY_WEIGHTS["DEFAULT"])
        theories = self._run_all_theories(features, weights)
        self._last_theories = theories

        self._last_signals = self._blend(theories, weights, features.index)
        return self._last_signals

    def theory_summary(self) -> list[dict]:
        """
        Return a human-readable summary of the last bar's theory outputs.
        Used for SSE broadcasting to the UI.
        """
        out = []
        for t in self._last_theories:
            if not t.active:
                continue
            bull  = int((t.signal > 0).sum())
            bear  = int((t.signal < 0).sum())
            hold  = int((t.signal == 0).sum())
            avg_c = float(t.confidence.mean())
            out.append({
                "theory":     t.name,
                "bull_count": bull,
                "bear_count": bear,
                "hold_count": hold,
                "avg_conf":   round(avg_c, 3),
            })
        return out

    # ── History management ────────────────────────────────────────────────────

    def _update_history(self, features: pd.DataFrame) -> None:
        """Append current bar to rolling history (last 60 bars). Invalidate cache."""
        self._hist_cache.clear()   # new bar → all cached DataFrames are stale
        if self._symbols is None:
            self._symbols = list(features.index)
        for col in features.columns:
            if col not in self._history:
                self._history[col] = deque(maxlen=60)  # O(1) append + auto-evict oldest
            self._history[col].append(features[col].to_numpy(copy=True))  # writeable copy — pandas 3.0 to_numpy() returns read-only

    def _hist(self, col: str) -> pd.DataFrame:
        """
        Return wide DataFrame (index=bar, columns=symbol) for a feature column.
        Cached per-bar: built once on first call, reused by all subsequent theory calls.
        """
        if col in self._hist_cache:
            return self._hist_cache[col]
        rows = self._history.get(col)
        if not rows:
            return pd.DataFrame()
        # Build once from numpy with correct symbol column names
        df = pd.DataFrame(np.array(rows), columns=self._symbols)
        self._hist_cache[col] = df
        return df

    # ── Theory runner ─────────────────────────────────────────────────────────

    def _run_all_theories(
        self,
        features: pd.DataFrame,
        weights:  dict[str, float],
    ) -> list[TheorySignal]:
        """Run each theory if it has nonzero weight in this scenario."""
        active_theories = set(weights.keys())
        results: list[TheorySignal] = []

        mapping = {
            "rsi_div":      self._theory_rsi_divergence,
            "macd":         self._theory_macd_confluence,
            "bollinger":    self._theory_bollinger_mean_rev,
            "sma_trend":    self._theory_sma_trend_momentum,
            "atr_breakout": self._theory_atr_volatility_breakout,
            "exhaustion":   self._theory_trend_exhaustion,
            "wyckoff":      self._theory_wyckoff_accumulation,
            "momentum":     self._theory_momentum_confluence,
            # New theories
            "price_roc":      self._theory_price_roc,
            "macd_zero":      self._theory_macd_zero_cross,
            "vol_squeeze":    self._theory_volatility_squeeze,
            "rsi_gradient":   self._theory_rsi_gradient,
            "trend_strength": self._theory_trend_strength,
            "sma_bounce":     self._theory_sma_bounce,
        }

        for name, fn in mapping.items():
            if name not in active_theories:
                continue
            try:
                t = fn(features)
                results.append(t)
            except Exception:
                pass   # theory failed — skip, don't crash demo

        return results

    def _blend(
        self,
        theories: list[TheorySignal],
        weights:  dict[str, float],
        syms:     pd.Index,
    ) -> pd.DataFrame:
        """Weighted vote across all theories → final signal + confidence."""
        weighted_sig  = pd.Series(0.0, index=syms)
        weighted_conf = pd.Series(0.0, index=syms)
        total_w       = 0.0

        for t in theories:
            if not t.active:
                continue
            w = weights.get(t.name, 0.0)
            if w <= 0:
                continue
            sig  = t.signal.reindex(syms).fillna(0).astype(float)
            conf = t.confidence.reindex(syms).fillna(0.0)
            weighted_sig  += w * sig
            weighted_conf += w * conf
            total_w       += w

        if total_w < 1e-9:
            return pd.DataFrame({"signal": 0, "confidence": 0.0}, index=syms)

        final_sig  = np.sign(weighted_sig / total_w)
        final_conf = (weighted_conf / total_w).clip(0.0, 1.0)
        # Only emit signal where confidence is meaningful
        final_sig  = final_sig.where(final_conf > 0.15, other=0.0).astype(int)

        return pd.DataFrame({"signal": final_sig, "confidence": final_conf}, index=syms)

    # ── Theories ──────────────────────────────────────────────────────────────

    def _theory_rsi_divergence(self, features: pd.DataFrame) -> TheorySignal:
        """
        RSI Divergence Theory:
        - RSI < oversold_threshold (30) + price below recent low → buy (mean reversion)
        - RSI > overbought_threshold (70) + price above recent high → sell (overextension)
        Confidence scales with distance from the threshold.
        """
        rsi   = features["rsi"].fillna(50.0)
        close = features["close"].fillna(1.0)

        # Check close vs recent high/low using history
        close_hist = self._hist("close")
        if len(close_hist) < 5:
            return TheorySignal("rsi_div", pd.Series(0, index=features.index),
                                pd.Series(0.0, index=features.index), active=False)

        recent_high = close_hist.tail(10).max()
        recent_low  = close_hist.tail(10).min()

        oversold  = rsi < 32
        overbought= rsi > 68
        near_low  = close <= recent_low.reindex(features.index).fillna(close) * 1.02
        near_high = close >= recent_high.reindex(features.index).fillna(close) * 0.98

        buy_signal  = (oversold  & near_low).astype(float)
        sell_signal = (overbought & near_high).astype(float)
        signal      = np.sign(buy_signal - sell_signal).astype(int)

        # Confidence: how extreme is the RSI?
        buy_conf    = ((32 - rsi) / 32).clip(0, 1) * buy_signal
        sell_conf   = ((rsi - 68) / 32).clip(0, 1) * sell_signal
        confidence  = (buy_conf + sell_conf).clip(0, 1)

        return TheorySignal("rsi_div", signal, confidence)

    def _theory_macd_confluence(self, features: pd.DataFrame) -> TheorySignal:
        """
        MACD Confluence Theory:
        - MACD crosses above signal → buy
        - MACD crosses below signal → sell
        - Magnitude of histogram = confidence
        """
        macd   = features["macd"].fillna(0.0)
        sig_   = features["macd_signal"].fillna(0.0)

        macd_hist = self._hist("macd")
        macs_hist = self._hist("macd_signal")
        if len(macd_hist) < 2:
            return TheorySignal("macd", pd.Series(0, index=features.index),
                                pd.Series(0.0, index=features.index), active=False)

        prev_macd = macd_hist.iloc[-2].reindex(features.index).fillna(0)
        prev_sig  = macs_hist.iloc[-2].reindex(features.index).fillna(0)

        # Crossover: previous bar MACD was below signal, now above
        bullish_cross = (prev_macd < prev_sig) & (macd > sig_)
        bearish_cross = (prev_macd > prev_sig) & (macd < sig_)

        # Continuation: histogram growing in same direction
        histogram     = macd - sig_
        prev_hist     = prev_macd - prev_sig
        bull_cont     = (histogram > 0) & (histogram > prev_hist) & (macd > sig_)
        bear_cont     = (histogram < 0) & (histogram < prev_hist) & (macd < sig_)

        signal = pd.Series(0, index=features.index)
        signal = signal.where(~bullish_cross & ~bull_cont,  1)
        signal = signal.where(~bearish_cross & ~bear_cont, -1)

        hist_scale = histogram.abs() / (histogram.abs().max() + 1e-8)
        confidence = hist_scale.clip(0, 1) * (signal != 0).astype(float)

        return TheorySignal("macd", signal, confidence)

    def _theory_bollinger_mean_rev(self, features: pd.DataFrame) -> TheorySignal:
        """
        Bollinger-style Mean Reversion Theory:
        - Price below SMA - 1.5*ATR → buy (expected reversion to mean)
        - Price above SMA + 1.5*ATR → sell
        - Confidence scales with distance from band
        """
        close    = features["close"].fillna(1.0)
        sma_long = features["sma_long"].fillna(close)
        atr      = features["atr"].fillna(close * 0.01)

        upper = sma_long + 1.5 * atr
        lower = sma_long - 1.5 * atr

        below_band = close < lower
        above_band = close > upper

        signal = pd.Series(0, index=features.index)
        signal = signal.where(~below_band,  1)
        signal = signal.where(~above_band, -1)

        dist_lower = ((lower - close) / (atr + 1e-8)).clip(0, 3) / 3
        dist_upper = ((close - upper) / (atr + 1e-8)).clip(0, 3) / 3
        confidence = (dist_lower * below_band.astype(float) +
                      dist_upper * above_band.astype(float)).clip(0, 1)

        return TheorySignal("bollinger", signal, confidence)

    def _theory_sma_trend_momentum(self, features: pd.DataFrame) -> TheorySignal:
        """
        SMA Trend Momentum Theory:
        - Short SMA > Long SMA → uptrend, buy
        - Short SMA < Long SMA → downtrend, sell
        - Confidence = gap between SMAs relative to price
        """
        close    = features["close"].fillna(1.0)
        sma_s    = features["sma_short"].fillna(close)
        sma_l    = features["sma_long"].fillna(close)

        gap      = sma_s - sma_l
        signal   = np.sign(gap).astype(int)

        # Normalise gap by price
        conf = (gap.abs() / (close + 1e-8)).clip(0, 0.05) / 0.05

        return TheorySignal("sma_trend", signal, conf)

    def _theory_atr_volatility_breakout(self, features: pd.DataFrame) -> TheorySignal:
        """
        ATR Volatility Breakout Theory:
        - ATR expanding (> 1.5x recent average) signals directional breakout
        - Direction follows SMA short vs SMA long alignment
        - High confidence when both ATR expansion AND trend alignment occur
        """
        atr   = features["atr"].fillna(0.0)
        sma_s = features["sma_short"].fillna(features["close"])
        sma_l = features["sma_long"].fillna(features["close"])

        atr_hist = self._hist("atr")
        if len(atr_hist) < 10:
            return TheorySignal("atr_breakout", pd.Series(0, index=features.index),
                                pd.Series(0.0, index=features.index), active=False)

        avg_atr       = atr_hist.tail(10).mean().reindex(features.index).fillna(atr)
        atr_expanding = atr > avg_atr * 1.5

        trend_dir  = np.sign(sma_s - sma_l).astype(int)
        signal     = (trend_dir * atr_expanding.astype(int))

        expansion_ratio = (atr / (avg_atr + 1e-8)).clip(1.0, 3.0)
        confidence = ((expansion_ratio - 1.0) / 2.0 * atr_expanding.astype(float)).clip(0, 1)

        return TheorySignal("atr_breakout", signal, confidence)

    def _theory_trend_exhaustion(self, features: pd.DataFrame) -> TheorySignal:
        """
        Trend Exhaustion Theory (Parabolic Move Reversal):
        - RSI > 78 (extreme overbought) → sell: trend running out of buyers
        - RSI < 22 (extreme oversold)  → buy: capitulation near bottom
        - Confidence = how extreme the reading is
        Useful for PUMP_DUMP, CRASH, DISTRIBUTION scenarios.
        """
        rsi = features["rsi"].fillna(50.0)

        extreme_bull = rsi > 78
        extreme_bear = rsi < 22

        signal = pd.Series(0, index=features.index)
        signal = signal.where(~extreme_bear,  1)   # oversold → expect bounce
        signal = signal.where(~extreme_bull, -1)   # overbought → expect drop

        conf_bear = ((rsi - 78) / 22).clip(0, 1) * extreme_bull.astype(float)
        conf_bull = ((22 - rsi) / 22).clip(0, 1) * extreme_bear.astype(float)
        confidence = (conf_bear + conf_bull).clip(0, 1)

        return TheorySignal("exhaustion", signal, confidence)

    def _theory_wyckoff_accumulation(self, features: pd.DataFrame) -> TheorySignal:
        """
        Wyckoff Method (simplified):
        Accumulation phase: price compressed (low ATR) + RSI neutral-to-oversold
          → "spring" pattern: buy near lows after quiet consolidation
        Distribution phase: price compressed + RSI neutral-to-overbought
          → "upthrust" pattern: sell near highs after quiet consolidation

        Best applied to ACCUMULATION, DISTRIBUTION, SIDEWAYS scenarios.
        """
        rsi    = features["rsi"].fillna(50.0)
        atr    = features["atr"].fillna(0.0)

        atr_hist = self._hist("atr")
        if len(atr_hist) < 15:
            return TheorySignal("wyckoff", pd.Series(0, index=features.index),
                                pd.Series(0.0, index=features.index), active=False)

        # Quiet market: ATR < 70% of recent average
        avg_atr    = atr_hist.tail(15).mean().reindex(features.index).fillna(atr)
        quiet      = atr < avg_atr * 0.70

        # Spring (accumulation → buy): quiet + oversold-ish (RSI < 45)
        spring     = quiet & (rsi < 45)
        # Upthrust (distribution → sell): quiet + overbought-ish (RSI > 55)
        upthrust   = quiet & (rsi > 55)

        signal = pd.Series(0, index=features.index)
        signal = signal.where(~spring,    1)
        signal = signal.where(~upthrust, -1)

        # Confidence from RSI distance from neutral
        spring_conf   = ((45 - rsi) / 45).clip(0, 1) * spring.astype(float)
        upthrust_conf = ((rsi - 55) / 45).clip(0, 1) * upthrust.astype(float)
        quiet_factor  = (1 - atr / (avg_atr + 1e-8)).clip(0, 1)   # more quiet = more confident
        confidence    = (spring_conf + upthrust_conf) * quiet_factor

        return TheorySignal("wyckoff", signal, confidence.clip(0, 1))

    def _theory_momentum_confluence(self, features: pd.DataFrame) -> TheorySignal:
        """
        Momentum Confluence Theory:
        All three momentum signals agree → strong directional move likely.
        - RSI > 55 AND MACD > 0 AND Close > SMA_short → buy
        - RSI < 45 AND MACD < 0 AND Close < SMA_short → sell
        Higher confidence when all three agree strongly.
        """
        rsi    = features["rsi"].fillna(50.0)
        macd   = features["macd"].fillna(0.0)
        close  = features["close"].fillna(1.0)
        sma_s  = features["sma_short"].fillna(close)

        bull_rsi   = rsi > 55
        bull_macd  = macd > 0
        bull_price = close > sma_s

        bear_rsi   = rsi < 45
        bear_macd  = macd < 0
        bear_price = close < sma_s

        # All three agree → confluence
        full_bull = bull_rsi & bull_macd & bull_price
        full_bear = bear_rsi & bear_macd & bear_price

        signal = pd.Series(0, index=features.index)
        signal = signal.where(~full_bull,  1)
        signal = signal.where(~full_bear, -1)

        # Confidence: average strength of each component
        rsi_strength  = ((rsi - 50).abs() / 50).clip(0, 1)
        macd_strength = (macd.abs() / (macd.abs().max() + 1e-8)).clip(0, 1)
        price_gap     = ((close - sma_s).abs() / (close + 1e-8)).clip(0, 0.05) / 0.05

        confidence = ((rsi_strength + macd_strength + price_gap) / 3 *
                      (signal != 0).astype(float)).clip(0, 1)

        return TheorySignal("momentum", signal, confidence)

    def _theory_price_roc(self, features: pd.DataFrame) -> TheorySignal:
        """
        Price Rate of Change (ROC):
        Measures % price change over the last 5 bars.
        Strong positive ROC → buy continuation; strong negative → sell continuation.
        Filters out weak moves below 0.5% to reduce noise.
        """
        close_hist = self._hist("close")
        if len(close_hist) < 6:
            return TheorySignal("price_roc", pd.Series(0, index=features.index),
                                pd.Series(0.0, index=features.index), active=False)

        current  = close_hist.iloc[-1].reindex(features.index).fillna(1.0)
        past     = close_hist.iloc[-6].reindex(features.index).fillna(current)
        roc      = (current - past) / (past.abs() + 1e-8)

        THRESHOLD = 0.005   # 0.5% move required to emit a signal
        # Vectorized — avoids per-element Python lambda overhead
        signal    = pd.Series(
            np.where(roc > THRESHOLD, 1, np.where(roc < -THRESHOLD, -1, 0)),
            index=roc.index, dtype=int,
        )
        confidence = (roc.abs() / (THRESHOLD * 6)).clip(0, 1) * (signal != 0).astype(float)

        return TheorySignal("price_roc", signal, confidence)

    def _theory_macd_zero_cross(self, features: pd.DataFrame) -> TheorySignal:
        """
        MACD Zero-Line Cross:
        MACD crossing zero is a stronger trend-change signal than the signal-line cross
        because it marks the transition from net bearish to net bullish momentum (or vice versa).
        - MACD crosses from negative to positive → buy
        - MACD crosses from positive to negative → sell
        """
        macd      = features["macd"].fillna(0.0)
        macd_hist = self._hist("macd")
        if len(macd_hist) < 2:
            return TheorySignal("macd_zero", pd.Series(0, index=features.index),
                                pd.Series(0.0, index=features.index), active=False)

        prev_macd   = macd_hist.iloc[-2].reindex(features.index).fillna(0.0)
        cross_up    = (prev_macd < 0) & (macd >= 0)
        cross_down  = (prev_macd > 0) & (macd <= 0)

        # Also reward continuation near zero (MACD small but right side of zero)
        near_zero_bull = (macd > 0) & (macd.abs() < macd.abs().median() + 1e-8)
        near_zero_bear = (macd < 0) & (macd.abs() < macd.abs().median() + 1e-8)

        signal = pd.Series(0, index=features.index)
        signal = signal.where(~cross_up   & ~near_zero_bull,  1)
        signal = signal.where(~cross_down & ~near_zero_bear, -1)

        # Confidence higher for actual crossovers than near-zero continuation
        conf_cross = ((cross_up | cross_down).astype(float) * 0.85)
        conf_near  = ((near_zero_bull | near_zero_bear).astype(float) * 0.40)
        confidence = (conf_cross + conf_near).clip(0, 1) * (signal != 0).astype(float)

        return TheorySignal("macd_zero", signal, confidence)

    def _theory_volatility_squeeze(self, features: pd.DataFrame) -> TheorySignal:
        """
        Volatility Squeeze Breakout (Bollinger-Keltner inspired):
        When ATR compresses for 5+ consecutive bars then expands, a breakout is imminent.
        Direction determined by whether price is above or below SMA at breakout.
        High confidence because squeezes precede large directional moves.
        """
        atr      = features["atr"].fillna(0.0)
        close    = features["close"].fillna(1.0)
        sma_l    = features["sma_long"].fillna(close)

        atr_hist = self._hist("atr")
        if len(atr_hist) < 8:
            return TheorySignal("vol_squeeze", pd.Series(0, index=features.index),
                                pd.Series(0.0, index=features.index), active=False)

        # Squeeze: last 5 bars all had ATR below their 8-bar average
        window     = atr_hist.tail(8)
        avg_atr    = window.mean().reindex(features.index).fillna(atr)
        recent_5   = atr_hist.tail(5)
        # Count bars where ATR was below average (squeeze)
        squeeze_count = (recent_5 < avg_atr).sum(axis=0).reindex(features.index).fillna(0)
        in_squeeze    = squeeze_count >= 4   # 4 of last 5 bars were compressed

        # Current ATR expanding beyond average = breakout triggered
        expanding   = atr > avg_atr * 1.2
        breakout    = in_squeeze & expanding

        # Direction: price above SMA → bull breakout, below → bear
        above_sma  = close > sma_l
        signal     = pd.Series(0, index=features.index)
        signal     = signal.where(~(breakout & above_sma),  1)
        signal     = signal.where(~(breakout & ~above_sma), -1)

        expansion_ratio = (atr / (avg_atr + 1e-8)).clip(1.0, 3.0)
        confidence = ((expansion_ratio - 1.0) / 2.0 * breakout.astype(float)).clip(0, 1)

        return TheorySignal("vol_squeeze", signal, confidence)

    def _theory_rsi_gradient(self, features: pd.DataFrame) -> TheorySignal:
        """
        RSI Gradient (Momentum Acceleration):
        The slope of RSI tells whether momentum is building or fading — often a
        leading indicator before price reacts.
        - RSI rising steeply from oversold zone → accumulate
        - RSI falling steeply from overbought zone → distribute
        - Flat RSI = indecision → hold
        """
        rsi_hist = self._hist("rsi")
        if len(rsi_hist) < 4:
            return TheorySignal("rsi_gradient", pd.Series(0, index=features.index),
                                pd.Series(0.0, index=features.index), active=False)

        rsi_now   = rsi_hist.iloc[-1].reindex(features.index).fillna(50.0)
        rsi_3bars = rsi_hist.iloc[-4].reindex(features.index).fillna(50.0)
        gradient  = rsi_now - rsi_3bars   # positive = rising RSI

        # Only act when RSI is in meaningful zone + gradient is significant
        rising_from_low  = (rsi_now < 60) & (gradient >  4.0)  # gaining momentum from low
        falling_from_high= (rsi_now > 40) & (gradient < -4.0)  # losing momentum from high

        signal = pd.Series(0, index=features.index)
        signal = signal.where(~rising_from_low,   1)
        signal = signal.where(~falling_from_high, -1)

        confidence = (gradient.abs() / 20.0).clip(0, 1) * (signal != 0).astype(float)

        return TheorySignal("rsi_gradient", signal, confidence)

    def _theory_trend_strength(self, features: pd.DataFrame) -> TheorySignal:
        """
        Trend Strength Proxy (ADX-inspired):
        Measures directional consistency over the last 10 bars by counting how many
        consecutive bars moved in the same direction. High consistency = strong trend.
        - 7+ of last 10 bars up → buy (strong uptrend, ride it)
        - 7+ of last 10 bars down → sell (strong downtrend, ride it)
        Used to filter out noise in BULL/BEAR/DISTRIBUTION scenarios.
        """
        close_hist = self._hist("close")
        if len(close_hist) < 11:
            return TheorySignal("trend_strength", pd.Series(0, index=features.index),
                                pd.Series(0.0, index=features.index), active=False)

        window = close_hist.tail(11)
        # Bar-by-bar returns: +1 if up, -1 if down
        bar_dirs   = np.sign(window.diff().iloc[1:])   # shape (10, n_syms)
        up_count   = (bar_dirs > 0).sum(axis=0).reindex(features.index).fillna(0)
        down_count = (bar_dirs < 0).sum(axis=0).reindex(features.index).fillna(0)

        strong_up   = up_count   >= 7
        strong_down = down_count >= 7

        signal = pd.Series(0, index=features.index)
        signal = signal.where(~strong_up,    1)
        signal = signal.where(~strong_down, -1)

        up_conf   = ((up_count   - 7) / 3).clip(0, 1) * strong_up.astype(float)
        down_conf = ((down_count - 7) / 3).clip(0, 1) * strong_down.astype(float)
        confidence = (up_conf + down_conf).clip(0, 1)

        return TheorySignal("trend_strength", signal, confidence)

    def _theory_sma_bounce(self, features: pd.DataFrame) -> TheorySignal:
        """
        SMA Support/Resistance Bounce:
        Price approaching an SMA from above/below and holding/bouncing is a classic
        support/resistance confirmation signal.
        - Price dips to within 0.3% of SMA_short from above and recovers → buy
        - Price rises to within 0.3% of SMA_short from below and reverses → sell
        Also handles SMA_long as major support/resistance with higher confidence.
        """
        close     = features["close"].fillna(1.0)
        sma_s     = features["sma_short"].fillna(close)
        sma_l     = features["sma_long"].fillna(close)

        close_hist = self._hist("close")
        if len(close_hist) < 3:
            return TheorySignal("sma_bounce", pd.Series(0, index=features.index),
                                pd.Series(0.0, index=features.index), active=False)

        prev_close = close_hist.iloc[-2].reindex(features.index).fillna(close)

        # Distance from SMAs as fraction of price
        dist_sma_s = (close - sma_s).abs() / (close + 1e-8)
        dist_sma_l = (close - sma_l).abs() / (close + 1e-8)

        TOUCH_ZONE = 0.003   # within 0.3% counts as "touching" the SMA

        # Bounce off SMA_short: was near SMA last bar, now moving away
        near_sma_s_prev = ((prev_close - sma_s).abs() / (prev_close + 1e-8)) < TOUCH_ZONE
        recovering_up   = near_sma_s_prev & (close > prev_close) & (close > sma_s)  # bounce up
        breaking_down   = near_sma_s_prev & (close < prev_close) & (close < sma_s)  # break down

        # Same for SMA_long (stronger signal)
        near_sma_l_prev = ((prev_close - sma_l).abs() / (prev_close + 1e-8)) < TOUCH_ZONE * 1.5
        recovering_up_l = near_sma_l_prev & (close > prev_close) & (close > sma_l)
        breaking_down_l = near_sma_l_prev & (close < prev_close) & (close < sma_l)

        signal = pd.Series(0, index=features.index)
        signal = signal.where(~recovering_up,   1)
        signal = signal.where(~breaking_down,  -1)
        signal = signal.where(~recovering_up_l, 1)   # SMA_long overrides with same direction
        signal = signal.where(~breaking_down_l,-1)

        # SMA_long bounces get higher confidence
        conf_s = ((TOUCH_ZONE - dist_sma_s) / TOUCH_ZONE).clip(0, 1) * near_sma_s_prev.astype(float)
        conf_l = ((TOUCH_ZONE * 1.5 - dist_sma_l) / (TOUCH_ZONE * 1.5)).clip(0, 1) * near_sma_l_prev.astype(float) * 1.3
        confidence = (conf_s + conf_l).clip(0, 1) * (signal != 0).astype(float)

        return TheorySignal("sma_bounce", signal, confidence)

    # ── Priority boost ────────────────────────────────────────────────────────

    def get_priority_boost(self, scenario_type: str = "DEFAULT") -> float:
        """
        Returns a replay-priority multiplier (1.0–2.5) for the current bar.
        Higher when multiple theories strongly agree on the same direction —
        those bars are the clearest learning signal and deserve more re-sampling.

        Call AFTER generate_signals() so self._last_theories is populated.
        """
        if not self._last_theories or self._bar_count < self.MIN_HISTORY:
            return 1.0

        weights = SCENARIO_THEORY_WEIGHTS.get(scenario_type, SCENARIO_THEORY_WEIGHTS["DEFAULT"])

        # Weighted directional vote per symbol
        bull_w = 0.0
        bear_w = 0.0
        total_w = 0.0
        for t in self._last_theories:
            if not t.active:
                continue
            w = weights.get(t.name, 0.0)
            if w <= 0:
                continue
            # Mean signal across symbols weighted by confidence
            bull_w  += w * float((t.signal >  0).astype(float).mul(t.confidence).mean())
            bear_w  += w * float((t.signal < 0).astype(float).mul(t.confidence).mean())
            total_w += w

        if total_w < 1e-9:
            return 1.0

        agreement = max(bull_w, bear_w) / total_w   # 0 = no agreement, 1 = perfect
        # Scale: 1.0 at no agreement → 2.5 at full agreement
        return float(1.0 + 1.5 * agreement)
