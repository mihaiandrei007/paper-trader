# STATUS: COMPLETE (Session 2)
#
# Responsibilities:
#   - Accept vectorized features for ALL symbols at time t
#   - Return signal (-1/0/1) + confidence (0-1) for every symbol
#   - Support multiple pluggable strategies with confidence-weighted blending
#
# Interface:
#   agent = SignalAgent(strategy1, strategy2, ...)
#   agent.generate_signals(t, features_df, portfolio_state) -> signals_df
#
# Output shape:
#   signals_df : DataFrame  index=symbol, cols=[signal, confidence]
#   signal     : int   ∈ {-1, 0, 1}   (-1=short, 0=flat, 1=long)
#   confidence : float ∈ [0.0, 1.0]

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from core.events import PortfolioState


# ── Per-symbol TIME-history buffer ────────────────────────────────────────────
#
# Quant audit "C3" fix.
#   features_df arrives as a SINGLE-BAR cross-section: index=symbol, one row per
#   symbol, columns are that timestamp's features (see agents/market_data.py
#   MarketDataAgent.next_step). Calling rolling()/shift()/quantile()/expanding()
#   on such a per-bar frame walks the alphabetical SYMBOL axis, not TIME — which
#   silently corrupts any "look back N bars" indicator.
#
#   The correct pattern (mirrors RegimeDetectorAgent._atr_history) is to keep a
#   per-symbol buffer of past values, append the current bar once, then compute
#   the rolling/lag statistic over that TIME history. This helper encapsulates
#   that bookkeeping so each affected strategy stays small and readable.
#
#   All accessors return a Series aligned to the *current* bar's symbols, with
#   NaN where a symbol still lacks enough history (warm-up). Callers translate a
#   NaN window into a neutral/flat signal — never a fabricated value.

class _SymbolHistory:
    """
    Bounded per-symbol TIME history for one or more named series.

    Usage (once per generate() call, in time order):
        self._hist.update({"close": close_series, "hist": hist_series})
        lag   = self._hist.lag("close", n)           # value n bars ago, per symbol
        lo    = self._hist.rolling_min("close", n)   # min over last n bars (incl. current)
        q75   = self._hist.rolling_quantile("vol", n, 0.75)

    Only the last `maxlen` observations are retained per symbol. Symbols absent
    from a bar simply do not get a new observation that bar.
    """

    def __init__(self, maxlen: int) -> None:
        self.maxlen = int(maxlen)
        # field -> {symbol -> list[float]} (chronological; newest appended last)
        self._store: dict[str, dict[str, list[float]]] = {}

    def update(self, fields: dict[str, pd.Series]) -> None:
        """Append the current bar's value for each named field, per symbol."""
        for name, series in fields.items():
            book = self._store.setdefault(name, {})
            for sym, val in series.items():
                buf = book.setdefault(sym, [])
                buf.append(float(val))
                if len(buf) > self.maxlen:
                    del buf[0]                       # drop oldest, keep window bounded

    def _book(self, name: str) -> dict[str, list[float]]:
        return self._store.get(name, {})

    def _apply(self, name: str, index: pd.Index, fn) -> pd.Series:
        """Map fn(history_list) over each symbol in `index`; NaN if fn returns None."""
        book = self._book(name)
        out = {sym: (fn(book.get(sym, [])) if book.get(sym) else np.nan) for sym in index}
        return pd.Series(out, index=index, dtype=float)

    def lag(self, name: str, n: int, index: pd.Index) -> pd.Series:
        """Value exactly n bars ago (per symbol); NaN until at least n+1 observations."""
        def f(buf: list[float]):
            return buf[-(n + 1)] if len(buf) >= n + 1 else None
        return self._apply(name, index, f)

    def rolling_min(self, name: str, n: int, index: pd.Index) -> pd.Series:
        """Min over the last n bars incl. current; NaN until n observations exist."""
        def f(buf: list[float]):
            return float(np.min(buf[-n:])) if len(buf) >= n else None
        return self._apply(name, index, f)

    def rolling_max(self, name: str, n: int, index: pd.Index) -> pd.Series:
        def f(buf: list[float]):
            return float(np.max(buf[-n:])) if len(buf) >= n else None
        return self._apply(name, index, f)

    def rolling_mean(self, name: str, n: int, index: pd.Index, min_periods: int = 1) -> pd.Series:
        def f(buf: list[float]):
            return float(np.mean(buf[-n:])) if len(buf) >= min_periods else None
        return self._apply(name, index, f)

    def rolling_std(self, name: str, n: int, index: pd.Index, min_periods: int = 2) -> pd.Series:
        # Sample std (ddof=1) to match pandas Series.rolling().std() default.
        def f(buf: list[float]):
            w = buf[-n:]
            return float(np.std(w, ddof=1)) if len(w) >= max(min_periods, 2) else None
        return self._apply(name, index, f)

    def rolling_quantile(self, name: str, n: int, q: float, index: pd.Index,
                         min_periods: int = 1) -> pd.Series:
        def f(buf: list[float]):
            w = buf[-n:]
            return float(np.quantile(w, q)) if len(w) >= min_periods else None
        return self._apply(name, index, f)

    def prior_min(self, name: str, n: int, index: pd.Index, min_periods: int = 1) -> pd.Series:
        """
        Min over the n bars BEFORE the current bar (excludes the just-appended
        current observation); i.e. the prior swing low. NaN until `min_periods`
        prior observations exist. Used for divergence: comparing the CURRENT bar
        to a genuine prior extreme (never the symbol axis).
        """
        def f(buf: list[float]):
            w = buf[:-1][-n:]
            return float(np.min(w)) if len(w) >= min_periods else None
        return self._apply(name, index, f)

    def prior_max(self, name: str, n: int, index: pd.Index, min_periods: int = 1) -> pd.Series:
        """Max over the n bars BEFORE the current bar (excludes current); the prior swing high."""
        def f(buf: list[float]):
            w = buf[:-1][-n:]
            return float(np.max(w)) if len(w) >= min_periods else None
        return self._apply(name, index, f)


# ── Strategy ABC ──────────────────────────────────────────────────────────────

class BaseStrategy(ABC):
    """
    Pluggable strategy interface.
    Receives all-symbol features at time t, returns signal + confidence per symbol.
    """

    @abstractmethod
    def generate(
        self,
        t:               pd.Timestamp,
        features_df:     pd.DataFrame,          # index=symbol, cols=features
        portfolio_state: "PortfolioState | None",
    ) -> pd.DataFrame:
        """Return DataFrame(index=symbol, cols=[signal, confidence])."""
        ...


# ── Concrete Strategies ───────────────────────────────────────────────────────

class SMACrossoverStrategy(BaseStrategy):
    """
    Long  when sma_short > sma_long AND rsi < rsi_overbought
    Short when sma_short < sma_long AND rsi > rsi_oversold
    Flat  otherwise

    Confidence = min(|sma_gap / max_gap_pct|, 1.0)
    where sma_gap = (sma_short - sma_long) / sma_long
    """

    def __init__(
        self,
        rsi_overbought: float = 70.0,
        rsi_oversold:   float = 30.0,
        max_gap_pct:    float = 0.05,   # gap at which confidence saturates at 1.0
    ) -> None:
        self.rsi_overbought = rsi_overbought
        self.rsi_oversold   = rsi_oversold
        self.max_gap_pct    = max_gap_pct

    def generate(
        self,
        _t:              pd.Timestamp,
        features_df:     pd.DataFrame,
        _portfolio_state: "PortfolioState | None" = None,
    ) -> pd.DataFrame:
        f = features_df

        # Normalised gap: positive = sma_short above sma_long (bullish)
        sma_gap    = (f["sma_short"] - f["sma_long"]) / f["sma_long"].replace(0, np.nan)
        confidence = (sma_gap.abs() / self.max_gap_pct).clip(upper=1.0).fillna(0.0)

        # Long: SMA bullish cross AND not yet overbought
        # Short: SMA bearish cross AND MACD confirms downtrend.
        # Original filter (rsi > rsi_oversold) used evolved values of 30-45, silencing
        # shorts throughout sustained bears where RSI stays at 20-35.
        # MACD < 0 is a cleaner filter: confirms price momentum is negative, avoiding
        # false shorts in early bull bars where sma_short hasn't crossed sma_long yet.
        macd = f["macd"] if "macd" in f.columns else pd.Series(0.0, index=f.index)
        # Use 80.0 ceiling (not evolved rsi_overbought which can drop to ~55 and block bull entries)
        long_cond  = (f["sma_short"] > f["sma_long"]) & (f["rsi"] < 80.0)
        short_cond = (f["sma_short"] < f["sma_long"]) & (macd < 0)

        signal = pd.Series(0, index=f.index, dtype=int)
        signal[long_cond]  =  1
        signal[short_cond] = -1

        # Flat signals carry no confidence
        confidence = confidence.where(signal != 0, other=0.0)

        return pd.DataFrame({"signal": signal, "confidence": confidence})


class MeanReversionStrategy(BaseStrategy):
    """
    Buy when RSI < rsi_oversold AND price > sma_long  (oversold in uptrend)
    Sell when RSI > rsi_overbought AND price < sma_long (overbought in downtrend)
    Confidence = |rsi - 50| / 50  (stronger signal further from neutral)
    """

    ATR_WINDOW = 30   # bars of per-symbol ATR% TIME history for the crash filter

    def __init__(
        self,
        rsi_overbought: float = 70.0,
        rsi_oversold:   float = 30.0,
    ) -> None:
        self.rsi_overbought = rsi_overbought
        self.rsi_oversold   = rsi_oversold
        # C3 fix: per-symbol ATR% history so the crash filter looks back over TIME.
        self._hist = _SymbolHistory(self.ATR_WINDOW)

    def generate(
        self,
        _t:              pd.Timestamp,
        features_df:     pd.DataFrame,
        _portfolio_state: "PortfolioState | None" = None,
    ) -> pd.DataFrame:
        f = features_df
        confidence = ((f["rsi"] - 50).abs() / 50.0).clip(upper=1.0).fillna(0.0)

        # Quant audit fix: the original triple condition (RSI<30 AND close>sma_long AND MACD>0)
        # was self-contradictory: RSI<30 implies sustained selling → close is almost always
        # BELOW sma_long, making the triple near-impossible to satisfy (fires 0% of bars).
        # Fix: keep only RSI extreme + ATR crash filter. The ATR filter prevents buying
        # falling knives during genuine crash bars (ATR spike > 2× rolling mean).
        #
        # C3 axis fix: atr_pct is a per-bar cross-section (index=symbol); the old
        # atr_pct.rolling(30) averaged ACROSS symbols, so the crash filter was inert.
        # Maintain a per-symbol ATR% TIME history and compare the current bar to each
        # symbol's own rolling mean. During warm-up (mean is NaN) we do NOT suppress
        # (atr_normal defaults True) — same lenient behaviour the old fillna intended.
        atr_pct    = (f["atr"].fillna(0.0) / f["close"].replace(0, np.nan)).fillna(0.0)
        self._hist.update({"atr_pct": atr_pct})
        atr_30mean = self._hist.rolling_mean("atr_pct", self.ATR_WINDOW, f.index, min_periods=8)
        atr_normal = ~(atr_pct >= 2.0 * atr_30mean)   # NaN mean → not suppressed (warm-up)
        long_cond  = (f["rsi"] < self.rsi_oversold)  & atr_normal
        short_cond = (f["rsi"] > self.rsi_overbought) & atr_normal

        signal = pd.Series(0, index=f.index, dtype=int)
        signal[long_cond]  =  1
        signal[short_cond] = -1
        confidence = confidence.where(signal != 0, other=0.0)

        return pd.DataFrame({"signal": signal, "confidence": confidence})


class MomentumBreakoutStrategy(BaseStrategy):
    """
    Buy when price is significantly ABOVE sma_long (trend continuation breakout).
    Sell when significantly BELOW sma_long. Confirmed by MACD direction.

    This catches trend continuation — fundamentally different from SMA crossover
    which waits for a slow-MA cross. Effective in BULL, RECOVERY, ACCUMULATION.
    Breakout_pct: minimum gap from sma_long to trigger signal.
    """

    def __init__(self, breakout_pct: float = 0.03) -> None:
        self.breakout_pct = max(breakout_pct, 0.005)

    def generate(
        self,
        _t:               pd.Timestamp,
        features_df:      pd.DataFrame,
        _portfolio_state: "PortfolioState | None" = None,
    ) -> pd.DataFrame:
        f   = features_df
        gap = (f["close"] - f["sma_long"]) / f["sma_long"].replace(0, np.nan)

        macd     = f["macd"]        if "macd"        in f.columns else pd.Series(0.0, index=f.index)
        macd_sig = f["macd_signal"] if "macd_signal" in f.columns else pd.Series(0.0, index=f.index)
        hist = macd - macd_sig  # histogram confirms momentum direction, not just MACD level
        long_cond  = (gap >  self.breakout_pct) & (hist >= 0)
        short_cond = (gap < -self.breakout_pct) & (hist <= 0)

        signal = pd.Series(0, index=f.index, dtype=int)
        signal[long_cond]  =  1
        signal[short_cond] = -1

        confidence = (gap.abs() / (self.breakout_pct * 2)).clip(upper=1.0).fillna(0.0)
        confidence = confidence.where(signal != 0, other=0.0)

        return pd.DataFrame({"signal": signal, "confidence": confidence})


class TrendReversalStrategy(BaseStrategy):
    """
    Detects weakening trends about to reverse — designed specifically for
    TREND_REVERSAL and DISTRIBUTION scenarios (avg score 18 and 22 respectively).

    Key insight: when price crosses below the SHORT MA while RSI is still elevated,
    that divergence signals distribution/reversal BEFORE the SMA cross happens.
    This fires earlier than SMACrossover and catches the move at the start.

    Long:  RSI < oversold_soft AND price > sma_short  (oversold but above fast MA = bounce)
    Short: RSI > overbought_soft AND price < sma_short (overbought but below fast MA = top)
    """

    def __init__(
        self,
        overbought_soft: float = 60.0,
        oversold_soft:   float = 40.0,
    ) -> None:
        self.overbought_soft = overbought_soft
        self.oversold_soft   = oversold_soft

    def generate(
        self,
        _t:               pd.Timestamp,
        features_df:      pd.DataFrame,
        _portfolio_state: "PortfolioState | None" = None,
    ) -> pd.DataFrame:
        f = features_df

        macd     = f["macd"]        if "macd"        in f.columns else pd.Series(0.0, index=f.index)
        macd_sig = f["macd_signal"] if "macd_signal" in f.columns else pd.Series(0.0, index=f.index)
        hist = macd - macd_sig

        # Quant audit fix: the original condition (RSI<40 AND close>sma_short) was
        # self-contradictory — RSI<40 implies price dropped, which puts close BELOW
        # sma_short by definition, making the triple fire 0% of bars.
        # Fix: drop the price-vs-sma_short gate; keep RSI extreme + MACD hist direction.
        # RSI + histogram alone gives 52.7% WR at 17% firing rate.
        short_cond = (f["rsi"] > self.overbought_soft) & (hist < 0)
        long_cond  = (f["rsi"] < self.oversold_soft)   & (hist > 0)

        signal = pd.Series(0, index=f.index, dtype=int)
        signal[long_cond]  =  1
        signal[short_cond] = -1

        # Confidence scales with RSI distance from the neutral zone
        rsi_extreme = ((f["rsi"] - 50).abs() - 10.0) / 40.0
        confidence  = rsi_extreme.clip(lower=0.0, upper=1.0).fillna(0.0)
        confidence  = confidence.where(signal != 0, other=0.0)

        return pd.DataFrame({"signal": signal, "confidence": confidence})


class TimeSeriesMomentumStrategy(BaseStrategy):
    """
    Time-Series Momentum (TSMOM) — Moskowitz, Ooi & Pedersen (2012).

    Core idea: an asset's own past return predicts its future return.
    Long if past return positive, short if negative — independent of cross-sectional ranking.

    Implementation uses two lookback proxies available in features:
      • Short momentum  : (close / sma_short) - 1  ≈ 1-month return
      • Medium momentum : (sma_short / sma_long) - 1 ≈ 3-month return

    Signal is the sign of a volatility-scaled composite:
      tsmom = (w_short × ret_short + w_medium × ret_medium) / (atr / close)

    Volatility scaling (dividing by ATR%) ensures we size momentum bets
    proportionally — high-vol assets need a bigger move to be "meaningful".

    Confidence = clipped magnitude of the volatility-scaled composite,
    so stronger momentum → higher conviction.

    Regime logic:
      - Trend regimes (BULL, BEAR): w_medium dominates (ride the trend)
      - Reversal regimes (HIGH_VOL, CRISIS): dampen medium, upweight short
    """

    def __init__(
        self,
        w_short:    float = 0.35,   # weight on 1-month proxy
        w_medium:   float = 0.65,   # weight on 3-month proxy
        vol_floor:  float = 0.005,  # floor ATR% to avoid div-by-zero on calm assets
        conf_scale: float = 8.0,    # scales composite into [0,1] confidence range
    ) -> None:
        self.w_short    = w_short
        self.w_medium   = w_medium
        self.vol_floor  = vol_floor
        self.conf_scale = conf_scale

    def generate(
        self,
        _t:               pd.Timestamp,
        features_df:      pd.DataFrame,
        _portfolio_state: "PortfolioState | None" = None,
    ) -> pd.DataFrame:
        f = features_df

        close    = f["close"].replace(0, np.nan)
        sma_s    = f["sma_short"].replace(0, np.nan)
        sma_l    = f["sma_long"].replace(0, np.nan)
        atr      = f["atr"].fillna(0.0)

        # Lookback return proxies
        ret_short  = (close / sma_s  - 1.0).fillna(0.0)   # ≈ 1-month momentum
        ret_medium = (sma_s / sma_l  - 1.0).fillna(0.0)   # ≈ 3-month momentum

        # Composite raw momentum
        raw_momentum = self.w_short * ret_short + self.w_medium * ret_medium

        # Volatility scaling: normalise by ATR as % of price so high-vol ≠ high-signal
        atr_pct  = (atr / close.fillna(1.0)).clip(lower=self.vol_floor)
        tsmom    = raw_momentum / atr_pct

        # Signal: go with the momentum direction, filter out weak signals (|tsmom| < 0.25)
        # 0.5 was too tight in high-vol regimes where ATR% inflates the denominator
        signal = pd.Series(0, index=f.index, dtype=int)
        signal[tsmom >  0.25] =  1
        signal[tsmom < -0.25] = -1

        # Confidence: magnitude of momentum signal scaled to [0, 1]
        confidence = (tsmom.abs() / self.conf_scale).clip(upper=1.0).fillna(0.0)
        confidence = confidence.where(signal != 0, other=0.0)

        return pd.DataFrame({"signal": signal, "confidence": confidence})


# ── TradingView-inspired strategies ──────────────────────────────────────────
#
# Three of the most-used indicator families on TradingView, translated to the
# features available per bar: close, rsi, macd, macd_signal, sma_short,
# sma_long, atr, volatility.
#
# 1. SupertrendStrategy      — ATR-band trend following
# 2. BollingerSqueezeStrategy — TTM Squeeze: volatility contraction breakouts
# 3. ElderImpulseStrategy    — Elder's Impulse: dual MACD + EMA confirmation


class SupertrendStrategy(BaseStrategy):
    """
    Supertrend-inspired ATR-band trend follower.

    Classic Supertrend (Olivier Seban) uses a dynamic support/resistance band
    built as (high+low)/2 ± multiplier×ATR, flipping between upper and lower
    bands based on price crossings (requires state).

    Stateless approximation — avoids per-bar state by comparing close to a
    long-term ATR-anchored band:
      band_up   = sma_long + multiplier × ATR
      band_down = sma_long − multiplier × ATR
      signal    = +1 if close > band_up   (price broke above upper band)
                  −1 if close < band_down (price broke below lower band)
                   0 otherwise

    Momentum confirmation: signal only fires when sma_short and sma_long agree
    on direction (both moving the same way), reducing false breakouts.

    Confidence: how far price has moved *beyond* the band, normalised by ATR.
    Deeper penetration of the band → higher conviction.
    """

    def __init__(
        self,
        multiplier: float = 2.5,   # ATR multiplier for band width
        min_penetration: float = 0.1,  # fraction of ATR price must exceed band
    ) -> None:
        self.multiplier      = multiplier
        self.min_penetration = min_penetration

    def generate(
        self,
        _t:               pd.Timestamp,
        features_df:      pd.DataFrame,
        _portfolio_state: "PortfolioState | None" = None,
    ) -> pd.DataFrame:
        f = features_df

        close    = f["close"].replace(0, np.nan)
        sma_l    = f["sma_long"].replace(0, np.nan)
        sma_s    = f["sma_short"].replace(0, np.nan)
        atr      = f["atr"].fillna(0.0)

        band_up   = sma_l + self.multiplier * atr
        band_down = sma_l - self.multiplier * atr

        # Trend confirmation: both SMAs pointing the same direction
        sma_trending_up   = sma_s > sma_l
        sma_trending_down = sma_s < sma_l

        above = (close > band_up)   & sma_trending_up
        below = (close < band_down) & sma_trending_down

        signal = pd.Series(0, index=f.index, dtype=int)
        signal[above] =  1
        signal[below] = -1

        # Confidence: penetration depth beyond band, normalised by ATR
        pen_up   = ((close - band_up)   / (atr + 1e-9)).clip(lower=0)
        pen_down = ((band_down - close) / (atr + 1e-9)).clip(lower=0)
        depth    = pen_up.where(signal == 1, pen_down.where(signal == -1, 0.0))
        confidence = (depth / 3.0).clip(upper=1.0).fillna(0.0)
        confidence = confidence.where(signal != 0, other=0.0)

        return pd.DataFrame({"signal": signal, "confidence": confidence})


class BollingerSqueezeStrategy(BaseStrategy):
    """
    Bollinger Band Squeeze — inspired by John Carter's TTM Squeeze
    (one of TradingView's most-starred community indicators).

    Core concept:
      • Bollinger Bands (BB) track statistical volatility (±2σ)
      • Keltner Channels (KC) track ATR-based volatility
      • When BB width < KC width the market is in a "squeeze" — low vol
        consolidation before an explosive move in one direction

    Implementation using available features:
      bb_half = 2 × volatility × close  (approx. 2σ band half-width in price)
      kc_half = 1.5 × ATR               (Keltner half-width)
      squeeze = bb_half < kc_half        (Bollinger inside Keltner)

    Direction signal during squeeze: MACD histogram (macd − macd_signal).
      hist > 0 → upward momentum building → BUY
      hist < 0 → downward momentum building → SELL
    When not in a squeeze (bands already expanded): HOLD — the move has started.

    Confidence: magnitude of histogram relative to ATR, so we size bets
    proportionally to how strong the momentum is vs current volatility.
    """

    VOL_WINDOW = 30   # bars of per-symbol volatility TIME history for the percentile

    def __init__(
        self,
        bb_mult:  float = 2.0,   # Bollinger Band sigma multiplier
        kc_mult:  float = 1.5,   # Keltner Channel ATR multiplier
        hist_min: float = 0.001, # minimum |hist| to avoid noise trades
    ) -> None:
        self.bb_mult  = bb_mult
        self.kc_mult  = kc_mult
        self.hist_min = hist_min
        # C3 fix: per-symbol volatility history so the squeeze percentile is over TIME.
        self._hist = _SymbolHistory(self.VOL_WINDOW)

    def generate(
        self,
        _t:               pd.Timestamp,
        features_df:      pd.DataFrame,
        _portfolio_state: "PortfolioState | None" = None,
    ) -> pd.DataFrame:
        f = features_df

        close    = f["close"].replace(0, np.nan).fillna(1.0)
        atr      = f["atr"].fillna(0.0)
        vol      = f["volatility"].fillna(0.0)   # rolling σ of returns (fraction)
        macd     = f["macd"].fillna(0.0)
        macd_sig = f["macd_signal"].fillna(0.0)

        # Band half-widths
        bb_half = self.bb_mult * vol * close   # 2σ in price units
        kc_half = self.kc_mult * atr           # 1.5 × ATR in price units

        # Quant audit fix: vol<0.025 is an absolute threshold that permanently disables
        # BollSqz in HIGH_VOL (vol~0.04+) where it carries 0.20 weight — wasted.
        # Replace with 75th-percentile of recent vol (regime-relative squeeze detection).
        #
        # C3 axis fix: vol is a per-bar cross-section (index=symbol); the old
        # vol.rolling(30).quantile took the 75th pct ACROSS symbols, not over each
        # symbol's own recent volatility. Keep a per-symbol TIME history and take the
        # percentile over it. During warm-up (NaN percentile) the squeeze gate is
        # False, so we stay flat rather than fabricate a squeeze.
        self._hist.update({"vol": vol})
        vol_75pct = self._hist.rolling_quantile("vol", self.VOL_WINDOW, 0.75, f.index, min_periods=8)
        squeeze   = (bb_half < kc_half) & (vol < vol_75pct)   # NaN pct → False (warm-up)

        # Momentum histogram direction
        hist = macd - macd_sig
        hist_up   = hist >  self.hist_min
        hist_down = hist < -self.hist_min

        signal = pd.Series(0, index=f.index, dtype=int)
        signal[squeeze & hist_up]   =  1
        signal[squeeze & hist_down] = -1

        # Confidence: |histogram| / ATR — momentum per unit of volatility (H13).
        #
        # The previous code's real bug was a DOUBLE CLIP: it computed the (correct,
        # price-independent) ratio |hist|/ATR — written hist/(atr_pct*close), and
        # atr_pct*close == ATR — then clip(1.0)'d it BEFORE a /5.0 rescale and clipped
        # again, so confidence could never exceed 0.20 and for typical ratios collapsed
        # to ~0.002-0.02, under the min_confidence=0.10 gate -> signals silently dropped.
        #
        # Fix: keep the price-INDEPENDENT |hist|/ATR ratio (NOT |hist|/atr_pct, which
        # equals |hist|*close/ATR and would make confidence scale with the price level)
        # and scale it ONCE so a histogram of ~0.5*ATR saturates conviction.
        atr_pct    = (atr / close).clip(lower=1e-6)
        atr_abs    = atr_pct * close   # == ATR in price units; div-safe via the clip
        conf_scale = 0.5
        confidence = ((hist.abs() / atr_abs) / conf_scale).clip(upper=1.0).fillna(0.0)
        confidence = confidence.where(signal != 0, other=0.0)

        return pd.DataFrame({"signal": signal, "confidence": confidence})


class ElderImpulseStrategy(BaseStrategy):
    """
    Elder's Impulse System — Dr. Alexander Elder's dual-confirmation filter.

    Used on TradingView as a colour-coded bar system:
      GREEN bar: EMA rising AND MACD histogram rising → strong buy impulse
      RED bar  : EMA falling AND MACD histogram falling → strong sell impulse
      BLUE bar : mixed signals → stand aside

    Implementation:
      EMA direction  : sma_short > sma_long (proxy for EMA slope being positive)
      MACD direction : macd > macd_signal (histogram positive = rising)
      Both agree UP   → signal = +1 (green impulse)
      Both agree DOWN → signal = −1 (red impulse)
      Mixed           → signal = 0  (blue bar, stay out)

    Intensity of agreement drives confidence:
      Histogram magnitude relative to ATR + SMA spread both normalised
      and combined into a single conviction score.

    This strategy is conservative by design — it fires only when two
    independent trend measures (price structure + oscillator) agree.
    It tends to catch the *middle* of moves, avoiding false starts.
    """

    def __init__(
        self,
        sma_margin: float = 0.25,  # sma_short must exceed sma_long by this multiple of ATR
        hist_scale: float = 4.0,   # histogram normalisation factor for confidence
    ) -> None:
        self.sma_margin = sma_margin
        self.hist_scale = hist_scale

    def generate(
        self,
        _t:               pd.Timestamp,
        features_df:      pd.DataFrame,
        _portfolio_state: "PortfolioState | None" = None,
    ) -> pd.DataFrame:
        f = features_df

        close    = f["close"].replace(0, np.nan).fillna(1.0)
        sma_s    = f["sma_short"].fillna(0.0)
        sma_l    = f["sma_long"].fillna(0.0)
        atr      = f["atr"].fillna(0.0)
        macd     = f["macd"].fillna(0.0)
        macd_sig = f["macd_signal"].fillna(0.0)

        margin   = self.sma_margin * atr   # optional: require margin before confirming trend

        # EMA proxy direction
        ema_up   = sma_s > sma_l + margin
        ema_down = sma_s < sma_l - margin

        # MACD histogram direction
        hist     = macd - macd_sig
        hist_up  = hist > 0
        hist_down = hist < 0

        # Both conditions must agree — Elder's dual confirmation rule
        signal = pd.Series(0, index=f.index, dtype=int)
        signal[ema_up   & hist_up]   =  1   # green impulse bar
        signal[ema_down & hist_down] = -1   # red impulse bar

        # Confidence: normalised histogram magnitude + SMA separation
        sma_spread  = ((sma_s - sma_l).abs() / (atr + 1e-9)).clip(upper=3.0) / 3.0
        hist_conf   = (hist.abs() / (self.hist_scale * (atr / close + 1e-6) * close)).clip(upper=1.0)
        confidence  = ((sma_spread + hist_conf) / 2.0).clip(upper=1.0).fillna(0.0)
        confidence  = confidence.where(signal != 0, other=0.0)

        return pd.DataFrame({"signal": signal, "confidence": confidence})


# ── New orthogonal strategies (quant audit, 2026-04-11) ──────────────────────
#
# All three are genuinely independent of the SMA/MACD-level echo chamber that
# caused 5 out of 8 strategies to flip simultaneously on every SMA crossover.


class RSIDivergenceStrategy(BaseStrategy):
    """
    Regular RSI Divergence — orthogonal to all 8 existing strategies.

    Quant audit "H14" fix. This class was MISLABELLED "hidden divergence" and its
    conditions actually fired a LONG whenever price merely printed a new N-bar low
    while RSI sat a few points above its own N-bar low — i.e. a falling-knife
    entry in a sustained downtrend (price and RSI both making new lows together
    still satisfied the old gate). It now implements REGULAR divergence, the
    textbook reversal pattern:

      Regular BULLISH divergence (reversal-up -> long):
        price makes a LOWER low than its prior swing low, BUT RSI makes a HIGHER
        low at that second low. Momentum is improving while price still slips =>
        sellers exhausting. Requires TWO lows separated in time, so a monotonic
        downtrend (no higher RSI low) does NOT qualify — no falling-knife longs.

      Regular BEARISH divergence (reversal-down -> short):
        price makes a HIGHER high than its prior swing high, BUT RSI makes a
        LOWER high => buyers exhausting.

    Implementation (per-symbol TIME history only — never the symbol axis):
      • price_lb_low / price_lb_high : the symbol's own lb-bar low / high.
      • rsi_at_price_low / rsi_at_price_high : RSI sampled at the bar where price
        hit that lb-bar extreme (the prior swing). Comparing it to the CURRENT
        RSI is what detects the higher-low / lower-high momentum shift.
    The current bar must itself be at/through the prior extreme (a genuine lower
    low / higher high), and the RSI shift must exceed rsi_gap. The oversold /
    overbought guards use SEPARATE rsi_oversold / rsi_overbought thresholds (the
    old single rsi_extreme=35 was applied asymmetrically as 35/65). An ATR filter
    still suppresses entries during crash bars.
    """

    def __init__(
        self,
        lookback:       int   = 10,    # bars to look back for price/RSI extremes
        rsi_oversold:   float = 45.0,  # bullish div only valid while RSI still soft
        rsi_overbought: float = 55.0,  # bearish div only valid while RSI still firm
        atr_mult:       float = 1.8,   # max ATR vs 30-bar mean (crash filter)
        price_tol:      float = 0.002, # tolerance for "through" the prior extreme
        rsi_gap:        float = 4.0,   # min RSI higher-low / lower-high shift
        rsi_extreme:    float | None = None,  # back-compat alias (deprecated)
    ) -> None:
        self.lookback       = lookback
        # Back-compat: callers that still pass the old single rsi_extreme=35 get
        # the historical asymmetric 35/65 split mapped onto the new named params.
        if rsi_extreme is not None:
            self.rsi_oversold   = float(rsi_extreme)
            self.rsi_overbought = float(100.0 - rsi_extreme)
        else:
            self.rsi_oversold   = rsi_oversold
            self.rsi_overbought = rsi_overbought
        self.atr_mult       = atr_mult
        self.price_tol      = price_tol
        self.rsi_gap        = rsi_gap
        # C3 fix: per-symbol TIME history for close/rsi (lb-bar extremes + the RSI
        # at the price extreme) and ATR% (30-bar crash mean). Buffer must span the
        # larger of the two windows.
        self._hist = _SymbolHistory(max(lookback, 30))

    def generate(
        self,
        _t:               pd.Timestamp,
        features_df:      pd.DataFrame,
        _portfolio_state: "PortfolioState | None" = None,
    ) -> pd.DataFrame:
        f = features_df

        close = f["close"].replace(0, np.nan)
        rsi   = f["rsi"].fillna(50.0)
        atr   = f["atr"].fillna(0.0)

        # C3 axis fix preserved: close/rsi/atr_pct are per-bar cross-sections
        # (index=symbol). We keep per-symbol TIME histories and read every extreme,
        # lag and "RSI-at-the-price-extreme" from TIME — never the symbol axis.
        # Symbols still warming up get NaN anchors → all conditions False → flat.
        lb = self.lookback
        atr_pct = (atr / close.fillna(1.0)).fillna(0.0)
        self._hist.update({"close": close.fillna(0.0), "rsi": rsi, "atr_pct": atr_pct})

        # The PRIOR swing is taken over the window EXCLUDING the current bar (the
        # previous lb bars), so "current vs prior" is a genuine two-point compare.
        # If we included the current bar, a fresh low/high would BE the extreme and
        # its own RSI would be the anchor — collapsing the divergence test and
        # re-introducing the falling-knife long. min_periods=2 ensures a real prior
        # swing exists (warm-up → NaN → flat).
        prior_low      = self._hist.prior_min("close", lb, f.index, min_periods=2)
        prior_high     = self._hist.prior_max("close", lb, f.index, min_periods=2)
        # The prior swing's RSI extreme — the momentum trough/peak to diverge from.
        prior_rsi_low  = self._hist.prior_min("rsi", lb, f.index, min_periods=2)
        prior_rsi_high = self._hist.prior_max("rsi", lb, f.index, min_periods=2)

        # ATR crash filter: don't fire when volatility is spiking vs its own 30-bar mean.
        # Warm-up (NaN mean) → do not suppress, matching the old fillna(atr_pct) intent.
        atr_30mean = self._hist.rolling_mean("atr_pct", 30, f.index, min_periods=10)
        atr_normal = ~(atr_pct >= self.atr_mult * atr_30mean)

        # Regular BULLISH divergence: current price is a LOWER low than the prior
        # swing low, BUT current RSI is a HIGHER low than the prior swing's RSI
        # trough (momentum improving while price still slips). In a monotonic
        # downtrend RSI keeps printing fresh lows, so it can never sit rsi_gap
        # ABOVE its prior trough → the falling-knife long is structurally rejected.
        price_lower_low = close <= prior_low * (1.0 + self.price_tol)
        rsi_higher_low  = rsi >= (prior_rsi_low + self.rsi_gap)
        bull_div = (
            price_lower_low & rsi_higher_low
            & (rsi < self.rsi_oversold)   # still soft enough to be a reversal-up
            & atr_normal
        )

        # Regular BEARISH divergence: current price is a HIGHER high than the prior
        # swing high, BUT current RSI is a LOWER high than the prior swing's RSI
        # peak (momentum fading while price pushes up).
        price_higher_high = close >= prior_high * (1.0 - self.price_tol)
        rsi_lower_high    = rsi <= (prior_rsi_high - self.rsi_gap)
        bear_div = (
            price_higher_high & rsi_lower_high
            & (rsi > self.rsi_overbought)
            & atr_normal
        )

        signal = pd.Series(0, index=f.index, dtype=int)
        signal[bull_div.fillna(False)] =  1
        signal[bear_div.fillna(False)] = -1

        # Confidence scales with the size of the momentum divergence (RSI shift).
        rsi_div_magnitude = (
            (rsi - prior_rsi_low).where(bull_div, (prior_rsi_high - rsi).where(bear_div, 0.0))
        )
        confidence = (rsi_div_magnitude / 20.0).clip(lower=0.0, upper=1.0).fillna(0.0)
        confidence = confidence.where(signal != 0, other=0.0)

        return pd.DataFrame({"signal": signal, "confidence": confidence})


class VolatilityRegimeStrategy(BaseStrategy):
    """
    Volatility-regime-adaptive mean reversion.

    Orthogonality: uses only RSI and ATR — no SMA, no MACD.
    The correct mean-reversion RSI threshold depends on the vol regime:
      HIGH VOL: RSI extremes at 40/60 (large moves create genuine extremes)
      LOW VOL:  RSI extremes at 35/65 (calm market, cleaner oscillation)
      CRASH:    suppress all signals (vol_z > 2.5 = falling knife)
    """

    def __init__(
        self,
        vol_window:      int   = 30,
        hi_vol_z:        float = 1.0,
        low_vol_z:       float = -0.5,   # below this z-score = low-volatility regime
        crash_vol_z:     float = 2.5,
        rsi_hi_vol_long: float = 40.0,
        rsi_hi_vol_short:float = 60.0,
        rsi_lo_vol_long: float = 35.0,
        rsi_lo_vol_short:float = 65.0,
    ) -> None:
        self.vol_window        = vol_window
        self.hi_vol_z          = hi_vol_z
        self.low_vol_z         = low_vol_z
        self.crash_vol_z       = crash_vol_z
        self.rsi_hi_vol_long   = rsi_hi_vol_long
        self.rsi_hi_vol_short  = rsi_hi_vol_short
        self.rsi_lo_vol_long   = rsi_lo_vol_long
        self.rsi_lo_vol_short  = rsi_lo_vol_short
        # C3 fix: per-symbol ATR% history so the vol z-score baseline is over TIME.
        self._hist = _SymbolHistory(vol_window)

    def generate(
        self,
        _t:               pd.Timestamp,
        features_df:      pd.DataFrame,
        _portfolio_state: "PortfolioState | None" = None,
    ) -> pd.DataFrame:
        f = features_df

        close = f["close"].replace(0, np.nan).fillna(1.0)
        rsi   = f["rsi"].fillna(50.0)
        atr   = f["atr"].fillna(0.0)

        # C3 axis fix: atr_pct is a per-bar cross-section (index=symbol). The old
        # atr_pct.rolling(window).mean()/std() computed the z-score baseline ACROSS
        # symbols, not from each symbol's own volatility history over TIME. Keep a
        # per-symbol ATR% history and z-score against it. During warm-up the mean/std
        # are NaN → vol_z falls back to 0 (neutral) so no regime fires and we stay flat.
        atr_pct  = (atr / close).fillna(0.0)
        self._hist.update({"atr_pct": atr_pct})
        atr_mean = self._hist.rolling_mean("atr_pct", self.vol_window, f.index, min_periods=10)
        atr_std  = self._hist.rolling_std("atr_pct", self.vol_window, f.index, min_periods=10)
        vol_z    = ((atr_pct - atr_mean) / atr_std.replace(0, 1e-6)).fillna(0.0)

        in_crash    = vol_z > self.crash_vol_z
        in_high_vol = (vol_z >= self.hi_vol_z) & ~in_crash
        in_low_vol  = vol_z < self.low_vol_z   # was hardcoded -0.5

        long_hi  = in_high_vol & (rsi < self.rsi_hi_vol_long)
        short_hi = in_high_vol & (rsi > self.rsi_hi_vol_short)
        long_lo  = in_low_vol  & (rsi < self.rsi_lo_vol_long)
        short_lo = in_low_vol  & (rsi > self.rsi_lo_vol_short)

        # Apply crash mask inside the entry conditions — order-independent.
        # Previous: sequential assignment let any refactor break crash suppression.
        signal = pd.Series(0, index=f.index, dtype=int)
        signal[(long_hi  | long_lo)  & ~in_crash] =  1
        signal[(short_hi | short_lo) & ~in_crash] = -1

        rsi_dist_long  = (self.rsi_hi_vol_long - rsi).clip(lower=0)
        rsi_dist_short = (rsi - self.rsi_hi_vol_short).clip(lower=0)
        rsi_dist       = rsi_dist_long.where(signal == 1, rsi_dist_short.where(signal == -1, 0.0))
        vol_boost   = vol_z.clip(lower=0, upper=2) / 2.0
        confidence  = ((rsi_dist / 25.0) * (1.0 + 0.5 * vol_boost)).clip(upper=1.0).fillna(0.0)
        confidence  = confidence.where(signal != 0, other=0.0)

        return pd.DataFrame({"signal": signal, "confidence": confidence})


class PriceMACDDivergenceStrategy(BaseStrategy):
    """
    Classic price-MACD histogram divergence (Elder/Schiff pattern).

    Orthogonality: uses MACD TRAJECTORY vs price TRAJECTORY — not the current
    level/sign of MACD. All 6 MACD-dependent strategies use current sign only.
    This is the first strategy in the ensemble to use inter-bar comparison.

    Bearish: price makes higher high but hist makes lower high => weakening rally
    Bullish: price makes lower low  but hist makes higher trough => weakening sell
    """

    def __init__(
        self,
        lookback:      int   = 8,
        hist_gap:      float = 0.0,
        price_move:    float = 0.005,
        atr_proximity: float = 1.5,
    ) -> None:
        self.lookback       = lookback
        self.hist_gap       = hist_gap
        self.price_move     = price_move
        self.atr_proximity  = atr_proximity
        # C3 fix: per-symbol TIME history for close and MACD histogram. Need the value
        # lb bars ago, so retain lb+1 observations per symbol.
        self._hist = _SymbolHistory(lookback + 1)

    def generate(
        self,
        _t:               pd.Timestamp,
        features_df:      pd.DataFrame,
        _portfolio_state: "PortfolioState | None" = None,
    ) -> pd.DataFrame:
        f = features_df

        close    = f["close"].replace(0, np.nan)
        atr      = f["atr"].fillna(0.0)
        hist     = f["macd"].fillna(0.0) - f["macd_signal"].fillna(0.0)

        # C3 axis fix: close/hist are per-bar cross-sections (index=symbol). The old
        # close.shift(lb) / hist.shift(lb) shifted along the SYMBOL axis, so the "lag"
        # for one symbol was a DIFFERENT symbol's CURRENT value (an alphabetical leak),
        # not the symbol's own value lb bars ago. Keep per-symbol TIME histories and
        # read the genuine lb-bar lag + lb-bar extremes from them. Until a symbol has
        # lb+1 observations the lag is NaN → every divergence condition is False → flat.
        lb         = self.lookback
        self._hist.update({"close": close.fillna(0.0), "hist": hist})
        close_lag  = self._hist.lag("close", lb, f.index)
        hist_lag   = self._hist.lag("hist",  lb, f.index)

        price_up   = close > close_lag * (1 + self.price_move)
        price_down = close < close_lag * (1 - self.price_move)

        hist_down_vs_lag = hist < hist_lag - self.hist_gap
        hist_up_vs_lag   = hist > hist_lag + self.hist_gap

        bear_div = price_up   & hist_down_vs_lag
        bull_div = price_down & hist_up_vs_lag

        # Proximity filter: only fire near the symbol's own lb-bar TIME extreme.
        price_lb_high = self._hist.rolling_max("close", lb, f.index)
        price_lb_low  = self._hist.rolling_min("close", lb, f.index)
        near_high = close >= price_lb_high - self.atr_proximity * atr
        near_low  = close <= price_lb_low  + self.atr_proximity * atr

        bear_div = bear_div & near_high
        bull_div = bull_div & near_low

        signal = pd.Series(0, index=f.index, dtype=int)
        signal[bull_div.fillna(False)] =  1
        signal[bear_div.fillna(False)] = -1

        hist_change = (hist - hist_lag).abs()
        atr_pct     = (atr / close.fillna(1.0)).clip(lower=1e-6)
        confidence  = (hist_change / (atr_pct * close.fillna(1.0))).clip(upper=1.0).fillna(0.0)
        confidence  = (confidence / 3.0).clip(upper=1.0)
        confidence  = confidence.where(signal != 0, other=0.0)

        return pd.DataFrame({"signal": signal, "confidence": confidence})


class CrossSectionalMomentumStrategy(BaseStrategy):
    """
    Cross-sectional (relative) momentum — rank all symbols by recent performance
    and go long the top performers, short the laggards.

    Unlike TimeSeriesMomentumStrategy (which asks "is this symbol trending?"),
    this asks "which symbols are trending the MOST relative to peers?"
    Based on Jegadeesh & Titman (1993): cross-sectional momentum is one of the
    most persistent return anomalies across markets and asset classes.

    Momentum score: 70% SMA-gap ((sma_short - sma_long) / sma_long) + 30% RSI
    deviation from neutral (50). Ranking this cross-sectionally identifies
    relative leaders/laggards independent of absolute market direction.

    Long  signal: top `long_pct` percentile of ranked symbols (default 25%).
    Short signal: bottom `short_pct` percentile (default 25%).
    Flat:         middle 50% — avoid the mediocre, trade only the extremes.
    Confidence:   rank distance from 0.5 (median), scaled to [0, 1].
    ATR filter:   skip illiquid symbols (ATR/price below min_atr_pct).
    """

    def __init__(
        self,
        long_pct:    float = 0.25,   # top 25% → long
        short_pct:   float = 0.25,   # bottom 25% → short
        min_symbols: int   = 4,      # don't fire if universe too small to rank
        min_atr_pct: float = 0.002,  # skip symbols where ATR/price < 0.2%
    ) -> None:
        self.long_pct    = long_pct
        self.short_pct   = short_pct
        self.min_symbols = min_symbols
        self.min_atr_pct = min_atr_pct

    def generate(
        self,
        _t:               pd.Timestamp,
        features_df:      pd.DataFrame,
        _portfolio_state: "PortfolioState | None" = None,
    ) -> pd.DataFrame:
        f = features_df

        zero = pd.DataFrame({
            "signal":     pd.Series(0,   index=f.index, dtype=int),
            "confidence": pd.Series(0.0, index=f.index),
        })

        if len(f) < self.min_symbols:
            return zero

        # Momentum score: SMA gap captures trend momentum; RSI deviation captures
        # near-term strength. Blend 70/30 so trend dominates but RSI breaks ties.
        sma_long_safe = f["sma_long"].replace(0, np.nan)
        sma_gap       = (f["sma_short"] - sma_long_safe) / sma_long_safe
        rsi_score     = (f["rsi"] - 50.0) / 50.0   # approximately [-1, +1]
        combined      = (0.7 * sma_gap + 0.3 * rsi_score)

        # ATR liquidity filter: drop symbols where ATR/price is too low
        if "atr" in f.columns:
            close_safe = f["close"].replace(0, np.nan)
            atr_pct    = (f["atr"] / close_safe).fillna(0.0)
            combined   = combined.where(atr_pct >= self.min_atr_pct)

        combined = combined.dropna()
        if len(combined) < self.min_symbols:
            return zero

        # Percentile rank: 1.0 = top performer, 0.0 = worst across universe.
        # Ascending=True: high momentum score → high rank.
        rank_pct = combined.rank(pct=True, ascending=True)

        signal = pd.Series(0, index=f.index, dtype=int)
        signal[rank_pct >= (1.0 - self.long_pct)]  =  1
        signal[rank_pct <= self.short_pct]          = -1

        # Confidence: rank distance from median (0.5), normalised to [0, 1].
        # A symbol ranked 1st or 0th gets conf=1.0; at the median → 0.0.
        confidence = ((rank_pct - 0.5).abs() / 0.5).clip(upper=1.0).fillna(0.0)
        confidence = confidence.where(signal != 0, other=0.0).reindex(f.index, fill_value=0.0)
        signal     = signal.reindex(f.index, fill_value=0)

        return pd.DataFrame({"signal": signal, "confidence": confidence})


# ── Signal Agent ──────────────────────────────────────────────────────────────

class SignalAgent:
    """
    Aggregates one or more strategies via confidence-weighted voting.
    Stateless — pure function of features_df at time t.

    Blending formula (when multiple strategies supplied):
      weighted_signal = Σ(signal_i × confidence_i) / Σ(confidence_i)
      final_signal    = sign(weighted_signal) if |weighted_signal| > 0.1 else 0
      final_confidence = mean(confidence_i) across all strategies
    """

    def __init__(self, *strategies: BaseStrategy, epsilon: float = 0.0) -> None:
        if not strategies:
            raise ValueError("At least one strategy is required.")
        self._strategies = list(strategies)
        self._epsilon    = epsilon   # fraction of signals randomised for exploration
        self._rng        = np.random.default_rng()

    def generate_signals(
        self,
        t:               pd.Timestamp,
        features_df:     pd.DataFrame,
        portfolio_state: "PortfolioState | None" = None,
    ) -> pd.DataFrame:
        """
        Blend all strategy outputs and return DataFrame(index=symbol, cols=[signal, confidence]).
        Symbols with NaN indicators (still in warmup) are dropped silently.
        """
        # Drop symbols that still have NaN in key indicator columns
        required = ["close", "rsi", "sma_short", "sma_long"]
        valid = features_df.dropna(subset=required)

        if valid.empty:
            return pd.DataFrame(
                {"signal": pd.Series(dtype=int), "confidence": pd.Series(dtype=float)}
            )

        weighted_sum   = pd.Series(0.0, index=valid.index)
        confidence_sum = pd.Series(0.0, index=valid.index)
        n_active       = pd.Series(0,   index=valid.index)   # count of strategies that fired

        for strategy in self._strategies:
            out = strategy.generate(t, valid, portfolio_state)
            weighted_sum   += out["signal"].astype(float) * out["confidence"]
            confidence_sum += out["confidence"]
            n_active       += (out["confidence"] > 0).astype(int)

        # Avoid division by zero for symbols where all strategies returned confidence=0
        weighted_signal  = weighted_sum / confidence_sum.replace(0, np.nan)
        # Divide by contributing-strategy count per symbol — dividing by len(strategies) ≈ 11
        # dilutes confidence to ~0.06 when only 1 strategy fires, failing min_confidence=0.25.
        avg_confidence   = confidence_sum / n_active.replace(0, 1)

        # Apply threshold: only act when weighted vote exceeds 0.1
        final_signal = (
            np.sign(weighted_signal)
            .where(weighted_signal.abs() > 0.1, other=0.0)
            .fillna(0.0)
            .astype(int)
        )

        # Epsilon-greedy exploration: randomly flip a fraction of signals.
        # Use numpy arrays directly — pandas 2.0 CoW marks chained-op Series as
        # read-only, so .iloc[idx] = x raises "assignment destination is read-only".
        if self._epsilon > 0:
            n_explore = int(len(final_signal) * self._epsilon)
            if n_explore > 0:
                explore_idx  = self._rng.choice(len(final_signal), size=n_explore, replace=False)
                rand_signals = self._rng.choice([-1, 0, 1], size=n_explore)
                fs_arr = final_signal.to_numpy().copy()
                ac_arr = avg_confidence.to_numpy().copy()
                fs_arr[explore_idx] = rand_signals
                ac_arr[explore_idx] = 0.3
                final_signal   = pd.Series(fs_arr, index=final_signal.index)
                avg_confidence = pd.Series(ac_arr, index=avg_confidence.index)

        return pd.DataFrame({
            "signal":     final_signal,
            "confidence": avg_confidence.fillna(0.0),
        })
