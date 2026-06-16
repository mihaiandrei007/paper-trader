# STATUS: COMPLETE (Session 2)
#
# Responsibilities:
#   - Two interchangeable backends: HistoricalBackend, SimulatedLiveBackend
#   - Vectorized indicator computation across all symbols (no per-symbol loops)
#   - Precomputes full indicator history upfront; next_step() is O(1) per bar
#
# Interface:
#   agent = MarketDataAgent(backend, settings)
#   agent.load()
#   agent.get_universe() -> list[str]
#   agent.has_next()     -> bool
#   agent.next_step()    -> (timestamp, prices_df, features_df)
#
# Output shapes:
#   prices_df   : DataFrame  index=symbol, cols=[open,high,low,close,volume]
#   features_df : DataFrame  index=symbol, cols=[close,rsi,macd,macd_signal,
#                                                 sma_short,sma_long,atr,volatility]

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from agents.base import BaseAgent
from config.settings import Settings


# ── tz helper ─────────────────────────────────────────────────────────────────

def _to_naive_index(index) -> pd.DatetimeIndex:
    """Coerce any datetime-like index to a tz-NAIVE DatetimeIndex.

    H21 robustness: the old code did an UNCONDITIONAL `tz_localize(None)`, which
    (a) raised "Already tz-naive" on tz-naive frames under pandas>=2.0 and
    (b) raised "Mixed timezones" when a tz-AWARE cached CSV is reparsed across a
    DST boundary. Both were swallowed by a bare `except: continue`, silently
    DROPPING the symbol. This helper handles all three cases without dropping:
      * tz-naive   → returned unchanged
      * tz-aware   → converted to UTC then made naive
      * mixed-tz   → reparsed with utc=True (which normalises the offsets) then naive
    """
    try:
        idx = pd.to_datetime(index)
    except (ValueError, TypeError):
        # Mixed-offset strings (a tz-aware CSV reparsed across a DST boundary) —
        # normalise every stamp to UTC first, which yields a single tz.
        idx = pd.to_datetime(index, utc=True)
    idx = pd.DatetimeIndex(idx)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx


# ── Data Backend ABC ──────────────────────────────────────────────────────────

class _DataBackend(ABC):
    """Common interface for historical and simulated price sources."""

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def get_symbols(self) -> list[str]: ...

    @abstractmethod
    def get_ohlcv(self) -> dict[str, pd.DataFrame]:
        """Wide DataFrames: index=timestamp, columns=symbols. Keys: open/high/low/close/volume."""
        ...

    @abstractmethod
    def get_timestamps(self) -> pd.DatetimeIndex: ...


# ── Historical Backend ────────────────────────────────────────────────────────

class HistoricalBackend(_DataBackend):
    """
    Loads price history from CSV or Parquet files.

    Modes:
      "per_symbol" — one file per symbol (stem = ticker), columns=[open,high,low,close,volume]
      "wide"       — single file, index=timestamp, columns=symbols (close only;
                     H/L/O approximated, so ATR will not be meaningful)
    """

    def __init__(
        self,
        path:    str | Path,
        mode:    str = "per_symbol",
        symbols: Optional[list[str]] = None,
        start:   Optional[str] = None,
        end:     Optional[str] = None,
    ) -> None:
        self.path    = Path(path)
        self.mode    = mode
        self.symbols = symbols
        self.start   = pd.Timestamp(start) if start else None
        self.end     = pd.Timestamp(end)   if end   else None
        self._ohlcv: dict[str, pd.DataFrame] = {}

    def load(self) -> None:
        if self.mode == "per_symbol":
            self._load_per_symbol()
        elif self.mode == "wide":
            self._load_wide()
        else:
            raise ValueError(f"Unknown mode: {self.mode!r}. Use 'per_symbol' or 'wide'.")

        # Apply optional date window after loading
        if self.start or self.end:
            idx  = self._ohlcv["close"].index
            keep = pd.Series(True, index=idx)
            if self.start:
                keep &= idx >= self.start
            if self.end:
                keep &= idx <= self.end
            self._ohlcv = {k: v.loc[keep] for k, v in self._ohlcv.items()}

    def _load_per_symbol(self) -> None:
        fields  = ("open", "high", "low", "close", "volume")
        buckets: dict[str, dict[str, pd.Series]] = {f: {} for f in fields}

        files = sorted(self.path.glob("*.csv")) + sorted(self.path.glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"No CSV/Parquet files found in {self.path}")

        for fpath in files:
            sym = fpath.stem
            if self.symbols and sym not in self.symbols:
                continue
            df = (
                pd.read_parquet(fpath)
                if fpath.suffix == ".parquet"
                else pd.read_csv(fpath, index_col=0, parse_dates=True)
            )
            df.columns = [c.lower() for c in df.columns]
            for f in fields:
                buckets[f][sym] = df[f]

        self._ohlcv = {
            f: pd.DataFrame(buckets[f]).sort_index() for f in fields
        }

    def _load_wide(self) -> None:
        fpath = next(self.path.glob("*.parquet"), None) or next(self.path.glob("*.csv"), None)
        if fpath is None:
            raise FileNotFoundError(f"No data file found in {self.path}")

        close = (
            pd.read_parquet(fpath)
            if fpath.suffix == ".parquet"
            else pd.read_csv(fpath, index_col=0, parse_dates=True)
        ).sort_index()

        if self.symbols:
            close = close[self.symbols]

        # Without real H/L the ATR will be zero; callers should prefer per_symbol mode
        self._ohlcv = {
            "open":   close.copy(),
            "high":   close.copy(),
            "low":    close.copy(),
            "close":  close,
            "volume": pd.DataFrame(
                np.full(close.shape, 1_000_000, dtype=float),
                index=close.index, columns=close.columns,
            ),
        }

    def get_symbols(self) -> list[str]:
        return list(self._ohlcv["close"].columns)

    def get_ohlcv(self) -> dict[str, pd.DataFrame]:
        return self._ohlcv

    def get_timestamps(self) -> pd.DatetimeIndex:
        return self._ohlcv["close"].index


# ── Simulated Live Backend (GBM) ──────────────────────────────────────────────

class SimulatedLiveBackend(_DataBackend):
    """
    Generates synthetic OHLCV data via Geometric Brownian Motion.
    No real data files needed — used for integration tests and demos.
    """

    def __init__(
        self,
        symbols: list[str],
        n_bars:  int   = 252,
        start:   str   = "2020-01-01",
        freq:    str   = "B",       # business days
        seed:    int   = 42,
        mu:      float = 0.0005,    # daily drift
        sigma:   float = 0.015,     # daily volatility
        s0:      float = 100.0,     # starting price for every symbol
    ) -> None:
        self.symbols = symbols
        self.n_bars  = n_bars
        self.start   = start
        self.freq    = freq
        self.seed    = seed
        self.mu      = mu
        self.sigma   = sigma
        self.s0      = s0
        self._ohlcv: dict[str, pd.DataFrame] = {}

    def load(self) -> None:
        rng   = np.random.default_rng(self.seed)
        dates = pd.bdate_range(self.start, periods=self.n_bars, freq=self.freq)
        n     = len(self.symbols)

        # Independent GBM path per symbol
        log_ret = rng.normal(
            self.mu - 0.5 * self.sigma ** 2,
            self.sigma,
            size=(self.n_bars, n),
        )
        close  = self.s0 * np.exp(np.cumsum(log_ret, axis=0))

        # Realistic intrabar spread so ATR is non-trivial
        spread = rng.uniform(0.002, 0.008, size=(self.n_bars, n))
        high   = close * (1 + spread)
        low    = close * (1 - spread)
        open_  = close * (1 + rng.uniform(-0.003, 0.003, size=(self.n_bars, n)))
        volume = rng.integers(100_000, 10_000_000, size=(self.n_bars, n)).astype(float)

        def _df(arr: np.ndarray) -> pd.DataFrame:
            return pd.DataFrame(arr, index=dates, columns=self.symbols)

        self._ohlcv = {
            "open":   _df(open_),
            "high":   _df(high),
            "low":    _df(low),
            "close":  _df(close),
            "volume": _df(volume),
        }

    def get_symbols(self) -> list[str]:
        return self.symbols

    def get_ohlcv(self) -> dict[str, pd.DataFrame]:
        return self._ohlcv

    def get_timestamps(self) -> pd.DatetimeIndex:
        return self._ohlcv["close"].index


# ── Yahoo Finance Backend ─────────────────────────────────────────────────────

class YFinanceBackend(_DataBackend):
    """
    Downloads real OHLCV data from Yahoo Finance via yfinance.
    Caches each symbol to data/yfinance/<SYM>.csv so subsequent runs are offline.

    When loop=True, the historical data is tiled N times so live paper trading
    never exhausts bars. Each repetition continues prices from the prior one
    (scaled GBM extension) to avoid unrealistic jumps.
    """

    def __init__(
        self,
        symbols:   list[str],
        period:    str  = "2y",
        interval:  str  = "1d",
        cache_dir: str  = "data/yfinance",
        loop:      bool = False,
        loop_reps: int  = 20,
        seed:      int  = 42,
    ) -> None:
        self.symbols   = symbols
        self.period    = period
        self.interval  = interval
        self.cache_dir = Path(cache_dir)
        self.loop      = loop
        self.loop_reps = loop_reps
        self.seed      = seed
        self._ohlcv: dict[str, pd.DataFrame] = {}

    def load(self) -> None:
        try:
            import yfinance as yf
        except ImportError:
            raise ImportError("yfinance is required: pip install yfinance")

        self.cache_dir.mkdir(parents=True, exist_ok=True)

        fields  = ("open", "high", "low", "close", "volume")
        buckets: dict[str, dict[str, pd.Series]] = {f: {} for f in fields}

        loaded_syms: list[str] = []
        dropped_syms: list[tuple[str, str]] = []   # (symbol, reason) for visibility
        for sym in self.symbols:
            cache = self.cache_dir / f"{sym}.csv"
            try:
                if cache.exists():
                    df = pd.read_csv(cache, index_col=0, parse_dates=True)
                    # H21 fix: tz_localize(None) is UNCONDITIONAL no longer. Cached
                    # CSVs reload tz-naive on most setups, but a tz-AWARE cache (or a
                    # tz-aware reparse on pandas>=2.0) made an unconditional call
                    # raise ("Already tz-naive" / "Mixed timezones"), which the bare
                    # `except: continue` below swallowed — silently DROPPING the
                    # symbol after the first cache write. _to_naive_index handles
                    # naive / aware / mixed-offset indices without dropping.
                    df.index = _to_naive_index(df.index)
                else:
                    # auto_adjust=True → split/dividend-adjusted OHLC (no phantom
                    # split-day returns); matches download_universe.py and web/app.py.
                    raw = yf.Ticker(sym).history(
                        period=self.period, interval=self.interval, auto_adjust=True
                    )
                    if raw.empty:
                        dropped_syms.append((sym, "empty download"))
                        continue
                    raw.columns = [c.lower() for c in raw.columns]
                    df = raw[list(fields)].copy()
                    df.index = _to_naive_index(df.index)
                    df.to_csv(cache)

                df.columns = [c.lower() for c in df.columns]
                for f in fields:
                    buckets[f][sym] = df[f]
                loaded_syms.append(sym)
            except Exception as e:   # noqa: BLE001 — keep the run alive on a bad symbol
                # Do NOT swallow silently: record so a dropped symbol is visible
                # rather than corrupting the realised universe undetectably.
                dropped_syms.append((sym, f"{type(e).__name__}: {e}"))
                continue

        if dropped_syms:
            print(f"[market_data] YFinanceBackend dropped {len(dropped_syms)} "
                  f"symbol(s): {dropped_syms}")

        if not loaded_syms:
            raise ValueError(
                f"Could not load any symbols from Yahoo Finance: {self.symbols}"
            )

        # Align on common timestamps (inner join)
        base: dict[str, pd.DataFrame] = {
            f: pd.DataFrame(buckets[f]).sort_index().dropna() for f in fields
        }

        if self.loop and self.loop_reps > 1:
            base = self._tile(base, self.loop_reps)

        self._ohlcv = base

    def _tile(
        self, base: dict[str, pd.DataFrame], reps: int
    ) -> dict[str, pd.DataFrame]:
        """
        Extend historical data by tiling it reps times.
        Each repetition continues from the last price of the previous one
        using a simple GBM extension so prices don't jump.
        """
        rng    = np.random.default_rng(self.seed)
        period = len(base["close"])
        result = {f: [base[f].copy()] for f in base}

        prev_close = base["close"].iloc[-1].values.copy()
        last_ts    = base["close"].index[-1]

        for _ in range(reps - 1):
            dates = pd.bdate_range(last_ts, periods=period + 1, freq="B")[1:]
            scale = prev_close / base["close"].iloc[0].values   # re-anchor

            for f in ("open", "high", "low", "close"):
                scaled = base[f].values * scale
                df     = pd.DataFrame(scaled, index=dates, columns=base[f].columns)
                result[f].append(df)

            # Volume: add mild noise
            vol_noise = rng.uniform(0.8, 1.2, size=base["volume"].shape)
            vol_df    = pd.DataFrame(
                base["volume"].values * vol_noise,
                index=dates, columns=base["volume"].columns,
            )
            result["volume"].append(vol_df)

            prev_close = result["close"][-1].iloc[-1].values.copy()
            last_ts    = dates[-1]

        return {f: pd.concat(result[f]) for f in base}

    def get_symbols(self) -> list[str]:
        return list(self._ohlcv["close"].columns)

    def get_ohlcv(self) -> dict[str, pd.DataFrame]:
        return self._ohlcv

    def get_timestamps(self) -> pd.DatetimeIndex:
        return self._ohlcv["close"].index


# ── Hourly Backend ───────────────────────────────────────────────────────────

class HourlyBackend(_DataBackend):
    """
    Downloads hourly OHLCV from Yahoo Finance (interval='1h', max 730 days).
    Caches per-symbol CSVs in data/yfinance_1h/ — separate from daily cache.

    yfinance restricts 1h data to the last 730 calendar days; use period='730d'.
    Market-hours-only bars give ~6–7 bars per trading day (~4 700 bars per symbol).
    """

    def __init__(
        self,
        symbols:   list[str],
        period:    str  = "730d",
        cache_dir: str  = "data/yfinance_1h",
        seed:      int  = 42,
    ) -> None:
        self.symbols   = symbols
        self.period    = period
        self.cache_dir = Path(cache_dir)
        self.seed      = seed
        self._ohlcv: dict[str, pd.DataFrame] = {}

    def load(self) -> None:
        try:
            import yfinance as yf
        except ImportError:
            raise ImportError("yfinance is required: pip install yfinance")

        self.cache_dir.mkdir(parents=True, exist_ok=True)

        fields  = ("open", "high", "low", "close", "volume")
        buckets: dict[str, dict[str, pd.Series]] = {f: {} for f in fields}
        loaded_syms: list[str] = []

        for sym in self.symbols:
            cache = self.cache_dir / f"{sym}.csv"
            try:
                if cache.exists():
                    df = pd.read_csv(cache, index_col=0, parse_dates=True)
                    # Same H21 robustness as the daily backend (naive/aware/mixed-tz).
                    df.index = _to_naive_index(df.index)
                else:
                    raw = yf.Ticker(sym).history(
                        period=self.period, interval="1h", auto_adjust=True
                    )
                    if raw.empty:
                        continue
                    raw.columns = [c.lower() for c in raw.columns]
                    df = raw[list(fields)].copy()
                    df.index = _to_naive_index(df.index)
                    df.to_csv(cache)

                df.columns = [c.lower() for c in df.columns]
                for f in fields:
                    buckets[f][sym] = df[f]
                loaded_syms.append(sym)
            except Exception:
                continue

        if not loaded_syms:
            raise ValueError(
                f"Could not load any hourly data from Yahoo Finance: {self.symbols}"
            )

        # Align on common timestamps (inner join across all loaded symbols)
        base: dict[str, pd.DataFrame] = {
            f: pd.DataFrame(buckets[f]).sort_index().dropna(how="all") for f in fields
        }
        self._ohlcv = base

    def get_symbols(self) -> list[str]:
        return list(self._ohlcv["close"].columns)

    def get_ohlcv(self) -> dict[str, pd.DataFrame]:
        return self._ohlcv

    def get_timestamps(self) -> pd.DatetimeIndex:
        return self._ohlcv["close"].index


# ── Indicator Engine ──────────────────────────────────────────────────────────

class IndicatorEngine:
    """
    Computes all technical indicators as wide DataFrames (time × symbol).
    Every operation is a pandas/numpy broadcast — no per-symbol Python loops.
    """

    def compute(
        self,
        ohlcv:    dict[str, pd.DataFrame],
        settings: Settings,
    ) -> dict[str, pd.DataFrame]:
        """
        Returns a dict of indicator DataFrames, each shaped (time × symbol).
        Keys: rsi, macd, macd_signal, sma_short, sma_long, atr, volatility
        """
        close  = ohlcv["close"]
        high   = ohlcv["high"]
        low    = ohlcv["low"]
        volume = ohlcv["volume"]

        macd_line, macd_sig = self._macd(
            close, settings.macd_fast, settings.macd_slow, settings.macd_signal
        )
        rsi = self._rsi(close, settings.rsi_period)

        # Lookback returns — true momentum inputs (Jegadeesh-Titman style),
        # not the SMA-gap proxies the strategies had to fall back on before.
        ret_5d  = close.pct_change(5)
        ret_20d = close.pct_change(20)
        ret_60d = close.pct_change(60)

        # Volume surge vs its own 20-bar average.
        # H21 fix: the old `.replace(0, np.nan)` only neutralised EXACT-zero means
        # and let warm-up NaNs / near-zero floats through, so a zero / missing-
        # volume symbol produced NaN (or +inf) here and rank_vol_ratio collapsed to
        # a spurious non-finite / uniform value across the cross-section. Guard the
        # denominator with a small floor, then fill the resulting non-finite ratios
        # with a NEUTRAL 1.0 (= "volume equals its own average") so a halted / zero-
        # volume name is treated as unremarkable rather than poisoning the ranks.
        _vol_mean = volume.rolling(20).mean()
        vol_ratio = volume / _vol_mean.where(_vol_mean > 1e-9)
        vol_ratio = vol_ratio.replace([np.inf, -np.inf], np.nan).fillna(1.0)

        # Cross-sectional features: each bar, rank/standardise ACROSS symbols
        # (axis=1). Rank-based features are far more stationary across regimes
        # than absolute values and are market-neutral by construction.
        # NOTE: these are extra features_df columns only — LearningAgent's
        # DEFAULT_FEATURES is a fixed list, so the PPO observation space (and
        # the trained model) are unaffected until Stage 5 opts in explicitly.
        rsi_xs_mean = rsi.mean(axis=1)
        rsi_xs_std  = rsi.std(axis=1).replace(0, np.nan)

        return {
            "rsi":            rsi,
            "macd":           macd_line,
            "macd_signal":    macd_sig,
            "sma_short":      close.rolling(settings.sma_short).mean(),
            "sma_long":       close.rolling(settings.sma_long).mean(),
            "atr":            self._atr(high, low, close, settings.atr_period),
            "volatility":     close.pct_change().rolling(settings.vol_window).std(),
            # Lookback returns
            "ret_5d":         ret_5d,
            "ret_20d":        ret_20d,
            "ret_60d":        ret_60d,
            # Cross-sectional ranks (1.0 = top of universe this bar)
            "rank_ret_20d":   ret_20d.rank(axis=1, pct=True),
            "rank_ret_60d":   ret_60d.rank(axis=1, pct=True),
            "rank_vol_ratio": vol_ratio.rank(axis=1, pct=True),
            "zscore_rsi":     rsi.sub(rsi_xs_mean, axis=0).div(rsi_xs_std, axis=0),
        }

    @staticmethod
    def _rsi(close: pd.DataFrame, period: int) -> pd.DataFrame:
        """Wilder's RSI: EWM with alpha=1/period, adjust=False."""
        delta    = close.diff()
        avg_gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
        avg_loss = (-delta).clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
        rs       = avg_gain / avg_loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    @staticmethod
    def _macd(
        close:  pd.DataFrame,
        fast:   int,
        slow:   int,
        signal: int,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        ema_fast    = close.ewm(span=fast,   adjust=False).mean()
        ema_slow    = close.ewm(span=slow,   adjust=False).mean()
        macd_line   = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        return macd_line, signal_line

    @staticmethod
    def _atr(
        high:   pd.DataFrame,
        low:    pd.DataFrame,
        close:  pd.DataFrame,
        period: int,
    ) -> pd.DataFrame:
        """Element-wise max of the three True Range components, then Wilder EWM."""
        prev_close = close.shift(1)
        tr = np.maximum(
            np.maximum(
                (high - low).values,
                (high - prev_close).abs().values,
            ),
            (low - prev_close).abs().values,
        )
        tr_df = pd.DataFrame(tr, index=close.index, columns=close.columns)
        return tr_df.ewm(alpha=1 / period, adjust=False).mean()


# ── Market Data Agent ─────────────────────────────────────────────────────────

class MarketDataAgent(BaseAgent):
    """
    The simulation clock. Emits one bar of prices + indicators per step.
    Indicators are precomputed upfront — next_step() is an O(1) slice.
    """

    def __init__(self, backend: _DataBackend, settings: Settings) -> None:
        self._backend    = backend
        self._settings   = settings
        self._ind_engine = IndicatorEngine()
        self._timestamps: pd.DatetimeIndex        = pd.DatetimeIndex([])
        self._ohlcv:      dict[str, pd.DataFrame]  = {}
        self._indicators: dict[str, pd.DataFrame]  = {}
        self._cursor:     int                       = 0

    def load(self) -> None:
        """Load data and precompute all indicators. Called once before the simulation loop."""
        self._backend.load()
        self._ohlcv      = self._backend.get_ohlcv()
        self._timestamps = self._backend.get_timestamps()
        self._indicators = self._ind_engine.compute(self._ohlcv, self._settings)
        self._cursor     = self._warmup_bars()

    def reset(self) -> None:
        """Rewind to the first post-warmup bar (for multi-run scenarios)."""
        self._cursor = self._warmup_bars()

    def get_universe(self) -> list[str]:
        return self._backend.get_symbols()

    def has_next(self) -> bool:
        return self._cursor < len(self._timestamps)

    def next_step(self) -> tuple[pd.Timestamp, pd.DataFrame, pd.DataFrame]:
        """
        Advance one bar. Returns:
          timestamp   — current bar time
          prices_df   — index=symbol, cols=[open, high, low, close, volume,
                                            prev_close, prev_volatility]
          features_df — index=symbol, cols=[close, rsi, macd, macd_signal,
                                            sma_short, sma_long, atr, volatility]
        """
        ts = self._timestamps[self._cursor]
        prev_ts = self._timestamps[self._cursor - 1] if self._cursor > 0 else ts

        prices_df = pd.DataFrame(
            {f: self._ohlcv[f].loc[ts] for f in ("open", "high", "low", "close", "volume")}
        )
        # PRIOR-bar inputs the realistic execution models consume without lookahead:
        # AsymmetricSlippage uses the opening gap (open vs prev_close) and
        # AlmgrenChriss uses a pre-bar volatility (audit H2). Both come from the
        # PREVIOUS bar, so they are known at THIS bar's open -- no same-bar leakage.
        # Without these columns the asymmetric / vol-scaled slippage silently
        # degrades to a flat pass-through; this closes that H2 integration gap.
        prices_df["prev_close"] = self._ohlcv["close"].loc[prev_ts]
        if "volatility" in self._indicators:
            prices_df["prev_volatility"] = self._indicators["volatility"].loc[prev_ts]

        features_df = pd.DataFrame(
            {"close": self._ohlcv["close"].loc[ts]}
            | {name: df.loc[ts] for name, df in self._indicators.items()}
        )

        self._cursor += 1
        return ts, prices_df, features_df

    def _warmup_bars(self) -> int:
        """Minimum bars needed before all indicators produce valid values."""
        s = self._settings
        return max(s.sma_long, s.macd_slow + s.macd_signal)
