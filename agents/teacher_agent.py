# STATUS: COMPLETE (revised)
from __future__ import annotations

import json
import pickle
import random
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from agents.broker         import ExecutionAgent, FixedBpsSlippage, PercentageFeeModel
from agents.learning_agent import LearningAgent
from agents.market_data    import MarketDataAgent, _DataBackend
from agents.performance    import MetricsAgent
from agents.portfolio      import PortfolioAgent
from agents.risk           import RiskConfig, RiskManagementAgent, MarketState
from agents.signal_agent   import (SignalAgent, SMACrossoverStrategy,
                                    MeanReversionStrategy, MomentumBreakoutStrategy,
                                    TrendReversalStrategy, TimeSeriesMomentumStrategy,
                                    SupertrendStrategy, BollingerSqueezeStrategy,
                                    ElderImpulseStrategy,
                                    RSIDivergenceStrategy, VolatilityRegimeStrategy,
                                    PriceMACDDivergenceStrategy,
                                    CrossSectionalMomentumStrategy)
from config.settings       import Settings
from agents.analytics_research_agent  import AnalyticsResearchAgent
from agents.config_evolution          import ConfigEvolutionAgent
from agents.memory_analyst            import MemoryAnalystAgent
from agents.regime_detector           import RegimeDetectorAgent
from agents.ml_training_research_agent import MLTrainingResearchAgent


TRAINING_DIR  = Path(__file__).resolve().parent.parent / "data" / "training"
BUFFER_PATH   = TRAINING_DIR / "replay_buffer.pkl"
LOG_PATH      = TRAINING_DIR / "training_log.jsonl"
BENCHMARK_PATH = TRAINING_DIR / "benchmarks.jsonl"


# ── Scenario types ────────────────────────────────────────────────────────────

class ScenarioType(str, Enum):
    BULL          = "BULL"
    BEAR          = "BEAR"
    CRASH         = "CRASH"
    RECOVERY      = "RECOVERY"
    SIDEWAYS      = "SIDEWAYS"
    HIGH_VOL      = "HIGH_VOL"
    CHOPPY        = "CHOPPY"
    FLASH_CRASH   = "FLASH_CRASH"
    PUMP_DUMP     = "PUMP_DUMP"
    TREND_REVERSAL = "TREND_REVERSAL"
    ACCUMULATION  = "ACCUMULATION"
    DISTRIBUTION  = "DISTRIBUTION"
    CONSOLIDATION = "CONSOLIDATION"   # tight-range, low-vol version of SIDEWAYS
    CRISIS        = "CRISIS"          # multi-day systemic drawdown (worse than CRASH)


@dataclass
class Phase:
    mu:     float
    sigma:  float
    n_bars: int


@dataclass
class Scenario:
    type:        ScenarioType
    mu:          float
    sigma:       float
    n_bars:      int
    description: str
    phases:      list[Phase]        = field(default_factory=list)
    correlation: float              = 0.0
    crash_bar:   Optional[int]      = None
    crash_pct:   float              = 0.20


SCENARIO_CATALOGUE: list[Scenario] = [
    # ── Single-phase ──────────────────────────────────────────────────────────
    Scenario(ScenarioType.BULL,     mu= 0.25, sigma=0.18, n_bars=200, description="Steady bull run (+25%/yr)"),
    Scenario(ScenarioType.BULL,     mu= 0.55, sigma=0.24, n_bars=120, description="Strong bull run (+55%/yr)"),
    Scenario(ScenarioType.BEAR,     mu=-0.22, sigma=0.22, n_bars=200, description="Bear market (-22%/yr)"),
    Scenario(ScenarioType.BEAR,     mu=-0.45, sigma=0.32, n_bars=120, description="Severe bear (-45%/yr)"),
    Scenario(ScenarioType.CRASH,    mu=-0.65, sigma=0.55, n_bars= 60, description="Market crash"),
    Scenario(ScenarioType.SIDEWAYS, mu= 0.00, sigma=0.10, n_bars=200, description="Flat, low vol"),
    Scenario(ScenarioType.SIDEWAYS, mu= 0.01, sigma=0.07, n_bars=250, description="Ultra-flat"),
    Scenario(ScenarioType.HIGH_VOL, mu= 0.05, sigma=0.58, n_bars=120, description="High vol whipsaw"),
    Scenario(ScenarioType.HIGH_VOL, mu=-0.05, sigma=0.62, n_bars=100, description="High vol bear"),
    Scenario(ScenarioType.CHOPPY,   mu= 0.00, sigma=0.18, n_bars=180, description="Choppy mean-reverting"),
    Scenario(ScenarioType.FLASH_CRASH, mu=0.10, sigma=0.20, n_bars=150,
             description="Flash crash + recovery", crash_bar=50,  crash_pct=0.18),
    Scenario(ScenarioType.FLASH_CRASH, mu=0.05, sigma=0.25, n_bars=180,
             description="Large flash crash",      crash_bar=80,  crash_pct=0.30),
    # ── Multi-phase ───────────────────────────────────────────────────────────
    Scenario(ScenarioType.TREND_REVERSAL, mu=0.0, sigma=0.20, n_bars=240, description="Bull then sudden bear",
             phases=[Phase(mu=0.35, sigma=0.18, n_bars=120), Phase(mu=-0.40, sigma=0.28, n_bars=120)]),
    Scenario(ScenarioType.RECOVERY, mu=0.0, sigma=0.30, n_bars=240, description="Crash then V-recovery",
             phases=[Phase(mu=-0.55, sigma=0.45, n_bars=80), Phase(mu=0.60, sigma=0.30, n_bars=160)]),
    Scenario(ScenarioType.ACCUMULATION, mu=0.0, sigma=0.12, n_bars=240, description="Flat base then breakout",
             phases=[Phase(mu=0.01, sigma=0.08, n_bars=160), Phase(mu=0.80, sigma=0.25, n_bars=80)]),
    Scenario(ScenarioType.DISTRIBUTION, mu=0.0, sigma=0.18, n_bars=240, description="Peak then distribution bleed",
             phases=[Phase(mu=0.40, sigma=0.20, n_bars=80), Phase(mu=-0.25, sigma=0.22, n_bars=160)]),
    # ── Pump & dump ───────────────────────────────────────────────────────────
    Scenario(ScenarioType.PUMP_DUMP, mu=0.0, sigma=0.35, n_bars=120, description="Pump then dump",
             phases=[Phase(mu=2.0, sigma=0.40, n_bars=40), Phase(mu=-1.5, sigma=0.50, n_bars=40),
                     Phase(mu=-0.30, sigma=0.25, n_bars=40)]),
    # ── Correlated sector scenarios ───────────────────────────────────────────
    Scenario(ScenarioType.BULL,  mu=0.30, sigma=0.20, n_bars=180, description="Sector bull (correlated)",    correlation=0.70),
    Scenario(ScenarioType.CRASH, mu=-0.60, sigma=0.50, n_bars=80, description="Sector crash (correlated)",   correlation=0.80),
    Scenario(ScenarioType.BEAR,  mu=-0.25, sigma=0.25, n_bars=160, description="Sector bear (correlated)",   correlation=0.65),
    # ── Consolidation (tight range, minimal vol — good for early curriculum) ──
    Scenario(ScenarioType.CONSOLIDATION, mu=0.00, sigma=0.05, n_bars=200, description="Tight consolidation, very low vol"),
    Scenario(ScenarioType.CONSOLIDATION, mu=0.01, sigma=0.06, n_bars=160, description="Slow grind consolidation"),
    # ── Crisis (prolonged systemic drawdown, worse than CRASH) ────────────────
    Scenario(ScenarioType.CRISIS, mu=-0.50, sigma=0.40, n_bars=200, description="Systemic crisis (-50%/yr)",
             phases=[Phase(mu=-0.45, sigma=0.35, n_bars=100), Phase(mu=-0.55, sigma=0.48, n_bars=100)]),
    Scenario(ScenarioType.CRISIS, mu=-0.70, sigma=0.55, n_bars=160, description="Severe crisis (-70%/yr)", correlation=0.75),
]

# Fixed benchmark suite — one per key scenario type, fixed seeds, never changes
BENCHMARK_SUITE: list[tuple[Scenario, int]] = [
    (Scenario(ScenarioType.BULL,          mu=0.25,  sigma=0.18, n_bars=200, description="BM:BULL"),        seed)
    for seed in [1001]
] + [
    (Scenario(ScenarioType.BEAR,          mu=-0.22, sigma=0.22, n_bars=200, description="BM:BEAR"),        1002),
    (Scenario(ScenarioType.CRASH,         mu=-0.65, sigma=0.55, n_bars= 60, description="BM:CRASH"),       1003),
    (Scenario(ScenarioType.RECOVERY,      mu=0.40,  sigma=0.35, n_bars=200, description="BM:RECOVERY"),    1004),
    (Scenario(ScenarioType.SIDEWAYS,      mu=0.00,  sigma=0.10, n_bars=200, description="BM:SIDEWAYS"),    1005),
    (Scenario(ScenarioType.HIGH_VOL,      mu=0.05,  sigma=0.58, n_bars=120, description="BM:HIGH_VOL"),    1006),
    (Scenario(ScenarioType.FLASH_CRASH,   mu=0.10,  sigma=0.20, n_bars=150, description="BM:FLASH_CRASH",
              crash_bar=50, crash_pct=0.18),                                                                1007),
    (Scenario(ScenarioType.TREND_REVERSAL,mu=0.0,   sigma=0.20, n_bars=240, description="BM:TREND_REV",
              phases=[Phase(mu=0.35,sigma=0.18,n_bars=120), Phase(mu=-0.40,sigma=0.28,n_bars=120)]),        1008),
]


# ── Synthetic backend ─────────────────────────────────────────────────────────

class _ScenarioBackend(_DataBackend):

    def __init__(self, symbols: list[str], scenario: Scenario, seed: int) -> None:
        self._symbols  = symbols
        self._scenario = scenario
        self._seed     = seed
        self._ohlcv_wide: dict[str, pd.DataFrame] = {}

    def load(self) -> None:
        rng = np.random.default_rng(self._seed)
        sc  = self._scenario
        dt  = 1 / 252

        # Build price path per symbol
        sym_prices: dict[str, np.ndarray] = {}

        # Multi-phase scenarios define their bar count via sum of phases — use that
        if sc.phases:
            n_total = sum(ph.n_bars for ph in sc.phases) + 1
        else:
            n_total = sc.n_bars + 1
        common_z = rng.standard_normal(n_total) if sc.correlation > 0 else None

        dates = pd.bdate_range("2020-01-02", periods=n_total)

        for sym in self._symbols:
            sym_rng   = np.random.default_rng(rng.integers(0, 999_999))
            idio_z    = sym_rng.standard_normal(n_total)

            if sc.phases:
                # Multi-phase: chain GBM segments
                log_rets = []
                remaining_idio = idio_z
                remaining_common = common_z
                for ph in sc.phases:
                    ph_n   = ph.n_bars
                    ph_z   = remaining_idio[:ph_n]
                    if remaining_common is not None and sc.correlation > 0:
                        blended = (sc.correlation * remaining_common[:ph_n]
                                   + np.sqrt(1 - sc.correlation**2) * ph_z)
                    else:
                        blended = ph_z
                    lr = (ph.mu - 0.5 * ph.sigma**2) * dt + ph.sigma * np.sqrt(dt) * blended
                    log_rets.append(lr)
                    remaining_idio  = remaining_idio[ph_n:]
                    if remaining_common is not None:
                        remaining_common = remaining_common[ph_n:]
                log_ret = np.concatenate(log_rets)[:n_total]
            else:
                sym_mu    = sc.mu    * sym_rng.uniform(0.85, 1.15)
                sym_sigma = sc.sigma * sym_rng.uniform(0.85, 1.15)
                if common_z is not None and sc.correlation > 0:
                    blended = (sc.correlation * common_z
                               + np.sqrt(1 - sc.correlation**2) * idio_z)
                else:
                    blended = idio_z
                log_ret = (sym_mu - 0.5 * sym_sigma**2) * dt + sym_sigma * np.sqrt(dt) * blended

            prices = 100.0 * np.exp(np.cumsum(log_ret))

            # Flash crash shock + gradual V-recovery.
            #
            # H17 (audit 2026-06-15): the previous recovery loop multiplied an
            # ever-growing slice once per bar — `prices[cb+i:] *= (1+crash/rec)`
            # for i in range(rec) — so the tail bars were compounded up to `rec`
            # times by `(1+crash/rec)^rec ≈ exp(crash_pct)`. The net tail multiplier
            # was therefore (1-crash_pct)·exp(crash_pct), a distorted compounding
            # curve that, for a 30% crash, plateaued at ~94% of the pre-crash level
            # and NEVER returned to it — the V never closed. (The audit described
            # this as an overshoot ABOVE pre-crash; re-deriving the factor shows it
            # actually under-recovers, but either way the synthetic path is wrong:
            # the recovery must end AT the pre-crash level, not above or persistently
            # below it.)
            #
            # Correct model: a flash crash drops the price by `crash_pct`, then it
            # ramps back UP TOWARD (never past) the pre-crash path over `rec` bars.
            # We express this as a per-bar multiplicative factor on the underlying
            # GBM path that starts at (1-crash_pct) on the crash bar and rises
            # LINEARLY back to 1.0 (full recovery, exactly the pre-crash level) by
            # the end of the recovery window, then stays at 1.0 afterward. Because
            # the factor never exceeds 1.0, the recovered price approaches but does
            # not overshoot the pre-crash level.
            if sc.type == ScenarioType.FLASH_CRASH and sc.crash_bar is not None:
                cb  = min(sc.crash_bar, n_total - 1)
                rec = min(25, n_total - cb)
                factor = np.ones(n_total)
                if rec > 1:
                    # ramp[0] = (1-crash_pct) on the crash bar → 1.0 at bar cb+rec-1
                    ramp = (1.0 - sc.crash_pct) + sc.crash_pct * (
                        np.arange(rec) / (rec - 1)
                    )
                else:
                    ramp = np.array([1.0 - sc.crash_pct])
                factor[cb : cb + rec] = ramp
                factor[cb + rec :] = 1.0   # fully recovered, no overshoot
                prices = prices * factor

            # Choppy: replace GBM with Ornstein-Uhlenbeck (continuous mean-reversion).
            # Old snap-every-12-bars approach created discontinuous jumps that
            # destroyed any open position regardless of direction — not trainable.
            # OU gives genuine oscillation around 100 that MR can exploit.
            if sc.type == ScenarioType.CHOPPY:
                theta    = 0.10   # reversion speed (~10 bars to half-revert)
                sigma_ou = sc.sigma * 100.0 * 0.10  # ~1.8 price-units/bar; avg|ret|≈1.4%
                price_ou = 100.0
                ou_prices = np.empty(n_total)
                for j in range(n_total):
                    price_ou += theta * (100.0 - price_ou) + sigma_ou * idio_z[j]
                    price_ou  = max(price_ou, 1.0)
                    ou_prices[j] = price_ou
                prices = ou_prices

            prices = np.maximum(prices, 0.01)
            sym_prices[sym] = prices

        # Build wide OHLCV
        per_sym: dict[str, pd.DataFrame] = {}
        for sym, prices in sym_prices.items():
            sym_rng = np.random.default_rng(rng.integers(0, 999_999))
            n       = len(prices)
            per_sym[sym] = pd.DataFrame({
                "open":   prices * sym_rng.uniform(0.990, 1.010, n),
                "high":   prices * sym_rng.uniform(1.000, 1.022, n),
                "low":    prices * sym_rng.uniform(0.978, 1.000, n),
                "close":  prices,
                "volume": sym_rng.integers(100_000, 10_000_000, n).astype(float),
            }, index=dates[:n])

        cols = ["open", "high", "low", "close", "volume"]
        self._ohlcv_wide = {
            col: pd.DataFrame({sym: per_sym[sym][col] for sym in self._symbols})
            for col in cols
        }

    def get_ohlcv(self) -> dict[str, pd.DataFrame]:
        return self._ohlcv_wide

    def get_timestamps(self) -> pd.DatetimeIndex:
        return next(iter(self._ohlcv_wide.values())).index

    def get_symbols(self) -> list[str]:
        return self._symbols


# ── Chronological train/test split (C4 fix) ────────────────────────────────────
#
# Audit C4: backtest_compare evaluated PPO/GA on windows drawn from the FULL CSV
# history — the SAME history training samples from — so the reported "held-out"
# Sharpe was actually in-sample. We carve each symbol's common date range into a
# TRAIN region (earlier portion) and a TEST region (most-recent OOS_TEST_FRACTION).
# Training samples ONLY the train region; backtest_compare samples ONLY the test
# region. The cut is purely positional on the chronologically-sorted common index,
# so it is fully deterministic given the data (no RNG involved in the boundary) and
# train/test windows can never overlap in time.

# Default fraction of each symbol's history (most recent bars) reserved as the
# out-of-sample TEST region. The earlier 1 - OOS_TEST_FRACTION is the TRAIN region.
OOS_TEST_FRACTION: float = 0.30


def _chronological_split_index(
    common_idx: "pd.DatetimeIndex",
    n_bars: int,
    region: str = "all",
    test_fraction: float = OOS_TEST_FRACTION,
) -> "pd.DatetimeIndex":
    """Return the sub-index of `common_idx` a window may be sampled from.

    `common_idx` MUST be sorted ascending (callers build it via intersection of
    already-sorted per-symbol indices). The split is the single positional cut
    `boundary = floor(len * (1 - test_fraction))`:

        region="train" → common_idx[:boundary]   (oldest bars)
        region="test"  → common_idx[boundary:]   (most-recent bars, OOS)
        region="all"   → common_idx               (legacy, no split)

    Deterministic: the boundary depends only on `len(common_idx)` and
    `test_fraction`, never on any seed. TRAIN and TEST are therefore disjoint and
    chronologically ordered (every train timestamp precedes every test timestamp).

    If the chosen region is shorter than `n_bars + 1` (not enough bars to host a
    window) we fall back to the full index so a degenerate/too-short history still
    yields an episode rather than raising — callers keep their own short-history
    fallbacks downstream.
    """
    if region == "all":
        return common_idx
    n = len(common_idx)
    boundary = int(np.floor(n * (1.0 - test_fraction)))
    # Guard the boundary into [1, n-1] so neither region is empty for any non-trivial
    # history; for very short indices we just return the whole thing (handled below).
    boundary = max(1, min(boundary, n - 1))
    if region == "train":
        sub = common_idx[:boundary]
    elif region == "test":
        sub = common_idx[boundary:]
    else:
        raise ValueError(f"region must be 'train', 'test', or 'all'; got {region!r}")
    # Need room for at least one full window; otherwise fall back to full history.
    if len(sub) < n_bars + 1:
        return common_idx
    return sub


def _make_real_backend(backend_cls, symbols: list[str], n_bars: int, seed: int,
                       region: str):
    """Construct a real-data backend, opting into the chronological `region` when the
    constructor supports it (C4 train/test split).

    The teacher's training loops call this with region="train" so RL data is drawn
    only from the TRAIN region. It must, however, stay compatible with the
    `lambda requested, n_bars, seed: ...` monkeypatch in
    tests/test_teacher_buffer_lookahead.py — a 3-arg callable that CANNOT accept a
    `region` keyword. So we try the keyword form first and transparently fall back to
    the legacy 3-positional construction (which behaves as region="all") if the
    target callable rejects it. Real `_RealDataBackend`/`_HourlyRealDataBackend`
    accept the keyword; the test stub does not — both paths work unchanged.
    """
    try:
        return backend_cls(symbols, n_bars, seed, region=region)
    except TypeError:
        # Monkeypatched/legacy 3-arg constructor — no split; behaves as "all".
        return backend_cls(symbols, n_bars, seed)


# ── Real data backend ─────────────────────────────────────────────────────────

class _RealDataBackend(_DataBackend):
    """
    Load a random window of real OHLCV data from CSV files in data/yfinance/.

    - Class-level CSV cache so files are read from disk only once per process.
    - Picks a random date window of n_bars business days each time load() is called.
    - Idempotent: second load() call is a no-op (mda.load() calls backend.load() again).
    """

    YFINANCE_DIR = Path(__file__).resolve().parent.parent / "data" / "yfinance"

    # class-level cache: ticker → cleaned DataFrame (index=Date, cols=ohlcv)
    _CSV_CACHE: dict[str, pd.DataFrame] = {}
    _CACHE_LOCK = threading.Lock()

    # map synthetic names that differ from CSV filenames
    _ALIASES: dict[str, str] = {"GOOG": "GOOGL"}

    def __init__(self, requested_symbols: list[str], n_bars: int, seed: int,
                 *, region: str = "all", test_fraction: float = OOS_TEST_FRACTION) -> None:
        # NOTE: `region`/`test_fraction` are KEYWORD-ONLY with defaults so the
        # canonical 3-positional construction (used by the teacher loops AND by the
        # `lambda requested, n_bars, seed: ...` monkeypatch in
        # tests/test_teacher_buffer_lookahead.py) keeps working unchanged. Callers
        # that want OOS isolation pass region="test"/"train" by keyword.
        self._requested  = requested_symbols
        self._n_bars     = n_bars
        self._seed       = seed
        self._region     = region          # "all" | "train" | "test"
        self._test_frac  = test_fraction
        self._loaded     = False
        self._ohlcv_wide: dict[str, pd.DataFrame] = {}
        self._real_syms:  list[str] = []

    # ── class helpers ──────────────────────────────────────────────────────────

    @classmethod
    def _load_csv(cls, ticker: str) -> Optional[pd.DataFrame]:
        """Read and cache one CSV; returns None if file not found or malformed."""
        stem = cls._ALIASES.get(ticker, ticker)
        with cls._CACHE_LOCK:
            if stem in cls._CSV_CACHE:
                return cls._CSV_CACHE[stem]
            path = cls.YFINANCE_DIR / f"{stem}.csv"
            if not path.exists():
                cls._CSV_CACHE[stem] = None   # negative cache
                return None
            try:
                df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
                df.columns = [c.lower() for c in df.columns]
                df = df[["open", "high", "low", "close", "volume"]].dropna().sort_index()
                cls._CSV_CACHE[stem] = df
                return df
            except Exception:
                cls._CSV_CACHE[stem] = None
                return None

    @classmethod
    def available_tickers(cls) -> list[str]:
        return [p.stem for p in cls.YFINANCE_DIR.glob("*.csv")]

    # ── _DataBackend interface ─────────────────────────────────────────────────

    def load(self) -> None:
        if self._loaded:
            return   # idempotent — mda.load() may call this twice
        self._loaded = True

        rng = np.random.default_rng(self._seed)

        # Step 1: find CSVs for requested symbols (with alias fallback)
        sym_data: dict[str, pd.DataFrame] = {}
        for sym in self._requested:
            df = self._load_csv(sym)
            if df is not None and len(df) > self._n_bars + 20:
                sym_data[sym] = df

        # Step 2: if too few, pad with random available tickers
        if len(sym_data) < max(1, len(self._requested) // 2):
            available = self.available_tickers()
            # H18 (audit 2026-06-15): `rng.shuffle(available)` is a NO-OP here —
            # `rng` is a numpy Generator and `available` is a plain Python list, so
            # Generator.shuffle copies the list to an ndarray, shuffles the COPY,
            # and discards it; the original list stays in alphabetical (glob) order,
            # meaning the same tickers were padded in deterministically every time.
            # `rng.permutation` returns a genuinely shuffled ndarray we rebind.
            available = list(rng.permutation(np.asarray(available, dtype=object)))
            for ticker in available:
                if len(sym_data) >= len(self._requested):
                    break
                if ticker not in sym_data:
                    df = self._load_csv(ticker)
                    if df is not None and len(df) > self._n_bars + 20:
                        sym_data[ticker] = df

        if not sym_data:
            raise RuntimeError("No real data CSVs found in data/yfinance/")

        # Step 3: find common tradeable date range (intersection of sorted indices)
        common_idx: Optional[pd.DatetimeIndex] = None
        for df in sym_data.values():
            common_idx = df.index if common_idx is None else common_idx.intersection(df.index)

        # Step 3b: restrict to the requested chronological region (C4 fix). With
        # region="all" this is a no-op; region="train"/"test" carves the disjoint
        # earlier/most-recent partition so eval windows never overlap train windows.
        if common_idx is not None:
            common_idx = _chronological_split_index(
                common_idx, self._n_bars, self._region, self._test_frac
            )

        # Step 4: pick a random window of n_bars within the (region-restricted) range
        if common_idx is not None and len(common_idx) >= self._n_bars + 5:
            n_windows  = len(common_idx) - self._n_bars
            start_pos  = int(rng.integers(0, n_windows))
            window_idx = common_idx[start_pos : start_pos + self._n_bars]
        else:
            # Fallback: use anchor symbol's range (no guaranteed overlap). This path
            # only triggers when even the full common index is too short to host a
            # window, so the region split has already degraded to the full history.
            anchor_df  = next(iter(sym_data.values()))
            n_windows  = max(1, len(anchor_df) - self._n_bars)
            start_pos  = int(rng.integers(0, n_windows))
            window_idx = anchor_df.index[start_pos : start_pos + self._n_bars]

        self._real_syms = list(sym_data.keys())
        cols = ["open", "high", "low", "close", "volume"]
        self._ohlcv_wide = {
            col: pd.DataFrame({
                sym: sym_data[sym].reindex(window_idx)[col].ffill().bfill()
                for sym in self._real_syms
            })
            for col in cols
        }

    def get_ohlcv(self)      -> dict[str, pd.DataFrame]: return self._ohlcv_wide
    def get_timestamps(self) -> pd.DatetimeIndex:         return next(iter(self._ohlcv_wide.values())).index
    def get_symbols(self)    -> list[str]:                return self._real_syms


class _HourlyRealDataBackend(_DataBackend):
    """
    Load a random window of hourly OHLCV from CSV files in data/yfinance_1h/.
    Same pattern as _RealDataBackend but reads from the hourly cache.
    ~6–7 bars per trading day → n_bars=500 covers ~70 trading days.
    """

    YFINANCE_1H_DIR = Path(__file__).resolve().parent.parent / "data" / "yfinance_1h"

    # Separate class-level cache from daily _RealDataBackend
    _CSV_CACHE: dict[str, Optional[pd.DataFrame]] = {}
    _CACHE_LOCK = threading.Lock()

    def __init__(self, requested_symbols: list[str], n_bars: int, seed: int,
                 *, region: str = "all", test_fraction: float = OOS_TEST_FRACTION) -> None:
        # region/test_fraction keyword-only (see _RealDataBackend for the rationale):
        # keeps the 3-positional construction backward-compatible.
        self._requested  = requested_symbols
        self._n_bars     = n_bars
        self._seed       = seed
        self._region     = region
        self._test_frac  = test_fraction
        self._loaded     = False
        self._ohlcv_wide: dict[str, pd.DataFrame] = {}
        self._real_syms:  list[str] = []

    @classmethod
    def _load_csv(cls, ticker: str) -> Optional[pd.DataFrame]:
        """Read and cache one hourly CSV; returns None if not found or malformed."""
        with cls._CACHE_LOCK:
            if ticker in cls._CSV_CACHE:
                return cls._CSV_CACHE[ticker]
            path = cls.YFINANCE_1H_DIR / f"{ticker}.csv"
            if not path.exists():
                cls._CSV_CACHE[ticker] = None
                return None
            try:
                df = pd.read_csv(path, index_col=0, parse_dates=True)
                df.index = pd.to_datetime(df.index)
                if df.index.tz is not None:
                    df.index = df.index.tz_localize(None)
                df.columns = [c.lower() for c in df.columns]
                df = df[["open", "high", "low", "close", "volume"]].dropna().sort_index()
                cls._CSV_CACHE[ticker] = df
                return df
            except Exception:
                cls._CSV_CACHE[ticker] = None
                return None

    @classmethod
    def available_tickers(cls) -> list[str]:
        return [p.stem for p in cls.YFINANCE_1H_DIR.glob("*.csv")]

    @classmethod
    def has_data(cls) -> bool:
        """Return True if at least one hourly CSV exists in the cache directory."""
        return cls.YFINANCE_1H_DIR.exists() and any(cls.YFINANCE_1H_DIR.glob("*.csv"))

    def load(self) -> None:
        if self._loaded:
            return
        self._loaded = True

        rng = np.random.default_rng(self._seed)

        sym_data: dict[str, pd.DataFrame] = {}
        for sym in self._requested:
            df = self._load_csv(sym)
            if df is not None and len(df) > self._n_bars + 20:
                sym_data[sym] = df

        if len(sym_data) < max(1, len(self._requested) // 2):
            available = self.available_tickers()
            # H18 (audit 2026-06-15): same no-op as in _RealDataBackend — shuffling
            # a Python list with a numpy Generator does nothing. Use permutation so
            # the hourly fallback universe is genuinely randomized per seed.
            available = list(rng.permutation(np.asarray(available, dtype=object)))
            for ticker in available:
                if len(sym_data) >= len(self._requested):
                    break
                if ticker not in sym_data:
                    df = self._load_csv(ticker)
                    if df is not None and len(df) > self._n_bars + 20:
                        sym_data[ticker] = df

        if not sym_data:
            raise RuntimeError("No hourly data CSVs found in data/yfinance_1h/")

        common_idx: Optional[pd.DatetimeIndex] = None
        for df in sym_data.values():
            common_idx = df.index if common_idx is None else common_idx.intersection(df.index)

        # Restrict to the requested chronological region (C4 fix); no-op for "all".
        if common_idx is not None:
            common_idx = _chronological_split_index(
                common_idx, self._n_bars, self._region, self._test_frac
            )

        if common_idx is not None and len(common_idx) >= self._n_bars + 5:
            n_windows  = len(common_idx) - self._n_bars
            start_pos  = int(rng.integers(0, n_windows))
            window_idx = common_idx[start_pos : start_pos + self._n_bars]
        else:
            anchor_df  = next(iter(sym_data.values()))
            n_windows  = max(1, len(anchor_df) - self._n_bars)
            start_pos  = int(rng.integers(0, n_windows))
            window_idx = anchor_df.index[start_pos : start_pos + self._n_bars]

        self._real_syms = list(sym_data.keys())
        cols = ["open", "high", "low", "close", "volume"]
        self._ohlcv_wide = {
            col: pd.DataFrame({
                sym: sym_data[sym].reindex(window_idx)[col].ffill().bfill()
                for sym in self._real_syms
            })
            for col in cols
        }

    def get_ohlcv(self)      -> dict[str, pd.DataFrame]: return self._ohlcv_wide
    def get_timestamps(self) -> pd.DatetimeIndex:         return next(iter(self._ohlcv_wide.values())).index
    def get_symbols(self)    -> list[str]:                return self._real_syms


# ── Omniscient signal agent ───────────────────────────────────────────────────

class _OmniscientSignalAgent:
    """
    Oracle signal generator that looks ahead in the price data to produce
    perfect buy/sell/hold signals. Used only for teacher demonstrations —
    never in live training or benchmarks.

    For each bar t, it computes the average return over the next `lookahead`
    bars per symbol. If the future return exceeds `threshold`, signal = +1 (buy).
    If it drops below -threshold, signal = -1 (sell). Otherwise hold.
    Confidence is proportional to the magnitude of the future return.
    """

    LOOKAHEAD  = 5      # bars to look ahead
    THRESHOLD  = 0.004  # 0.4% expected move to trigger a signal

    def __init__(self, close_df: pd.DataFrame) -> None:
        """
        close_df: wide DataFrame — index=timestamp, columns=symbols.
        Precompute signals for every bar upfront.
        """
        self._precomputed = self._precompute(close_df)

    def _precompute(self, close_df: pd.DataFrame) -> pd.DataFrame:
        n    = len(close_df)
        syms = list(close_df.columns)
        sig_data  = np.zeros((n, len(syms)), dtype=float)
        conf_data = np.zeros((n, len(syms)), dtype=float)

        close_arr = close_df.values   # shape (n, n_syms)

        for i in range(n - self.LOOKAHEAD):
            current  = close_arr[i]                             # (n_syms,)
            future   = close_arr[i+1 : i+1+self.LOOKAHEAD]     # (lookahead, n_syms)
            fut_mean = future.mean(axis=0)

            # Avoid div by zero
            safe_curr = np.where(current > 0, current, 1e-8)
            ret = (fut_mean - safe_curr) / safe_curr            # fractional return

            sigs = np.where(ret >  self.THRESHOLD,  1.0,
                   np.where(ret < -self.THRESHOLD, -1.0, 0.0))
            conf = np.minimum(np.abs(ret) / (self.THRESHOLD * 2 + 1e-8), 1.0) * 0.95
            conf = np.where(sigs != 0, conf, 0.0)

            sig_data[i]  = sigs
            conf_data[i] = conf

        # Build a multi-index DataFrame: (timestamp, symbol) with signal+confidence
        # We'll return it indexed by timestamp, with multicolumn so we can slice by ts
        result = pd.DataFrame(
            {"signal": sig_data.ravel(), "confidence": conf_data.ravel()},
            index=pd.MultiIndex.from_product([close_df.index, syms], names=["ts", "symbol"]),
        )
        return result

    def generate_signals(
        self,
        t:               pd.Timestamp,
        features_df:     pd.DataFrame,
        portfolio_state  = None,
    ) -> pd.DataFrame:
        """Return precomputed oracle signals for timestamp t."""
        try:
            row = self._precomputed.loc[t]   # index = symbol, cols = signal/confidence
            return row.astype({"signal": int})
        except KeyError:
            # Timestamp not in precomputed range — return flat signals
            syms = features_df.index.tolist()
            return pd.DataFrame({"signal": 0, "confidence": 0.0}, index=syms)


# ── Teacher Agent ─────────────────────────────────────────────────────────────

class TeacherAgent:

    INITIAL_CASH    = 100_000.0
    SAVE_EVERY      = 50         # flush buffer to disk every N episodes (was 5 — 216 MB pkl every 5 eps was the lag source)
    HOURLY_N_BARS   = 500        # hourly bars per real episode (~70 trading days at ~7 bars/day)
    BENCHMARK_EVERY = 100        # silent benchmark every N episodes

    def __init__(
        self,
        symbols:      list[str],
        learner:      LearningAgent,
        analyst,
        broadcast_fn: Callable[[dict], None],
        n_bars_per_episode: int = 120,
    ) -> None:
        self._symbols   = symbols
        self._learner   = learner
        self._analyst   = analyst
        self._broadcast = broadcast_fn
        self._n_bars    = n_bars_per_episode

        self._stop_flag = threading.Event()
        self._thread:   Optional[threading.Thread] = None
        self._lock      = threading.Lock()

        self._episode        = 0
        self._best_grade     = "F"
        self._current_scene  = ""
        self._total_fills    = 0
        self._last_grade     = "F"
        self._benchmark_scores: list[float] = []
        self._streak         = 0     # consecutive episodes meeting or beating target
        self._pressure       = 1.0   # reward multiplier — increases when below target
        self._weak_scenarios: list[tuple[Scenario, int]] = []   # (scenario, seed) pairs to retry
        self._episode_scores:  deque                     = deque(maxlen=200)  # rolling scores

        self._evo             = ConfigEvolutionAgent()
        # "daily" | "hourly" | "both" — controls which real-data backend runs
        self._data_mode: str  = "daily"
        # Optional SB3 policy — when set, replaces rule-based SignalAgent
        self._sb3_policy = None   # SB3PolicyAgent | None
        self._regime_detector = RegimeDetectorAgent()
        self._memory_analyst  = MemoryAnalystAgent()
        self._research        = AnalyticsResearchAgent()   # theory-grounded demo signal augmentation
        self._ml_research     = MLTrainingResearchAgent()  # meta-agent: diagnoses training health
        self._active_config:  dict = self._evo.next_config()   # current evolved config
        self._memory_check_every = 50   # analyse memory every N episodes
        self._ml_research_every  = 500  # full ML training diagnosis every N episodes

        # Plateau watchdog — tracks rolling velocity; auto-intervenes if flat too long
        self._watchdog_scores:    deque       = deque(maxlen=500)  # last 500 scores for velocity check
        self._watchdog_flat_eps:  int         = 0    # consecutive near-zero velocity episodes
        self._watchdog_epsilon_boost: int     = 0    # remaining episodes of forced epsilon boost

        self._weights: dict[ScenarioType, float] = {t: 1.0 for t in ScenarioType}
        # Curriculum stage: unlock harder scenarios only after the agent has mastered
        # the simpler ones.  Advances automatically when recent avg score is high enough.
        self._curriculum_stage: int = 0  # 0=basic, 1=intermediate, 2=full

        # Per-scenario grade history — last 20 grades per scenario type.
        # Used to detect stagnation: if a scenario keeps getting D/F, force exploration.
        self._scenario_grades: dict[str, list[str]] = {}
        # Exploration phase counter: every EXPLORE_EVERY episodes, force high epsilon
        self._explore_phase_every = 20

        # Consecutive below-target counter per scenario — triggers demo teaching at 3
        self._scenario_consecutive_fails: dict[str, int] = {}
        self._last_demo_ep: dict[str, int] = {}   # last episode that triggered demo per scenario
        # Queue of scenario types that need a demo teaching session
        self._demo_queue: list[ScenarioType] = []
        self._in_demo_session = False   # True while running demo episodes

        TRAINING_DIR.mkdir(parents=True, exist_ok=True)
        self._restore_state()

    def _restore_state(self) -> None:
        """Restore episode counter, benchmark scores, and scenario weights from disk."""
        # Episode counter: read only the last line — avoids loading the full 70k+ line file
        if LOG_PATH.exists():
            try:
                with open(LOG_PATH, "rb") as fh:
                    # Seek backward from end to find last newline — O(1) regardless of file size
                    fh.seek(0, 2)
                    size = fh.tell()
                    if size > 0:
                        pos = max(0, size - 4096)
                        fh.seek(pos)
                        tail = fh.read().decode("utf-8", errors="ignore")
                        last_line = tail.rstrip("\n").rsplit("\n", 1)[-1].strip()
                        if last_line:
                            last = json.loads(last_line)
                            self._episode = int(last.get("episode", 0))
            except Exception:
                pass

        # Benchmark scores from benchmarks log
        if BENCHMARK_PATH.exists():
            try:
                for line in BENCHMARK_PATH.read_text(encoding="utf-8").splitlines():
                    entry = json.loads(line)
                    self._benchmark_scores.append(float(entry.get("avg_score", 0.0)))
            except Exception:
                pass

        # Scenario weights
        weights_path = TRAINING_DIR / "scenario_weights.json"
        if weights_path.exists():
            try:
                saved = json.loads(weights_path.read_text(encoding="utf-8"))
                for k, v in saved.items():
                    try:
                        self._weights[ScenarioType(k)] = float(v)
                    except ValueError:
                        pass
            except Exception:
                pass

    # ── Public interface ──────────────────────────────────────────────────────

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_flag.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_flag.set()

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def status(self) -> dict:
        with self._lock:
            return {
                "running":         self.is_running(),
                "episode":         self._episode,
                "buffer_size":     len(self._learner._buffer),
                "total_transitions": self._learner._buffer.total_count,
                "best_grade":      self._best_grade,
                "last_grade":      self._last_grade,
                "target_grade":    self._target_grade(self._episode),
                "streak":          self._streak,
                "pressure":        round(self._pressure, 2),
                "overall_score":    round(float(np.mean(self._episode_scores)) if self._episode_scores else 0.0, 1),
                "current_scene":   self._current_scene,
                "total_fills":     self._total_fills,
                "last_benchmark":  self._benchmark_scores[-1] if self._benchmark_scores else None,
                "watchdog_flat_eps": self._watchdog_flat_eps,
                "watchdog_boost":    self._watchdog_epsilon_boost,
            }

    def load_buffer(self) -> bool:
        loaded = False
        if BUFFER_PATH.exists():
            try:
                with open(BUFFER_PATH, "rb") as f:
                    self._learner._buffer = pickle.load(f)
                loaded = True
            except Exception:
                pass
        # Restore frozen scaler if it was saved alongside the buffer
        scaler_path = TRAINING_DIR / "scaler.npz"
        if scaler_path.exists():
            try:
                data = np.load(scaler_path)
                self._learner._scaler_mean    = data["mean"]
                self._learner._scaler_std     = data["std"]
                self._learner._n_sym_features = int(data["n_sym_features"][0])
            except Exception:
                pass
        return loaded

    # ── Main loop ─────────────────────────────────────────────────────────────

    def _loop(self) -> None:
        import traceback as _tb_top
        try:
            self._loop_impl()
        except BaseException:
            tb_str = _tb_top.format_exc()
            try:
                with open(LOG_PATH.parent / "train_errors.log", "a", encoding="utf-8") as _ef:
                    _ef.write("=== _loop OUTER CRASH ===\n" + tb_str + "\n---\n")
            except Exception:
                pass
            self._broadcast({"type": "train_error", "message": "_loop crashed:\n" + tb_str})

    def _loop_impl(self) -> None:
        rng = random.Random()

        def _ep_wrapper(fn, *args):
            """Run episode fn(*args) in the worker thread.
            Captures format_exc() HERE — before concurrent.futures re-raises and
            replaces the traceback, making the original file/line invisible."""
            try:
                fn(*args)
            except Exception:
                import traceback as _tb
                tb_str = _tb.format_exc()
                try:
                    with open(LOG_PATH.parent / "train_errors.log", "a", encoding="utf-8") as _ef:
                        _ef.write(tb_str + "\n---\n")
                except Exception:
                    pass
                self._broadcast({"type": "train_error", "message": tb_str})
                raise  # re-raise so fut.result() registers the failure

        with ThreadPoolExecutor(max_workers=2) as pool:
          while not self._stop_flag.is_set():
            # Every 10th pair of episodes, retry a weak scenario if we have one
            with self._lock:
                ep = self._episode
                retry = self._weak_scenarios.pop(0) if (
                    ep > 0 and ep % 10 == 0 and self._weak_scenarios
                ) else None

            if retry:
                sc1, s1 = retry
            else:
                sc1 = self._pick_scenario(rng)
                s1  = rng.randint(0, 999_999)
            sc2 = self._pick_scenario(rng)
            s2  = rng.randint(0, 999_999)

            real_seed1 = rng.randint(0, 999_999)
            real_seed2 = rng.randint(0, 999_999)
            use_real1  = (not retry) and rng.random() < 0.33
            use_real2  = rng.random() < 0.33

            # Pick real-data runner based on _data_mode
            dm = self._data_mode
            if dm == "hourly" and _HourlyRealDataBackend.has_data():
                real_runner1 = self._run_real_episode_hourly
                real_runner2 = self._run_real_episode_hourly
            elif dm == "both" and _HourlyRealDataBackend.has_data():
                real_runner1 = self._run_real_episode_hourly if rng.random() < 0.5 else self._run_real_episode
                real_runner2 = self._run_real_episode_hourly if rng.random() < 0.5 else self._run_real_episode
            else:
                real_runner1 = self._run_real_episode
                real_runner2 = self._run_real_episode

            futs = [
                pool.submit(_ep_wrapper, real_runner1, real_seed1)
                if use_real1 else pool.submit(_ep_wrapper, self._run_episode, sc1, s1),
                pool.submit(_ep_wrapper, real_runner2, real_seed2)
                if use_real2 else pool.submit(_ep_wrapper, self._run_episode, sc2, s2),
            ]
            try:
                for fut in as_completed(futs):
                    fut.result()
            except Exception:
                pass  # already logged + broadcast with full traceback by _ep_wrapper above

            # Drain demo queue — runs blocking teaching sessions before resuming
            with self._lock:
                pending_demos = list(self._demo_queue)
                self._demo_queue.clear()
            for scene_type in pending_demos:
                if not self._stop_flag.is_set():
                    with self._lock:
                        self._in_demo_session = True
                    try:
                        self._teach_scenario_blocking(scene_type, n_demos=50)
                    except Exception as exc:
                        self._broadcast({"type": "train_error", "message": f"Demo error: {exc}"})
                    finally:
                        with self._lock:
                            self._in_demo_session = False

            # Memory analyst feedback every 50 episodes
            with self._lock:
                ep = self._episode
            if ep > 0 and ep % self._memory_check_every == 0:
                try:
                    report = self._memory_analyst.analyze()
                    with self._lock:
                        for sc_name in report.worst_scenarios:
                            try:
                                st = ScenarioType(sc_name)
                                self._weights[st] = min(self._weights.get(st, 1.0) * 1.4, 10.0)
                            except ValueError:
                                pass
                        # If plateauing, inject mutation into evo population
                        if report.trend == "PLATEAU":
                            self._evo._evolve_step()
                        # Broadcast insight to UI
                    if report.insights:
                        self._broadcast({
                            "type":    "train_insight",
                            "trend":   report.trend,
                            "insight": report.insights[0],
                        })
                except Exception:
                    pass

            # Silent benchmark every BENCHMARK_EVERY episodes
            with self._lock:
                ep = self._episode
            if ep > 0 and ep % self.BENCHMARK_EVERY == 0:
                try:
                    self._run_benchmark(ep)
                except Exception:
                    pass

            # ML training research diagnostic every 500 episodes
            # Detects: no-trade epidemics, evolution convergence, score plateaus
            if ep > 0 and ep % self._ml_research_every == 0:
                try:
                    diag = self._ml_research.diagnose(n_recent=500)
                    self._broadcast({
                        "type":               "train_insight",
                        "trend":              "PLATEAU" if abs(diag.velocity) < 0.5 else ("UP" if diag.velocity > 0 else "DOWN"),
                        "insight":            diag.summary,
                        "ml_diagnosis": {
                            "no_trade_rate":      diag.no_trade_rate,
                            "velocity":           diag.velocity,
                            "evolution_collapsed": diag.evolution_collapsed,
                            "critical_issues":    diag.critical_issues[:3],
                            "recommendations":    diag.recommendations[:3],
                        },
                    })
                    # If evolution converged, force a shakeup immediately
                    if diag.evolution_collapsed:
                        self._evo._evolve_step()
                        self._watchdog_epsilon_boost = max(
                            self._watchdog_epsilon_boost, 100
                        )
                except Exception:
                    pass

    # ── Episode ───────────────────────────────────────────────────────────────

    def _run_episode(self, scenario: Scenario, seed: int) -> None:
        with self._lock:
            self._episode      += 1
            episode_num         = self._episode   # capture inside lock — avoids race
            self._current_scene = scenario.description

        with self._lock:
            cfg = dict(self._active_config)   # snapshot current evolved config

        # Cap SMA windows so indicators always have enough warmup bars.
        # When sma_long > n_bars, every SMA value is NaN → zero signals → zero trades
        # → 50.5 D score regardless of market direction. This was causing 48% of all
        # episodes to return 0.0% and be useless for learning.
        n_scenario_bars = (sum(ph.n_bars for ph in scenario.phases)
                           if scenario.phases else scenario.n_bars)
        # Length-scale: normalises idle penalty across episode lengths.
        # 60-bar CRASH → 0.30 (idle less punished per bar); 250-bar SIDEWAYS → 1.25.
        length_scale    = n_scenario_bars / 200.0
        # Use n_bars//3 instead of //4, and floor sma_long at 20 (not 15).
        # At 15, SMA is too noisy in volatile scenarios — whipsaws dominate and
        # the crossover strategy produces random signals instead of trend signals.
        max_sma_long  = max(20, n_scenario_bars // 3)
        max_sma_short = max(8,  max_sma_long    // 3)
        sma_long_eff  = min(int(cfg.get("sma_long",  50)), max_sma_long)
        sma_short_eff = min(int(cfg.get("sma_short", 20)), max_sma_short)
        # Maintain constraint: sma_short must be < sma_long
        if sma_short_eff >= sma_long_eff:
            sma_short_eff = max(5, sma_long_eff - 5)

        # Build the config dict that reflects what actually ran — SMA params may have
        # been capped above. record_score must see the capped values so the evolution
        # agent attributes fitness to the config that was truly executed, not the
        # pre-cap config (which could be sma_long=50 while the episode ran with 15).
        effective_cfg = {**cfg, "sma_short": sma_short_eff, "sma_long": sma_long_eff}

        settings = Settings(
            sma_short      = sma_short_eff,
            sma_long       = sma_long_eff,
            rsi_overbought = float(cfg.get("rsi_overbought", 70.0)),
            rsi_oversold   = float(cfg.get("rsi_oversold",   30.0)),
            max_gap_pct    = float(cfg.get("max_gap_pct",    0.02)),
        )
        backend  = _ScenarioBackend(self._symbols, scenario, seed)
        mda      = MarketDataAgent(backend, settings)
        mda.load()

        # ── Epsilon calculation ───────────────────────────────────────────────
        # Base: scales with pressure (more pressure → more exploration)
        epsilon = min(0.15, 0.05 + (self._pressure - 1.0) * 0.05)

        # Forced exploration phase every N episodes — regardless of pressure.
        # Capped at 0.20: high enough to explore, low enough to avoid guaranteed bad grades.
        if episode_num % self._explore_phase_every == 0:
            epsilon = 0.20

        # Per-scenario stagnation: if this scenario has been D/F for 15+ runs,
        # nudge epsilon up slightly — don't go full random (death spiral risk).
        sc_key = scenario.type.value
        with self._lock:
            recent_sc_grades = list(self._scenario_grades.get(sc_key, []))
        if len(recent_sc_grades) >= 15:
            low_count = sum(1 for g in recent_sc_grades[-15:] if g in ("D", "F"))
            if low_count >= 13:   # 87%+ D/F → stagnated
                epsilon = max(epsilon, 0.20)

        # Watchdog epsilon boost: forced exploration when plateau detected
        with self._lock:
            boost_remaining = self._watchdog_epsilon_boost
        if boost_remaining > 0:
            epsilon = max(epsilon, 0.30)

        # Exit + breakout params from evolved config
        trailing_stop_pct  = float(cfg.get("trailing_stop_pct", 0.06))
        max_hold_bars      = int(cfg.get("max_hold_bars", 30))
        # RECOVERY has a 160-bar recovery phase — a 5-60 bar hold limit forces
        # repeated re-entries, each costing commission and resetting the stop tracker.
        # Floor at 120 so the trailing stop (not time) is what closes the position.
        if scenario.type == ScenarioType.RECOVERY:
            max_hold_bars = max(max_hold_bars, 120)
        regime_sensitivity = float(cfg.get("regime_sensitivity", 0.5))
        breakout_pct       = float(cfg.get("breakout_pct", 0.03))
        min_conf           = float(cfg.get("min_confidence", 0.35))

        # Wire evolved min_confidence into RiskAgent (was hardcoded at 0.45)
        risk_agent = RiskManagementAgent(RiskConfig(min_confidence=min_conf), initial_equity=self.INITIAL_CASH)
        broker     = ExecutionAgent(FixedBpsSlippage(settings.slippage_bps),
                                    PercentageFeeModel(settings.commission_pct * 10_000))
        portfolio  = PortfolioAgent(self.INITIAL_CASH)

        # Fresh regime detector per episode — avoids cross-episode ATR history contamination
        episode_regime_detector = RegimeDetectorAgent()

        # Pre-instantiate strategies once — cheaper than recreating each bar
        strat_sma = SMACrossoverStrategy(
            rsi_overbought=settings.rsi_overbought,
            rsi_oversold=settings.rsi_oversold,
            max_gap_pct=settings.max_gap_pct,
        )
        strat_mr  = MeanReversionStrategy(
            # Clamp MR thresholds to absolute extremes — evolved values like rsi_oversold=45
            # make MR fire on ~50% of bars, destroying orthogonality with SMACross.
            rsi_overbought=min(settings.rsi_overbought, 70),
            rsi_oversold=max(settings.rsi_oversold, 30),
        )
        strat_mo   = MomentumBreakoutStrategy(breakout_pct=breakout_pct)
        # Clamp soft thresholds to prevent inversion when evolved RSI band is narrow.
        _ob_soft = min(settings.rsi_overbought - 10, 65.0)
        _os_soft = max(settings.rsi_oversold   + 10, 35.0)
        if _ob_soft <= _os_soft:
            _ob_soft = _os_soft + 10
        strat_tr   = TrendReversalStrategy(overbought_soft=_ob_soft, oversold_soft=_os_soft)
        strat_tsmom  = TimeSeriesMomentumStrategy()   # TSMOM: own past return predicts future
        strat_super  = SupertrendStrategy()            # ATR-band trend following (TradingView #1)
        strat_bsq    = BollingerSqueezeStrategy()      # TTM Squeeze: low-vol breakout detection
        strat_elder  = ElderImpulseStrategy()          # Elder Impulse: dual MACD+EMA confirmation
        # New orthogonal strategies (quant audit 2026-04-11) — no SMA/MACD-level overlap
        strat_rsi_div  = RSIDivergenceStrategy()          # Hidden RSI divergence vs price extremes
        strat_vol_reg  = VolatilityRegimeStrategy()       # Vol-regime-adaptive RSI mean reversion
        strat_macd_div = PriceMACDDivergenceStrategy()    # Price vs MACD trajectory divergence
        strat_csm      = CrossSectionalMomentumStrategy() # Cross-sectional ranking: buy leaders, short laggards

        # Trailing stop state: peak price per symbol since entry
        peak_prices: dict[str, float] = {}
        hold_bars:   dict[str, int]   = {}

        # Per-episode RNG seeded from scenario seed — guarantees reproducibility:
        # replaying (scenario, seed) produces identical epsilon flips for diagnosis.
        ep_rng = np.random.default_rng(seed)

        # Reset research agent history for this episode (each episode is independent)
        self._research.reset()

        # Cache for slow strategies — updated every N bars to cut per-bar overhead.
        # TSMOM uses ratio of SMAs (changes slowly) → update every 3 bars.
        # TR/SUP/BSQ/ELD use ATR bands / MACD (even slower) → update every 5 bars.
        _s_tr:    "pd.DataFrame | None" = None
        _s_sup:   "pd.DataFrame | None" = None
        _s_bsq:   "pd.DataFrame | None" = None
        _s_eld:   "pd.DataFrame | None" = None
        _s_tsmom: "pd.DataFrame | None" = None
        _s_rdi:   "pd.DataFrame | None" = None   # RSIDivergence cache
        _s_vrg:   "pd.DataFrame | None" = None   # VolatilityRegime cache
        _s_mdi:   "pd.DataFrame | None" = None   # PriceMACDDivergence cache
        _s_csm:   "pd.DataFrame | None" = None   # CrossSectionalMomentum cache

        fills_count            = 0
        bar_idx                = 0
        prev_prices:           dict[str, float] = {}   # for flash-crash / vol detection
        flash_crash_bars_left: int = 0                  # suppress shorts during fast recovery
        prev_regime:           str = "SIDEWAYS"         # regime from previous bar for flash-crash check
        _abs_vol_hist: deque = deque(maxlen=5)  # rolling 5-bar realized vol; deque auto-evicts oldest
        # C2 lookahead fix: orders sized on bar T execute at bar T+1's OPEN. We carry
        # a `pending_orders` buffer plus a `pending_txn` (the half-built replay
        # transition, including this-bar reward shaping inputs) across bars, mirroring
        # scripts/backtest_compare.py and the fixed agents/orchestrator.py. `before`
        # below now holds the post-settlement state AT the current bar (the previous
        # bar's fills already applied), so strategy signals and trailing-stop exits
        # act on the portfolio as it genuinely stands — no same-bar fill.
        pending_orders: list = []
        pending_txn: dict | None = None
        while mda.has_next() and not self._stop_flag.is_set():
            ts, prices, features = mda.next_step()

            # ── Settle PREVIOUS bar's orders at THIS bar's open (no lookahead) ──
            fills = broker.simulate_execution(pending_orders, prices) if pending_orders else []
            for fill in fills:
                portfolio.on_fill(fill)
            pending_orders = []
            portfolio.on_market(ts, prices)
            before = portfolio.get_state()   # post-fill, post-mark state at this bar
            fills_count += len(fills)

            # ── Finalise the transition queued on the PREVIOUS bar ─────────────
            # Its action has now actually executed; reward spans prev_before → this
            # bar's settled state (the realised one-bar P&L), lookahead-free. Reward
            # shaping inputs (theory_boost, entropy_bonus) were captured at signal time.
            if pending_txn is not None:
                enc_ns = self._learner.encode_state_norm(features, before, self._symbols)
                reward = (
                    LearningAgent.compute_reward(
                        pending_txn["before"], before, length_scale=length_scale
                    ) * self._pressure * pending_txn["theory_boost"]
                    + pending_txn["entropy_bonus"]
                )
                self._learner.record_step(
                    pending_txn["enc_s"], pending_txn["enc_a"], reward, enc_ns,
                    params=pending_txn["params"],
                )

            # ── Single-bar realized vol + flash-crash detection ───────────────
            rolling_abs_vol: float = 0.0
            if prev_prices:
                # Vectorized: build aligned Series, compute returns in one shot.
                # Avoids per-symbol Python dict lookups and nested list comprehensions.
                prev_s    = pd.Series(prev_prices)
                prev_s    = prev_s[prev_s > 0]
                cur_close = prices["close"].reindex(prev_s.index).fillna(prev_s)
                bar_rets_s = cur_close / prev_s - 1
                if not bar_rets_s.empty:
                    avg_abs_ret = float(bar_rets_s.abs().mean())
                    _abs_vol_hist.append(avg_abs_ret)    # deque auto-evicts oldest beyond maxlen=5
                    rolling_abs_vol = float(np.mean(_abs_vol_hist))
                    if float(bar_rets_s.mean()) < -0.12 and prev_regime not in ("BEAR", "CRISIS"):
                        # Only suppress shorts if the PRIOR bar was in a bullish/sideways regime.
                        # In a sustained BEAR/CRISIS a -12% bar is just another crash bar —
                        # more shorts are correct, not wrong. Use prev_regime because r hasn't
                        # been computed for this bar yet.
                        flash_crash_bars_left = 15   # recovery window: suppress new shorts
            flash_crash_bars_left = max(0, flash_crash_bars_left - 1)
            prev_prices = prices["close"].to_dict()   # {symbol: close_price}

            # ── Dynamic regime-based strategy weighting (per bar) ─────────────
            regime_state = episode_regime_detector.detect(features)
            r = regime_state.regime
            # ── Regime weights — 12 strategies ───────────────────────────────
            # Legend: mo=MomentumBreakout, sma=SMACross, mr=MeanRev, tr=TrendReversal,
            #         tsmom=TSMOM, sup=Supertrend, bsq=BollingerSqueeze, eld=ElderImpulse
            #         rdi=RSIDivergence, vrg=VolatilityRegime, mdi=PriceMACDDivergence
            #         csm=CrossSectionalMomentum (relative strength: buy leaders, short laggards)
            #
            # CSM rationale by regime:
            #   BULL: 0.10 — relative winners outperform most during clear uptrends
            #   BEAR: 0.06 — relative laggards keep lagging; useful for short selection
            #   CRISIS: 0.00 — panic correlates everything; cross-sectional signal breaks down
            #   HIGH_VOL: 0.05 — moderate; vol dispersion useful but correlation rises
            #   SIDEWAYS: 0.02 — minimal; no persistent relative trend to exploit
            if r == "BULL":
                w_mo, w_sma, w_mr, w_tr, w_tsmom = 0.15, 0.10, 0.05, 0.05, 0.18
                w_sup, w_bsq, w_eld             = 0.12, 0.05, 0.10
                w_rdi, w_vrg, w_mdi, w_csm      = 0.08, 0.05, 0.04, 0.10   # CSM strong in BULL
            elif r == "BEAR":
                # Trend-followers dominate; CSM good for short selection (relative laggards)
                w_mo, w_sma, w_mr, w_tr, w_tsmom = 0.03, 0.15, 0.02, 0.02, 0.38
                w_sup, w_bsq, w_eld             = 0.22, 0.08, 0.02
                w_rdi, w_vrg, w_mdi, w_csm      = 0.03, 0.03, 0.02, 0.06
            elif r == "CRISIS":
                # CRITICAL FIX: was TSMOM=0.45+Supertrend=0.30=75% on identical SMA signal.
                # CSM=0: panic correlation collapses cross-sectional dispersion.
                w_mo, w_sma, w_mr, w_tr, w_tsmom = 0.00, 0.12, 0.00, 0.00, 0.40
                w_sup, w_bsq, w_eld             = 0.28, 0.08, 0.00
                w_rdi, w_vrg, w_mdi, w_csm      = 0.04, 0.02, 0.06, 0.00
            elif r == "HIGH_VOL":
                # BollSqz 0.20→0.05 (fires 0% with absolute vol<0.025 gate, now fixed).
                # VolatilityRegime purpose-built for HIGH_VOL → 0.20 weight.
                w_mo, w_sma, w_mr, w_tr, w_tsmom = 0.05, 0.10, 0.10, 0.08, 0.16
                w_sup, w_bsq, w_eld             = 0.05, 0.08, 0.05
                w_rdi, w_vrg, w_mdi, w_csm      = 0.08, 0.18, 0.05, 0.05
            else:  # SIDEWAYS — MR + RSIDivergence dominant; Squeeze for breakouts
                w_mo, w_sma, w_mr, w_tr, w_tsmom = 0.05, 0.08, 0.20, 0.08, 0.10
                w_sup, w_bsq, w_eld             = 0.03, 0.18, 0.03
                w_rdi, w_vrg, w_mdi, w_csm      = 0.12, 0.09, 0.04, 0.02

            # regime_sensitivity: damp directional strategies and boost MR in
            # ambiguous/ranging regimes. Cap MR boost at 0.40 to prevent monopoly
            # (quant audit: at sensitivity=0.5 MR reached 0.64 weight but fires 0%).
            if r not in ("BEAR", "CRISIS"):
                damping  = 1.0 - regime_sensitivity
                w_mo    *= damping;  w_sma *= damping;  w_tr    *= damping
                w_tsmom *= damping;  w_sup *= damping;  w_eld   *= damping
                w_csm   *= damping   # CSM is directional — damp in ranging regimes
                w_bsq   *= (1.0 - regime_sensitivity * 0.5)   # half-damped
                mr_boost = regime_sensitivity * (1.0 - w_mr)
                w_mr    += min(mr_boost, 0.40 - w_mr)   # hard cap at 0.40
                w_mr     = max(w_mr, 0.0)
            total_w  = (w_mo + w_sma + w_mr + w_tr + w_tsmom + w_sup + w_bsq + w_eld
                        + w_rdi + w_vrg + w_mdi + w_csm)
            prev_regime = r  # carry forward for next bar's flash-crash check

            # Run SMA, MR, MO every bar — they react to fast price changes (~3ms each)
            s_sma   = strat_sma  .generate(ts, features, before)
            s_mr    = strat_mr   .generate(ts, features, before)
            s_mo    = strat_mo   .generate(ts, features, before)
            # TSMOM uses SMA ratios that change slowly → update every 3 bars
            if bar_idx % 3 == 0 or _s_tsmom is None:
                _s_tsmom = strat_tsmom.generate(ts, features, before)
            s_tsmom = _s_tsmom
            # TR/SUP/BSQ/ELD use ATR bands / slow MACD → update every 5 bars
            if bar_idx % 5 == 0 or _s_tr is None:
                _s_tr   = strat_tr   .generate(ts, features, before)
                _s_sup  = strat_super.generate(ts, features, before)
                _s_bsq  = strat_bsq  .generate(ts, features, before)
                _s_eld  = strat_elder.generate(ts, features, before)
            s_tr, s_sup, s_bsq, s_eld = _s_tr, _s_sup, _s_bsq, _s_eld
            # New orthogonal strategies: divergence-based, updated every 3 bars
            # (they use rolling lookbacks that change slowly)
            if bar_idx % 3 == 0 or _s_rdi is None:
                _s_rdi   = strat_rsi_div .generate(ts, features, before)
                _s_vrg   = strat_vol_reg .generate(ts, features, before)
                _s_mdi   = strat_macd_div.generate(ts, features, before)
                _s_csm   = strat_csm     .generate(ts, features, before)
            s_rdi, s_vrg, s_mdi, s_csm = _s_rdi, _s_vrg, _s_mdi, _s_csm

            idx = s_sma.index
            # All strategies are generated from the same features DF → same symbol index.
            # Avoid per-Series reindex overhead by working in numpy directly.
            def _sv(s: pd.DataFrame) -> np.ndarray:
                v = s["signal"].reindex(idx).to_numpy(dtype=float, na_value=0.0)
                return v
            _sma_v = s_sma["signal"].to_numpy(dtype=float)
            blended_arr = (
                w_mo    * _sv(s_mo)    +
                w_sma   * _sma_v       +
                w_mr    * _sv(s_mr)    +
                w_tr    * _sv(s_tr)    +
                w_tsmom * _sv(s_tsmom) +
                w_sup   * _sv(s_sup)   +
                w_bsq   * _sv(s_bsq)   +
                w_eld   * _sv(s_eld)   +
                w_rdi   * _sv(s_rdi)   +
                w_vrg   * _sv(s_vrg)   +
                w_mdi   * _sv(s_mdi)   +
                w_csm   * _sv(s_csm)
            ) / max(total_w, 1e-9)
            blended_sig = pd.Series(blended_arr, index=idx)
            # Confidence: use the MAX across strategies that agree with the final direction.
            # Weighted-average confidence is always diluted when 8 strategies are blended
            # (most return conf=0 when inactive) — averaging zero-weights kills all signals.
            # Taking the best-agreeing strategy's confidence preserves the signal strength.
            # Dynamic signal threshold — only trade on strong multi-strategy consensus
            # in ambiguous regimes. CHOPPY maps to SIDEWAYS (low trend, breadth ~0.5,
            # vol_z ≈ 0 because consistently high vol cancels the z-score).
            # Asymmetric thresholds (Rank 5 quant fix): embed regime momentum bias
            # into the signal filter — easier to trade WITH the trend, harder AGAINST.
            if r == "SIDEWAYS":
                long_thr  = 0.55   # need strong consensus in flat markets
                short_thr = 0.55
            elif r in ("BEAR", "CRISIS"):
                long_thr  = 0.30   # higher bar to go long against the trend
                short_thr = 0.10   # quick to short with the trend
            elif r == "BULL":
                long_thr  = 0.10   # quick to go long with the trend
                short_thr = 0.30   # higher bar to short against the trend
            elif regime_state.volatility_z > 1.5 or r == "HIGH_VOL":
                long_thr  = 0.30
                short_thr = 0.30
            else:
                long_thr  = 0.10
                short_thr = 0.10
            final_sig_series = pd.Series(0.0, index=blended_sig.index)
            final_sig_series[blended_sig >  long_thr]  =  1.0
            final_sig_series[blended_sig < -short_thr] = -1.0
            final_sig = final_sig_series.fillna(0.0).astype(int)

            # Vectorized confidence max — numpy stack avoids 11x pd.concat overhead per bar.
            # For each strategy: zero out confidence where signal disagrees with final_sig.
            _fs = final_sig.values  # (n_syms,) int array
            def _ac(s: pd.DataFrame) -> np.ndarray:
                c = s["confidence"].reindex(idx).fillna(0.0).values
                g = s["signal"].reindex(idx).fillna(0.0).values.astype(int)
                # np.where avoids in-place write on potentially read-only views
                return np.where(g == _fs, c, 0.0)
            # s_sma shares the same index as idx — skip reindex for speed
            _sma_c = np.where(s_sma["signal"].values.astype(int) == _fs,
                              s_sma["confidence"].values, 0.0)
            _conf_mat = np.column_stack([
                _ac(s_mo), _sma_c, _ac(s_mr), _ac(s_tr), _ac(s_tsmom),
                _ac(s_sup), _ac(s_bsq), _ac(s_eld),
                _ac(s_rdi), _ac(s_vrg), _ac(s_mdi), _ac(s_csm),
            ])
            blended_conf = pd.Series(np.clip(_conf_mat.max(axis=1), 0.0, 1.0), index=idx)

            # np.array(...) forces a fresh writeable copy — pandas 2.0 CoW marks
            # the backing arrays of Series-constructed DataFrames as read-only,
            # which causes "assignment destination is read-only" when .at[] writes
            # (because .at[] bypasses the CoW copy-on-write trigger path).
            sigs = pd.DataFrame({
                "signal":     np.array(final_sig.to_numpy(),     dtype=np.int64),
                "confidence": np.array(blended_conf.to_numpy(),  dtype=np.float64),
            }, index=idx)

            # ── High-vol SIDEWAYS (CHOPPY): suppress new entries entirely ────────
            # Realized per-bar absolute return discriminates well:
            #   CHOPPY (sigma=0.18): per-bar |ret| ~ 1.34%  → rolling avg > 1.5% at snap-backs
            #   BULL   (sigma=0.12): per-bar |ret| ~ 0.85%  → rolling avg < 1.5%
            #   BEAR   (sigma=0.15): per-bar |ret| ~ 1.0%   → rolling avg < 1.5%
            # The EWM ATR from features lags snap-backs; realized vol reacts instantly.
            # Trailing stops (below) still close existing positions.
            # CoW-safe suppression: pandas 2.0 CoW replaces backing arrays with
            # read-only ones after whole-column scalar assignments (sigs["col"] = 0).
            # The trailing-stop .at[] writes below then crash with "read-only".
            # Fix: reconstruct sigs from fresh np.zeros / modified numpy arrays so
            # the backing is always writeable before the trailing-stop loop runs.
            if r == "SIDEWAYS" and (rolling_abs_vol > 0.018 or rolling_abs_vol < 0.008):
                # All entries suppressed — trailing stops still run below.
                sigs = pd.DataFrame({
                    "signal":     np.zeros(len(sigs), dtype=np.int64),
                    "confidence": np.zeros(len(sigs), dtype=np.float64),
                }, index=sigs.index)

            # ── Flash crash recovery: suppress NEW shorts for 15 bars after crash ─
            # Prices recover quickly after a flash crash — shorting into recovery is fatal.
            # Only blocks new entries; already-short positions keep their trailing stop.
            if flash_crash_bars_left > 0:
                # Vectorized: find symbols that are short-signalled but not already short
                short_mask = sigs["signal"] == -1
                if short_mask.any():
                    positions = before.positions or {}
                    new_shorts = [
                        sym for sym in sigs.index[short_mask]
                        if not (sym in positions and positions[sym].quantity < 0)
                    ]
                    if new_shorts:
                        # Rebuild via numpy to keep backing writeable for .at[] below
                        sig_arr  = sigs["signal"].to_numpy(copy=True)
                        conf_arr = sigs["confidence"].to_numpy(copy=True)
                        for s in new_shorts:
                            i = sigs.index.get_loc(s)
                            sig_arr[i]  = 0
                            conf_arr[i] = 0.0
                        sigs = pd.DataFrame({
                            "signal":     sig_arr,
                            "confidence": conf_arr,
                        }, index=sigs.index)

            # ── Trailing stop + max-hold exit overrides ───────────────────────
            # Pandas 3.0.1 CoW bug: .at[] raises "assignment destination is read-only"
            # on DataFrames whose blocks were marked non-writeable during construction
            # (even from fresh np.zeros/np.array). .copy() forces a fresh block with
            # fully owned, writeable backing before the .at[] writes below.
            sigs = sigs.copy()
            for sym in sigs.index:
                sym_price = float(prices["close"].get(sym, 0))
                if sym_price <= 0:
                    continue
                pos = before.positions.get(sym) if before.positions else None
                has_pos = pos is not None and abs(pos.quantity) > 0
                if has_pos:
                    is_short = pos.quantity < 0
                    hold_bars[sym] = hold_bars.get(sym, 0) + 1
                    if is_short:
                        # Track trough (lowest price) for short; exit when price rises too much
                        trough = min(peak_prices.get(sym, sym_price), sym_price)
                        peak_prices[sym]  = trough
                        rise_from_trough  = (sym_price - trough) / max(trough, 1e-8)
                        if rise_from_trough >= trailing_stop_pct or hold_bars[sym] >= max_hold_bars:
                            sigs.at[sym, "signal"]     = 1   # cover the short
                            sigs.at[sym, "confidence"] = 0.9
                            # Do NOT reset trackers here — fill may not happen (risk rejection, no volume).
                            # Trackers are reset in the else-branch below when position actually goes to None.
                    else:
                        # Track peak for long; exit when price drops too much
                        peak_prices[sym] = max(peak_prices.get(sym, sym_price), sym_price)
                        drop_from_peak   = (peak_prices[sym] - sym_price) / max(peak_prices[sym], 1e-8)
                        if drop_from_peak >= trailing_stop_pct or hold_bars[sym] >= max_hold_bars:
                            sigs.at[sym, "signal"]     = -1
                            sigs.at[sym, "confidence"] =  0.9
                            # Do NOT reset trackers here — fill may not happen (risk rejection, no volume).
                            # Trackers are reset in the else-branch below when position actually goes to None.
                else:
                    peak_prices[sym] = sym_price
                    hold_bars[sym]   = 0

            # Apply epsilon exploration after exit overrides
            # Use local rng (set per-episode below) — np.random global is not thread-safe
            #
            # Fix A: remove max(1,...) floor — integer truncation already produces 0
            #   below epsilon=0.10 for 10 symbols; the old floor injected 1 free random
            #   trade/bar even at minimum epsilon, generating 200 commission-free random
            #   fills per episode with zero reward penalty.
            # Fix B: zero epsilon in SIDEWAYS unless watchdog is forcing exploration.
            #   The 0.45 signal threshold already filters noise; epsilon flips AFTER
            #   that threshold completely defeat it — they override a correct 0 signal
            #   to ±1 on every bar, causing 80-125 trades in flat markets.
            # No epsilon in SIDEWAYS/ultra-quiet regimes unless watchdog forces exploration.
            # Also suppress in ultra-quiet (rolling_abs_vol < 0.008) regardless of regime label —
            # random flips in CONSOLIDATION are pure commission-destroying noise.
            quiet = (r == "SIDEWAYS") or (rolling_abs_vol < 0.008)
            epsilon_eff = (0.0 if (quiet and self._watchdog_epsilon_boost == 0)
                           else epsilon)
            n_flip = int(len(sigs) * epsilon_eff)
            if n_flip > 0:
                # Vectorized: draw all random samples at once, then write via numpy arrays.
                # Avoids the per-iteration .iloc scalar write and repeated ep_rng.choice calls.
                flip_idx     = ep_rng.choice(len(sigs), size=n_flip, replace=False)
                rand_signals = ep_rng.choice([-1, 0, 1], size=n_flip)
                sig_arr  = sigs["signal"].to_numpy(copy=True)
                conf_arr = sigs["confidence"].to_numpy(copy=True)
                sig_arr[flip_idx]  = rand_signals
                conf_arr[flip_idx] = 0.3
                sigs["signal"]     = sig_arr
                sigs["confidence"] = conf_arr

            ms     = MarketState(timestamp=ts, prices=prices, features=features)
            # Orders sized on THIS bar execute on the NEXT bar (settled at the top of
            # the next iteration) — no same-bar lookahead.
            pending_orders = risk_agent.apply_risk(sigs, before, ms)

            # Research agent: update theory history and get priority boost.
            # generate_signals is now throttled internally to every 10 bars.
            self._research.generate_signals(features, scenario.type.value)
            theory_boost = self._research.get_priority_boost(scenario.type.value)

            # Entropy bonus: rewards mixed/uncertain signals — encourages the policy to
            # keep exploring rather than collapsing to a deterministic direction too early.
            # blended_sig ∈ [-1, 1] per symbol; low |mean| = high spread = small bonus.
            entropy_bonus = 0.002 * float(1.0 - blended_sig.abs().mean())

            # Stash the half-built transition; it is finalised at the top of the next
            # iteration once these orders have actually filled. enc_s / enc_a / the
            # reward-shaping inputs and params all belong to THIS bar's action.
            pending_txn = {
                "enc_s": self._learner.encode_state_norm(features, before, self._symbols),
                "enc_a": LearningAgent.encode_action(sigs, self._symbols),
                "before": before,
                "theory_boost": theory_boost,
                "entropy_bonus": entropy_bonus,
                "params": {
                    "source":            "teacher",
                    "scenario":          scenario.type.value,
                    "episode":           episode_num,
                    "sma_short":         settings.sma_short,
                    "sma_long":          settings.sma_long,
                    "rsi_overbought":    settings.rsi_overbought,
                    "rsi_oversold":      settings.rsi_oversold,
                    "max_gap_pct":       settings.max_gap_pct,
                    "trailing_stop_pct": trailing_stop_pct,
                    "max_hold_bars":     max_hold_bars,
                    "regime_sensitivity": regime_sensitivity,
                },
            }
            bar_idx += 1
        # Final bar's pending orders / transition intentionally dropped (no next bar
        # to execute against) — matches scripts/backtest_compare.py.

        # Auto-fit feature scaler once we have 1000+ calibration transitions.
        # Flushes unscaled transitions from buffer so old/new states don't mix.
        if not self._learner.is_scaler_fitted and len(self._learner._buffer) >= 1_000:
            self._learner.fit_scaler_on_buffer()
            self._broadcast({
                "type":    "train_insight",
                "trend":   "UP",
                "insight": "Feature scaler fitted — buffer refreshed, training continues with normalised states",
            })

        if self._stop_flag.is_set():
            return

        metrics = MetricsAgent().compute_all(portfolio)
        ar      = self._analyst.analyze(
            metrics,
            learning_agent=self._learner,
            scenario_mu=scenario.mu,
            scenario_type=scenario.type.value,
        )

        self._update_weights(scenario.type, ar.grade)

        # Persist every SAVE_EVERY episodes
        if episode_num % self.SAVE_EVERY == 0:
            self._save_buffer()

        self._append_log(episode_num, scenario, metrics, ar.grade, ar.score)

        target = self._target_grade(episode_num)
        met    = self._grade_rank(ar.grade) >= self._grade_rank(target)

        # D is "technically passing" in early episodes but is still a bad result.
        # Once past beginner phase (ep > 40), treat D the same as failure so demo
        # teaching and pressure escalation kick in faster.
        effectively_failed = not met or (episode_num > 40 and ar.grade == "D")

        with self._lock:
            self._last_grade   = ar.grade
            self._total_fills += fills_count
            if self._grade_rank(ar.grade) > self._grade_rank(self._best_grade):
                self._best_grade = ar.grade
            if not effectively_failed:
                self._streak  += 1
                self._pressure = max(1.0, self._pressure * 0.97)
            else:
                self._streak   = 0
                self._pressure = min(2.5, self._pressure * 1.08)
                # Queue this scenario+seed for retry if grade is D or F
                if self._grade_rank(ar.grade) <= 1 and len(self._weak_scenarios) < 50:
                    self._weak_scenarios.append((scenario, seed))
            # Rolling overall score (last 200 episodes — deque auto-evicts beyond maxlen)
            self._episode_scores.append(ar.score)
            # Feed score back to evolution agent using capped params
            self._evo.record_score(effective_cfg, ar.score, scenario_type=scenario.type.value)
            # Rotate to next evolved config every episode
            self._active_config = self._evo.next_config()
            # Plateau watchdog: track last 500 scores, compute velocity
            self._watchdog_scores.append(ar.score)   # deque(maxlen=500) auto-evicts
            if self._watchdog_epsilon_boost > 0:
                self._watchdog_epsilon_boost -= 1
            # Plateau watchdog intervention: if velocity near-zero for 200 episodes, force diversity
            if len(self._watchdog_scores) >= 100:
                half = len(self._watchdog_scores) // 2
                ws = list(self._watchdog_scores)   # deques don't support slice notation
                old_mean = float(np.mean(ws[:half]))
                new_mean = float(np.mean(ws[half:]))
                velocity = new_mean - old_mean   # positive = improving
                # Relative threshold: <1% of current score level = plateau
                # Raised from 0.01 → 0.03: requires 3% score improvement to reset,
                # not 1%. At score=32.2, old threshold=0.32 pts — any lucky C-grade
                # scattered among Fs kept resetting the counter (resonance trap).
                relative_threshold = max(abs(old_mean), 1.0) * 0.03
                if abs(velocity) < relative_threshold:
                    self._watchdog_flat_eps += 1
                else:
                    self._watchdog_flat_eps = 0
                if self._watchdog_flat_eps >= 200:
                    # Force diversity in the evolution population
                    self._evo._evolve_step()
                    # Boost exploration for the next 50 episodes
                    # Raised from 50 → 150 episodes: 150 eps × 200 bars × 3 flips = 90k
                    # transitions — enough to meaningfully shift the stored policy
                    # distribution (vs 50 eps × 30k transitions = ~60% of buffer).
                    self._watchdog_epsilon_boost = 150
                    self._watchdog_flat_eps = 0
            # Track per-scenario grade history (last 20) for stagnation detection
            sg = self._scenario_grades.setdefault(sc_key, [])
            sg.append(ar.grade)
            if len(sg) > 20:
                sg.pop(0)

            # Consecutive below-target counter — triggers demo teaching at 3 in a row.
            # Uses effectively_failed so D-grade episodes (post ep 40) also count.
            if effectively_failed:
                self._scenario_consecutive_fails[sc_key] = (
                    self._scenario_consecutive_fails.get(sc_key, 0) + 1
                )
                # Trigger demo at 3 consecutive failures, enforce a 25-episode
                # cooldown per scenario so demos don't cascade if the agent is still stuck.
                last_demo_ep = self._last_demo_ep.get(sc_key, -999)
                if (self._scenario_consecutive_fails[sc_key] >= 3
                        and scenario.type not in self._demo_queue
                        and (episode_num - last_demo_ep) >= 25):
                    self._demo_queue.append(scenario.type)
                    self._last_demo_ep[sc_key] = episode_num
            else:
                self._scenario_consecutive_fails[sc_key] = 0   # reset on genuine success

        self._broadcast({
            "type":             "train_episode",
            "episode":          episode_num,
            "scenario":         scenario.type.value,
            "description":      scenario.description,
            "bars":             scenario.n_bars,
            "fills":            fills_count,
            "grade":            ar.grade,
            "last_grade":       ar.grade,
            "best_grade":       self._best_grade,
            "target_grade":     target,
            "streak":           self._streak,
            "pressure":         round(self._pressure, 2),
            "overall_score":    round(float(np.mean(self._episode_scores)) if self._episode_scores else 0.0, 1),
            "met_target":       met,
            "score":            round(ar.score, 1),
            "total_return":     round(metrics.total_return, 4),
            "sharpe":           round(metrics.sharpe_ratio, 3),
            "drawdown":         round(metrics.max_drawdown, 4),
            "win_rate":         round(metrics.win_rate, 3),
            "buffer_size":      len(self._learner._buffer),
            "total_transitions": self._learner._buffer.total_count,
            "summary":          ar.summary,
            "suggestions":      [s.to_dict() for s in ar.suggestions[:3]],
            "learning_insight": ar.learning_insight,
            "config":           cfg,
        })

    # ── Real-data episode ─────────────────────────────────────────────────────

    def _run_real_episode(self, seed: int) -> None:
        """Run one episode on a real-market price window from data/yfinance/."""
        with self._lock:
            self._episode  += 1
            episode_num     = self._episode
            self._current_scene = "Real Market Data"

        with self._lock:
            cfg = dict(self._active_config)

        settings = Settings(
            sma_short      = int(cfg.get("sma_short",      20)),
            sma_long       = int(cfg.get("sma_long",       50)),
            rsi_overbought = float(cfg.get("rsi_overbought", 70.0)),
            rsi_oversold   = float(cfg.get("rsi_oversold",   30.0)),
            max_gap_pct    = float(cfg.get("max_gap_pct",    0.02)),
        )

        # C4: training data must come ONLY from the TRAIN region so the
        # backtest_compare TEST region stays genuinely out-of-sample. region="train"
        # restricts the random window to the earlier 1 - OOS_TEST_FRACTION of history.
        # _make_real_backend keeps the 3-arg monkeypatch in the lookahead test working.
        backend = _make_real_backend(_RealDataBackend, self._symbols, self._n_bars,
                                     seed, region="train")
        mda     = MarketDataAgent(backend, settings)
        mda.load()   # calls backend.load() → populates backend._real_syms

        real_symbols = backend.get_symbols()   # actual tickers that have data

        epsilon      = min(0.15, 0.05 + (self._pressure - 1.0) * 0.05)
        breakout_pct = float(cfg.get("breakout_pct", 0.03))
        # Full 11-strategy blend — must match _run_episode exactly so real-data
        # transitions come from the same policy distribution as synthetic ones.
        # Asymmetric overbought_soft/oversold_soft: clamp ensures overbought_soft > oversold_soft
        # even when evolved RSI params are narrow (rsi_overbought - rsi_oversold < 20).
        _ob_soft = min(settings.rsi_overbought - 10, 65.0)
        _os_soft = max(settings.rsi_oversold   + 10, 35.0)
        if _ob_soft <= _os_soft:
            _ob_soft = _os_soft + 10   # prevent inverted thresholds → nonsensical signals
        sig_agent = SignalAgent(  # _run_episode fallback SignalAgent (12 strategies)
            SMACrossoverStrategy(
                rsi_overbought = settings.rsi_overbought,
                rsi_oversold   = settings.rsi_oversold,
                max_gap_pct    = settings.max_gap_pct,
            ),
            MeanReversionStrategy(
                rsi_overbought = min(settings.rsi_overbought, 70),
                rsi_oversold   = max(settings.rsi_oversold,   30),
            ),
            MomentumBreakoutStrategy(breakout_pct=breakout_pct),
            TrendReversalStrategy(overbought_soft=_ob_soft, oversold_soft=_os_soft),
            TimeSeriesMomentumStrategy(),
            SupertrendStrategy(),
            BollingerSqueezeStrategy(),
            ElderImpulseStrategy(),
            RSIDivergenceStrategy(),
            VolatilityRegimeStrategy(),
            PriceMACDDivergenceStrategy(),
            CrossSectionalMomentumStrategy(),
            epsilon = epsilon,
        )
        # length_scale normalises idle penalty for real-data episode length
        real_length_scale = self._n_bars / 200.0
        risk_agent = RiskManagementAgent(RiskConfig(min_confidence=0.25), initial_equity=self.INITIAL_CASH)
        broker     = ExecutionAgent(FixedBpsSlippage(settings.slippage_bps),
                                    PercentageFeeModel(settings.commission_pct * 10_000))
        portfolio  = PortfolioAgent(self.INITIAL_CASH)

        fills_count = 0
        # C2 lookahead fix: orders sized on bar T execute on bar T+1's OPEN.
        # We carry a `pending_orders` buffer AND a `pending_txn` (the half-built
        # replay transition) across bars, mirroring scripts/backtest_compare.py and
        # the fixed agents/orchestrator.py. Each bar first SETTLES the previous
        # bar's orders against this bar's prices, marks, and only THEN finalises the
        # previous transition's reward/next_state — so no fill is ever applied to the
        # same bar that produced its signal.
        pending_orders: list = []
        pending_txn: dict | None = None   # {enc_s, enc_a, before}
        while mda.has_next() and not self._stop_flag.is_set():
            ts, prices, features = mda.next_step()

            # 1. Settle the PREVIOUS bar's orders at THIS bar's open (no lookahead).
            fills = broker.simulate_execution(pending_orders, prices) if pending_orders else []
            for fill in fills:
                portfolio.on_fill(fill)
            pending_orders = []

            # 2. Mark the portfolio to THIS bar's prices.
            portfolio.on_market(ts, prices)
            state = portfolio.get_state()   # post-fill, post-mark — the bar-T observation
            fills_count += len(fills)

            # 3. Finalise the transition queued on the PREVIOUS bar now that its
            #    action has actually executed. Reward spans before(T-1) → state(T):
            #    the realised one-bar P&L of that action, lookahead-free.
            if pending_txn is not None:
                enc_ns = self._learner.encode_state_norm(features, state, self._symbols)
                reward = LearningAgent.compute_reward(
                    pending_txn["before"], state, length_scale=real_length_scale
                ) * self._pressure
                self._learner.record_step(
                    pending_txn["enc_s"], pending_txn["enc_a"], reward, enc_ns,
                    params={
                        "source":   "real_data",
                        "tickers":  ",".join(real_symbols[:4]),   # first 4 for logging
                        "episode":  episode_num,
                    },
                )

            # 4. Generate signals from THIS bar's features → orders for NEXT bar.
            sigs   = (self._sb3_policy.generate_signals(ts, features, state)
                      if self._sb3_policy is not None
                      else sig_agent.generate_signals(ts, features, state))
            sigs   = sigs.copy()  # CoW safety
            ms     = MarketState(timestamp=ts, prices=prices, features=features)
            pending_orders = risk_agent.apply_risk(sigs, state, ms)

            # 5. Stash the half-built transition; finalised next bar after its fill.
            # Always encode with self._symbols so state vector size is consistent.
            # Symbols missing from real data are zero-padded by encode_state.
            pending_txn = {
                "enc_s": self._learner.encode_state_norm(features, state, self._symbols),
                "enc_a": LearningAgent.encode_action(sigs, self._symbols),
                "before": state,
            }
        # Final bar's pending_orders are intentionally dropped — there is no next bar
        # to execute them against (matches backtest_compare.py). The last pending_txn
        # is likewise dropped: its action never filled, so it has no realised reward.

        if self._stop_flag.is_set():
            return

        metrics = MetricsAgent().compute_all(portfolio)
        ar      = self._analyst.analyze(
            metrics,
            learning_agent=self._learner,
            scenario_mu=0.0,          # no benchmark drift for real data episodes
            scenario_type="REAL_DATA",
        )

        if episode_num % self.SAVE_EVERY == 0:
            self._save_buffer()

        # Log as REAL_DATA scenario type
        with open(LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "episode":      episode_num,
                "scenario":     "REAL_DATA",
                "description":  f"Real: {','.join(real_symbols[:4])}",
                "bars":         self._n_bars,
                "grade":        ar.grade,
                "score":        round(ar.score, 2),
                "total_return": round(metrics.total_return, 4),
                "sharpe":       round(metrics.sharpe_ratio, 3),
                "drawdown":     round(metrics.max_drawdown, 4),
                "win_rate":     round(metrics.win_rate, 3),
            }) + "\n")

        target = self._target_grade(episode_num)
        met    = self._grade_rank(ar.grade) >= self._grade_rank(target)

        with self._lock:
            self._last_grade   = ar.grade
            self._total_fills += fills_count
            if self._grade_rank(ar.grade) > self._grade_rank(self._best_grade):
                self._best_grade = ar.grade
            if met:
                self._streak  += 1
                self._pressure = max(1.0, self._pressure * 0.97)
            else:
                self._streak   = 0
                self._pressure = min(2.5, self._pressure * 1.08)
            self._episode_scores.append(ar.score)   # deque(maxlen=200) auto-evicts
            self._evo.record_score(cfg, ar.score, scenario_type="REAL")
            self._active_config = self._evo.next_config()
            # Feed real-data scores into watchdog so it sees 100% of episodes
            self._watchdog_scores.append(ar.score)   # deque(maxlen=500) auto-evicts
            if self._watchdog_epsilon_boost > 0:
                self._watchdog_epsilon_boost -= 1

        self._broadcast({
            "type":             "train_episode",
            "episode":          episode_num,
            "scenario":         "REAL_DATA",
            "description":      f"Real: {','.join(real_symbols[:4])}",
            "bars":             self._n_bars,
            "fills":            fills_count,
            "grade":            ar.grade,
            "last_grade":       ar.grade,
            "best_grade":       self._best_grade,
            "target_grade":     target,
            "streak":           self._streak,
            "pressure":         round(self._pressure, 2),
            "overall_score":    round(float(np.mean(self._episode_scores)) if self._episode_scores else 0.0, 1),
            "met_target":       met,
            "score":            round(ar.score, 1),
            "total_return":     round(metrics.total_return, 4),
            "sharpe":           round(metrics.sharpe_ratio, 3),
            "drawdown":         round(metrics.max_drawdown, 4),
            "win_rate":         round(metrics.win_rate, 3),
            "buffer_size":      len(self._learner._buffer),
            "total_transitions": self._learner._buffer.total_count,
            "summary":          ar.summary,
            "config":           cfg,
        })

    # ── Hourly real-data episode ──────────────────────────────────────────────

    def _run_real_episode_hourly(self, seed: int) -> None:
        """Run one episode on hourly real-market data from data/yfinance_1h/."""
        with self._lock:
            self._episode += 1
            episode_num = self._episode

        with self._lock:
            cfg = dict(self._active_config)

        from config.settings import HOURLY_SETTINGS
        settings = HOURLY_SETTINGS

        # C4: hourly training data also restricted to the TRAIN region (see daily path).
        backend = _make_real_backend(_HourlyRealDataBackend, self._symbols,
                                     self.HOURLY_N_BARS, seed, region="train")
        mda     = MarketDataAgent(backend, settings)
        mda.load()

        real_symbols = backend.get_symbols()

        epsilon      = min(0.15, 0.05 + (self._pressure - 1.0) * 0.05)
        breakout_pct = float(cfg.get("breakout_pct", 0.03))
        _ob_soft = min(settings.rsi_overbought - 10, 65.0)
        _os_soft = max(settings.rsi_oversold   + 10, 35.0)
        if _ob_soft <= _os_soft:
            _ob_soft = _os_soft + 10
        sig_agent = SignalAgent(
            SMACrossoverStrategy(
                rsi_overbought = settings.rsi_overbought,
                rsi_oversold   = settings.rsi_oversold,
                max_gap_pct    = settings.max_gap_pct,
            ),
            MeanReversionStrategy(
                rsi_overbought = min(settings.rsi_overbought, 70),
                rsi_oversold   = max(settings.rsi_oversold,   30),
            ),
            MomentumBreakoutStrategy(breakout_pct=breakout_pct),
            TrendReversalStrategy(overbought_soft=_ob_soft, oversold_soft=_os_soft),
            TimeSeriesMomentumStrategy(),
            SupertrendStrategy(),
            BollingerSqueezeStrategy(),
            ElderImpulseStrategy(),
            RSIDivergenceStrategy(),
            VolatilityRegimeStrategy(),
            PriceMACDDivergenceStrategy(),
            CrossSectionalMomentumStrategy(),
            epsilon = epsilon,
        )
        # Normalise idle penalty to hourly episode length
        hourly_length_scale = self.HOURLY_N_BARS / 200.0
        risk_agent = RiskManagementAgent(RiskConfig(min_confidence=0.25), initial_equity=self.INITIAL_CASH)
        broker     = ExecutionAgent(FixedBpsSlippage(settings.slippage_bps),
                                    PercentageFeeModel(settings.commission_pct * 10_000))
        portfolio  = PortfolioAgent(self.INITIAL_CASH)

        fills_count = 0
        # C2 lookahead fix (see _run_real_episode for the full rationale): settle the
        # previous bar's orders at THIS bar's open before finalising its transition.
        pending_orders: list = []
        pending_txn: dict | None = None   # {enc_s, enc_a, before}
        while mda.has_next() and not self._stop_flag.is_set():
            ts, prices, features = mda.next_step()

            # 1. Settle PREVIOUS bar's orders at THIS bar's open (no lookahead).
            fills = broker.simulate_execution(pending_orders, prices) if pending_orders else []
            for fill in fills:
                portfolio.on_fill(fill)
            pending_orders = []

            # 2. Mark to this bar.
            portfolio.on_market(ts, prices)
            state = portfolio.get_state()
            fills_count += len(fills)

            # 3. Finalise the queued transition now its action has executed.
            if pending_txn is not None:
                enc_ns = self._learner.encode_state_norm(features, state, self._symbols)
                reward = LearningAgent.compute_reward(
                    pending_txn["before"], state, length_scale=hourly_length_scale
                ) * self._pressure
                self._learner.record_step(
                    pending_txn["enc_s"], pending_txn["enc_a"], reward, enc_ns,
                    params={
                        "source":   "real_data_1h",
                        "tickers":  ",".join(real_symbols[:4]),
                        "episode":  episode_num,
                    },
                )

            # 4. New signals from this bar → orders for next bar.
            sigs   = (self._sb3_policy.generate_signals(ts, features, state)
                      if self._sb3_policy is not None
                      else sig_agent.generate_signals(ts, features, state))
            sigs   = sigs.copy()  # CoW safety
            ms     = MarketState(timestamp=ts, prices=prices, features=features)
            pending_orders = risk_agent.apply_risk(sigs, state, ms)

            # 5. Stash half-built transition for finalisation next bar.
            pending_txn = {
                "enc_s": self._learner.encode_state_norm(features, state, self._symbols),
                "enc_a": LearningAgent.encode_action(sigs, self._symbols),
                "before": state,
            }
        # Final bar's pending orders / transition intentionally dropped (no next bar).

        if self._stop_flag.is_set():
            return

        metrics = MetricsAgent().compute_all(portfolio)
        ar      = self._analyst.analyze(
            metrics,
            learning_agent=self._learner,
            scenario_mu=0.0,
            scenario_type="REAL_DATA",
        )

        if episode_num % self.SAVE_EVERY == 0:
            self._save_buffer()

        with open(LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "episode":      episode_num,
                "scenario":     "REAL_DATA_1H",
                "description":  f"Real 1h: {','.join(real_symbols[:4])}",
                "bars":         self.HOURLY_N_BARS,
                "grade":        ar.grade,
                "score":        round(ar.score, 2),
                "total_return": round(metrics.total_return, 4),
                "sharpe":       round(metrics.sharpe_ratio, 3),
                "drawdown":     round(metrics.max_drawdown, 4),
                "win_rate":     round(metrics.win_rate, 3),
            }) + "\n")

        target = self._target_grade(episode_num)
        met    = self._grade_rank(ar.grade) >= self._grade_rank(target)

        with self._lock:
            self._last_grade   = ar.grade
            self._total_fills += fills_count
            if self._grade_rank(ar.grade) > self._grade_rank(self._best_grade):
                self._best_grade = ar.grade
            if met:
                self._streak  += 1
                self._pressure = max(1.0, self._pressure * 0.97)
            else:
                self._streak   = 0
                self._pressure = min(2.5, self._pressure * 1.08)
            self._episode_scores.append(ar.score)
            self._evo.record_score(cfg, ar.score, scenario_type="REAL")
            self._active_config = self._evo.next_config()
            self._watchdog_scores.append(ar.score)
            if self._watchdog_epsilon_boost > 0:
                self._watchdog_epsilon_boost -= 1

        self._broadcast({
            "type":             "train_episode",
            "episode":          episode_num,
            "scenario":         "REAL_DATA_1H",
            "description":      f"Real 1h: {','.join(real_symbols[:4])}",
            "bars":             self.HOURLY_N_BARS,
            "fills":            fills_count,
            "grade":            ar.grade,
            "last_grade":       ar.grade,
            "best_grade":       self._best_grade,
            "target_grade":     target,
            "streak":           self._streak,
            "pressure":         round(self._pressure, 2),
            "overall_score":    round(float(np.mean(self._episode_scores)) if self._episode_scores else 0.0, 1),
            "met_target":       met,
            "score":            round(ar.score, 1),
            "total_return":     round(metrics.total_return, 4),
            "sharpe":           round(metrics.sharpe_ratio, 3),
            "drawdown":         round(metrics.max_drawdown, 4),
            "win_rate":         round(metrics.win_rate, 3),
            "buffer_size":      len(self._learner._buffer),
            "total_transitions": self._learner._buffer.total_count,
            "summary":          ar.summary,
            "config":           cfg,
        })

    # ── Demo teaching ─────────────────────────────────────────────────────────

    def _run_demo_episode(self, scenario: Scenario, seed: int) -> None:
        """
        Run one episode using an omniscient oracle signal agent that looks ahead
        in the price data to generate perfect buy/sell signals. Transitions are
        recorded into the replay buffer tagged source='demo' so the learning agent
        sees examples of optimal behaviour in this scenario type.
        """
        with self._lock:
            cfg = dict(self._active_config)

        # Apply the same SMA warmup cap as _run_episode: if sma_long > n_bars,
        # every SMA value is NaN → oracle state vectors are zero-filled → demo
        # transitions come from a state distribution that never occurs in real episodes.
        n_bars_demo        = (sum(ph.n_bars for ph in scenario.phases)
                              if scenario.phases else scenario.n_bars)
        demo_length_scale  = n_bars_demo / 200.0
        max_sma_long  = max(20, n_bars_demo // 3)
        max_sma_short = max(8,  max_sma_long // 3)
        sma_long_eff  = min(int(cfg.get("sma_long",  50)), max_sma_long)
        sma_short_eff = min(int(cfg.get("sma_short", 20)), max_sma_short)
        if sma_short_eff >= sma_long_eff:
            sma_short_eff = max(5, sma_long_eff - 5)

        settings = Settings(
            sma_short      = sma_short_eff,
            sma_long       = sma_long_eff,
            rsi_overbought = float(cfg.get("rsi_overbought", 70.0)),
            rsi_oversold   = float(cfg.get("rsi_oversold",   30.0)),
            max_gap_pct    = float(cfg.get("max_gap_pct",    0.02)),
        )
        backend = _ScenarioBackend(self._symbols, scenario, seed)
        mda     = MarketDataAgent(backend, settings)
        mda.load()

        # Build omniscient signal agent from the full close price data
        close_df  = backend.get_ohlcv()["close"]
        oracle    = _OmniscientSignalAgent(close_df)

        # Reset research agent history for this new episode
        self._research.reset()

        risk_agent = RiskManagementAgent(RiskConfig(min_confidence=0.25), initial_equity=self.INITIAL_CASH)
        broker     = ExecutionAgent(FixedBpsSlippage(settings.slippage_bps),
                                    PercentageFeeModel(settings.commission_pct * 10_000))
        portfolio  = PortfolioAgent(self.INITIAL_CASH)

        # C2 lookahead fix: even the omniscient teacher must EXECUTE with the same
        # one-bar delay as the real loops. The oracle deliberately peeks at FUTURE
        # closes to *choose* signals (that is what makes these demos), but the *fill*
        # must still land at the NEXT bar's open — otherwise demo transitions would
        # carry an unachievable same-bar execution edge on top of the (already
        # quarantined, source='demo') lookahead in the signal. Mirrors the real
        # loops / scripts/backtest_compare.py.
        pending_orders: list = []
        pending_txn: dict | None = None   # {enc_s, enc_a, before}
        while mda.has_next() and not self._stop_flag.is_set():
            ts, prices, features = mda.next_step()

            # 1. Settle PREVIOUS bar's orders at THIS bar's open (no lookahead fill).
            fills = broker.simulate_execution(pending_orders, prices) if pending_orders else []
            for fill in fills:
                portfolio.on_fill(fill)
            pending_orders = []

            # 2. Mark to this bar.
            portfolio.on_market(ts, prices)
            state = portfolio.get_state()

            # 3. Finalise the queued demo transition now its action has executed.
            if pending_txn is not None:
                enc_ns = self._learner.encode_state_norm(features, state, self._symbols)
                # Higher pressure multiplier — these are premium examples
                reward = LearningAgent.compute_reward(
                    pending_txn["before"], state, length_scale=demo_length_scale
                ) * self._pressure
                self._learner.record_step(
                    pending_txn["enc_s"], pending_txn["enc_a"], reward, enc_ns,
                    params={
                        "source":   "demo",   # oracle/omniscient — keep quarantined
                        "scenario": scenario.type.value,
                    },
                )

            # 4. Generate this bar's (omniscient) signal → orders for NEXT bar.
            # Oracle: perfect lookahead signals (60% weight)
            oracle_sigs = oracle.generate_signals(ts, features, state)

            # Research: theory-grounded signals (40% weight)
            research_sigs = self._research.generate_signals(features, scenario.type.value)

            # Blend: research augments oracle — both signal and confidence merged
            oracle_sig  = oracle_sigs["signal"].astype(float)
            oracle_conf = oracle_sigs["confidence"]
            res_sig     = research_sigs["signal"].reindex(oracle_sigs.index).fillna(0).astype(float)
            res_conf    = research_sigs["confidence"].reindex(oracle_sigs.index).fillna(0.0)

            blended_sig  = (0.6 * oracle_sig + 0.4 * res_sig)
            blended_conf = (0.6 * oracle_conf + 0.4 * res_conf).clip(0, 1)
            final_sig    = blended_sig.apply(np.sign).astype(int)
            # If both oracle and research agree, boost confidence
            agree        = (oracle_sig * res_sig) > 0
            blended_conf = blended_conf.where(~agree, (blended_conf * 1.15).clip(0, 1))

            # Same CoW fix as synthetic path — fresh writeable arrays
            sigs = pd.DataFrame({
                "signal":     np.array(final_sig.to_numpy(),    dtype=np.int64),
                "confidence": np.array(blended_conf.to_numpy(), dtype=np.float64),
            }, index=final_sig.index)

            ms     = MarketState(timestamp=ts, prices=prices, features=features)
            pending_orders = risk_agent.apply_risk(sigs, state, ms)

            # 5. Stash half-built transition for finalisation next bar.
            pending_txn = {
                "enc_s": self._learner.encode_state_norm(features, state, self._symbols),
                "enc_a": LearningAgent.encode_action(sigs, self._symbols),
                "before": state,
            }
        # Final bar's pending orders / transition intentionally dropped (no next bar).

    def _teach_scenario_blocking(self, scene_type: ScenarioType, n_demos: int = 100) -> None:
        """
        Run n_demos oracle episodes for a stuck scenario type.
        Broadcasts demo_teaching start/progress/done SSE events.
        Runs synchronously — caller should not hold the lock.
        """
        self._broadcast({
            "type":     "demo_teaching",
            "scenario": scene_type.value,
            "n":        n_demos,
            "message":  f"Now the agent studies: {scene_type.value} ({n_demos} demos)",
        })

        # Pick scenario instances of the right type from the catalogue
        matching = [s for s in SCENARIO_CATALOGUE if s.type == scene_type]
        if not matching:
            return

        rng = random.Random()
        completed = 0
        for i in range(n_demos):
            if self._stop_flag.is_set():
                break
            sc   = rng.choice(matching)
            seed = rng.randint(0, 999_999)
            try:
                self._run_demo_episode(sc, seed)
                completed += 1
            except Exception:
                pass
            # Broadcast progress every 10 demos
            if completed % 10 == 0:
                self._broadcast({
                    "type":     "demo_progress",
                    "scenario": scene_type.value,
                    "done":     completed,
                    "total":    n_demos,
                    "message":  f"Studying {scene_type.value}: {completed}/{n_demos}",
                })

        # Save buffer after the demo batch
        self._save_buffer()

        self._broadcast({
            "type":     "demo_done",
            "scenario": scene_type.value,
            "message":  f"Demo complete for {scene_type.value} — resuming training",
        })

    # ── Silent benchmark ──────────────────────────────────────────────────────

    def _run_benchmark(self, after_episode: int) -> None:
        """
        Run 8 fixed-seed benchmark scenarios. Results logged to disk only —
        never broadcast to SSE. Measures true learning progress.
        """
        scores: list[float] = []
        results: list[dict] = []

        for sc, seed in BENCHMARK_SUITE:
            try:
                best_cfg  = self._evo.best_config()
                settings  = Settings(
                    sma_short      = int(best_cfg.get("sma_short",      20)),
                    sma_long       = int(best_cfg.get("sma_long",       50)),
                    rsi_overbought = float(best_cfg.get("rsi_overbought", 70.0)),
                    rsi_oversold   = float(best_cfg.get("rsi_oversold",   30.0)),
                    max_gap_pct    = float(best_cfg.get("max_gap_pct",    0.02)),
                )
                backend   = _ScenarioBackend(self._symbols, sc, seed)
                mda       = MarketDataAgent(backend, settings)
                mda.load()
                sig_agent  = SignalAgent(
                    SMACrossoverStrategy(
                        rsi_overbought=settings.rsi_overbought,
                        rsi_oversold=settings.rsi_oversold,
                        max_gap_pct=settings.max_gap_pct,
                    ),
                    MeanReversionStrategy(
                        rsi_overbought=settings.rsi_overbought,
                        rsi_oversold=settings.rsi_oversold,
                    ),
                )
                risk_agent = RiskManagementAgent(RiskConfig(min_confidence=0.25),
                                                 initial_equity=self.INITIAL_CASH)
                broker     = ExecutionAgent(FixedBpsSlippage(settings.slippage_bps),
                                            PercentageFeeModel(settings.commission_pct * 10_000))
                portfolio  = PortfolioAgent(self.INITIAL_CASH)

                while mda.has_next():
                    ts, prices, features = mda.next_step()
                    before = portfolio.get_state()
                    sigs   = (self._sb3_policy.generate_signals(ts, features, before)
                              if self._sb3_policy is not None
                              else sig_agent.generate_signals(ts, features, before))
                    sigs   = sigs.copy()  # CoW safety
                    ms     = MarketState(timestamp=ts, prices=prices, features=features)
                    orders = risk_agent.apply_risk(sigs, before, ms)
                    fills  = broker.simulate_execution(orders, prices)
                    for fill in fills:
                        portfolio.on_fill(fill)
                    portfolio.on_market(ts, prices)

                metrics = MetricsAgent().compute_all(portfolio)
                ar      = self._analyst.analyze(
                    metrics,
                    scenario_mu=sc.mu,
                    scenario_type=sc.type.value,
                )
                scores.append(ar.score)
                results.append({
                    "scenario":     sc.description,
                    "grade":        ar.grade,
                    "score":        round(ar.score, 1),
                    "total_return": round(metrics.total_return, 4),
                    "sharpe":       round(metrics.sharpe_ratio, 3),
                    "drawdown":     round(metrics.max_drawdown, 4),
                })
            except Exception:
                import traceback as _tb
                _err_path = LOG_PATH.parent / "train_errors.log"
                with open(_err_path, "a", encoding="utf-8") as _ef:
                    _ef.write("[benchmark] " + _tb.format_exc() + "\n---\n")
                scores.append(0.0)

        avg_score = float(np.mean(scores)) if scores else 0.0
        with self._lock:
            self._benchmark_scores.append(avg_score)

        entry = {
            "after_episode": after_episode,
            "ts":            pd.Timestamp.now().isoformat(),
            "avg_score":     round(avg_score, 2),
            "results":       results,
            "total_transitions": self._learner._buffer.total_count,
        }
        try:
            with open(BENCHMARK_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception:
            pass

    # ── Helpers ───────────────────────────────────────────────────────────────

    # Curriculum: scenarios unlocked per stage (harder scenarios introduced gradually).
    # Stage gate is based on rolling avg score so the agent advances on merit, not time.
    _CURRICULUM = {
        0: {ScenarioType.BULL, ScenarioType.SIDEWAYS, ScenarioType.RECOVERY,
            ScenarioType.CONSOLIDATION, ScenarioType.ACCUMULATION},
        1: {ScenarioType.BEAR, ScenarioType.HIGH_VOL, ScenarioType.CHOPPY,
            ScenarioType.DISTRIBUTION},
        2: {ScenarioType.CRASH, ScenarioType.FLASH_CRASH, ScenarioType.TREND_REVERSAL,
            ScenarioType.PUMP_DUMP, ScenarioType.CRISIS},
    }
    _STAGE_GATE = {0: 55.0, 1: 65.0}   # avg score needed to unlock next stage

    def _pick_scenario(self, rng: random.Random) -> Scenario:
        # Advance curriculum stage if recent performance warrants it
        with self._lock:
            recent = list(self._episode_scores)[-20:] if self._episode_scores else []
        if len(recent) >= 20:
            avg = float(np.mean(recent))
            gate = self._STAGE_GATE.get(self._curriculum_stage)
            if gate is not None and avg >= gate and self._curriculum_stage < 2:
                self._curriculum_stage += 1

        # Build allowed set: all types from stage 0 up to current stage
        allowed: set = set()
        for s in range(self._curriculum_stage + 1):
            allowed |= self._CURRICULUM.get(s, set())

        pool = [sc for sc in SCENARIO_CATALOGUE if sc.type in allowed]
        if not pool:
            pool = SCENARIO_CATALOGUE   # fallback: all scenarios

        weights = [self._weights.get(s.type, 1.0) for s in pool]
        return rng.choices(pool, weights=weights, k=1)[0]

    def _update_weights(self, scene_type: ScenarioType, grade: str) -> None:
        rank = self._grade_rank(grade)
        if rank <= 2:
            self._weights[scene_type] = min(self._weights[scene_type] * 1.25, 10.0)
        elif rank >= 4:
            self._weights[scene_type] = max(self._weights[scene_type] * 0.88, 0.4)

    def _save_buffer(self) -> None:
        # Run the 216 MB pickle write in a daemon thread so the episode loop
        # is not blocked. The tmp→rename is still atomic within the thread.
        #
        # Concurrency guard: if a previous save thread is still running, skip
        # this call. Without this guard, rapid SAVE_EVERY intervals (or slow
        # disk) could stack multiple save threads that race on the same .tmp
        # file and corrupt each other mid-write.
        if getattr(self, "_save_in_flight", False):
            return
        self._save_in_flight = True

        def _log_save_err(what: str, exc: Exception) -> None:
            """Persist save failures so corrupted checkpoints aren't silent."""
            try:
                err_path = LOG_PATH.parent / "train_errors.log"
                with open(err_path, "a", encoding="utf-8") as ef:
                    ef.write(
                        f"[{pd.Timestamp.now().isoformat()}] _save_buffer {what}: "
                        f"{type(exc).__name__}: {exc}\n"
                    )
            except Exception:
                pass   # logging itself failed — nothing left to do

        def _do_save() -> None:
            # H19 (audit 2026-06-15): the whole body is wrapped in try/FINALLY so
            # the in-flight guard is ALWAYS released, regardless of how this thread
            # exits. Previously `self._save_in_flight = False` lived only at the
            # very end; any exception that escaped the per-step try/excepts — an
            # error in the property access / import / snapshot setup that sits
            # OUTSIDE them, or a BaseException such as KeyboardInterrupt/SystemExit
            # that `except Exception` does not catch — left the flag stuck True, so
            # the guard at the top of _save_buffer skipped EVERY subsequent save for
            # the rest of the process: the buffer and weights silently stopped
            # persisting until restart. The finally makes a failed save unable to
            # permanently disable saving.
            try:
                # 1. Replay buffer pickle (largest file, ~216 MB).
                # Deadlock avoidance: take a snapshot of the buffer under lock
                # (fast, just deque→list pointer copies), release the lock, then
                # pickle the snapshot outside the lock. This:
                #   (a) removes any risk of self-deadlock if pickle internals
                #       ever reach back into a locked method
                #   (b) stops blocking episode-worker push()es for the duration
                #       of the ~200MB pickle write (multiple seconds)
                try:
                    from collections import deque as _deque
                    from agents.learning_agent import ReplayBuffer as _RB
                    live = self._learner._buffer
                    with live._lock:
                        snapshot = _RB()
                        # Scalar fields
                        snapshot._disk_count = live._disk_count
                        snapshot._shard_idx  = live._shard_idx
                        snapshot._demo_count = live._demo_count
                        # Collections — iterate under lock so no concurrent mutation
                        snapshot._buf   = _deque(live._buf)
                        snapshot._elite = _deque(live._elite, maxlen=_RB.ELITE_CAP)
                    # Lock released. Now pickle the snapshot at our leisure.
                    tmp = BUFFER_PATH.with_suffix(".tmp")
                    with open(tmp, "wb") as f:
                        pickle.dump(snapshot, f)
                    tmp.replace(BUFFER_PATH)
                except Exception as exc:
                    _log_save_err("buffer pickle", exc)

                # 2. Scenario weight JSON
                try:
                    weights_path = TRAINING_DIR / "scenario_weights.json"
                    with open(weights_path, "w", encoding="utf-8") as f:
                        json.dump({k.value: v for k, v in self._weights.items()}, f)
                except Exception as exc:
                    _log_save_err("scenario_weights", exc)

                # 3. Frozen scaler — snapshot fields under lock to avoid
                #    torn reads if fit_scaler_on_buffer runs concurrently.
                if self._learner.is_scaler_fitted:
                    try:
                        # Snapshot inside the buffer lock — fit_scaler_on_buffer
                        # swaps these arrays while holding the same lock.
                        with self._learner._buffer._lock:
                            scaler_mean = self._learner._scaler_mean
                            scaler_std  = self._learner._scaler_std
                            n_sym_feat  = self._learner._n_sym_features
                            # Defensive copies so subsequent mutation can't corrupt
                            mean_copy = None if scaler_mean is None else scaler_mean.copy()
                            std_copy  = None if scaler_std  is None else scaler_std.copy()
                        if mean_copy is not None and std_copy is not None:
                            np.savez(
                                TRAINING_DIR / "scaler.npz",
                                mean           = mean_copy,
                                std            = std_copy,
                                n_sym_features = np.array([n_sym_feat]),
                            )
                    except Exception as exc:
                        _log_save_err("scaler npz", exc)
            finally:
                # Always release the in-flight flag so a failed/aborted save can
                # never permanently block future persistence.
                self._save_in_flight = False

        threading.Thread(target=_do_save, daemon=True).start()

    # Maximum lines kept in the active training log.
    # Older entries are rotated to training_log_archive.jsonl — never deleted.
    LOG_MAX_LINES = 20_000

    def _append_log(self, episode: int, scenario: Scenario, metrics, grade: str, score: float) -> None:
        entry = {
            "episode":      episode,
            "ts":           pd.Timestamp.now().isoformat(),
            "scenario":     scenario.type.value,
            "description":  scenario.description,
            "grade":        grade,
            "score":        round(score, 1),
            "total_return": round(metrics.total_return, 4),
            "sharpe":       round(metrics.sharpe_ratio, 3),
            "drawdown":     round(metrics.max_drawdown, 4),
            "win_rate":     round(metrics.win_rate, 3),
            "num_trades":   metrics.num_trades,
            "buffer_size":  len(self._learner._buffer),
            "total_transitions": self._learner._buffer.total_count,
        }
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        # Rotate log every 500 episodes to keep file size bounded.
        if episode % 500 == 0:
            self._rotate_log_if_needed()

    def _rotate_log_if_needed(self) -> None:
        """If training_log.jsonl exceeds LOG_MAX_LINES, move oldest half to archive."""
        try:
            if not LOG_PATH.exists():
                return
            lines = LOG_PATH.read_bytes().split(b"\n")
            lines = [l for l in lines if l.strip()]
            if len(lines) <= self.LOG_MAX_LINES:
                return
            # Move oldest half to archive (append — archive is unbounded)
            archive = LOG_PATH.with_name("training_log_archive.jsonl")
            keep_from = len(lines) // 2
            with open(archive, "ab") as af:
                af.write(b"\n".join(lines[:keep_from]) + b"\n")
            # Rewrite active log with only the recent half
            with open(LOG_PATH, "wb") as lf:
                lf.write(b"\n".join(lines[keep_from:]) + b"\n")
        except Exception:
            pass

    @staticmethod
    def _grade_rank(grade: str) -> int:
        return {"F": 0, "D": 1, "C": 2, "B": 3, "A": 4, "A+": 5}.get(grade, 0)

    @staticmethod
    def _target_grade(episode: int) -> str:
        """Escalating grade expectation based on cumulative episodes seen."""
        if episode <=  15: return "D"
        if episode <=  40: return "C"
        if episode <= 100: return "B"
        return "B"   # B is the permanent ceiling — A/A+ is bonus, not required for streak
