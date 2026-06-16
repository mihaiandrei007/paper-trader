"""
Walk-forward kill-criterion gate: certify the EVOLVED config on OOS windows.

Per the architect's plan (the documented kill-criterion):

    The GA product must reach OOS Sharpe > 0 on >= 2/3 of the walk-forward
    windows. Otherwise no ML on top can save us — pivot to B&H + risk overlay.

This script:
- Loads the EVOLVED/selected config (ConfigEvolutionAgent.best_config(), i.e.
  the actual GA output) and certifies THAT, not hardcoded default Settings.
- Loads real CSVs directly with explicit date windows (no random pick)
- Runs 6 non-overlapping ~1-year windows covering 2020-2026
- Reports per-window: GA Sharpe / return / DD vs B&H
- Aggregates against the kill-criterion: how many windows have OOS Sharpe > 0?

The PASS/FAIL verdict is governed by the documented positive-Sharpe fraction
(see GATE_MIN_POSITIVE_SHARPE_FRACTION / evaluate_gate). The B&H comparison and
the cross-sectional Sharpe lift are kept only as SECONDARY diagnostics — they no
longer override the kill-criterion.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.broker import make_realistic_retail_exec
from agents.market_data import MarketDataAgent
from agents.portfolio import PortfolioAgent
from agents.risk import MarketState, RiskConfig, RiskManagementAgent
from config.settings import Settings
from agents.performance import MetricsAgent
from scripts.backtest_compare import (
    UNIVERSE, INITIAL_CASH, build_ga_signal_agent, BuyAndHoldPolicy,
)
from agents.signal_agent import (
    SignalAgent, CrossSectionalMomentumStrategy, SMACrossoverStrategy,
)
from agents.cross_sectional_strategies import (
    CrossSectionalRSIReversion,
    CrossSectionalLowVol,
    CrossSectionalMACDDivergence,
    BreadthRegimeFilter,
)


# ── Documented kill-criterion (named constants) ───────────────────────────────
#
# "GA must reach OOS Sharpe > 0 on >= 2/3 of the walk-forward windows, else
#  pivot to B&H + risk overlay."
#
# Encoded as an exact fraction (2/3) rather than integer `2//3` (== 0) or the
# silently-wrong `len*2//3` (== 4/6) the original used.
GATE_MIN_POSITIVE_SHARPE_FRACTION: float = 2.0 / 3.0   # >= 2 of every 3 windows
GATE_OOS_SHARPE_THRESHOLD:         float = 0.0         # "Sharpe > 0" per window


@dataclass(frozen=True)
class GateResult:
    """Outcome of the documented kill-criterion gate."""
    passed:            bool
    n_positive:        int
    n_windows:         int
    positive_fraction: float
    required_fraction: float
    required_windows:  int      # minimum #windows that must clear the threshold


def evaluate_gate(
    oos_sharpes:       Sequence[float],
    min_fraction:      float = GATE_MIN_POSITIVE_SHARPE_FRACTION,
    sharpe_threshold:  float = GATE_OOS_SHARPE_THRESHOLD,
) -> GateResult:
    """Apply the documented kill-criterion to per-window OOS Sharpes.

    PASS iff the number of windows with Sharpe > ``sharpe_threshold`` is at
    least ``ceil(min_fraction * n_windows)`` — i.e. ">= 2/3 of windows have OOS
    Sharpe > 0". This is the ONLY rule that decides PASS/FAIL; B&H beats and
    cross-sectional lift are secondary diagnostics, not gate conditions.

    NaN window Sharpes are treated as NOT positive (a window we could not score
    cannot count toward the kill-criterion).
    """
    sharpes = list(oos_sharpes)
    n = len(sharpes)
    if n == 0:
        return GateResult(False, 0, 0, 0.0, min_fraction, 0)
    n_positive = sum(
        1 for s in sharpes
        if s is not None and not (isinstance(s, float) and np.isnan(s))
        and s > sharpe_threshold
    )
    # ceil(min_fraction * n) so "2/3 of 3" -> 2 and "2/3 of 6" -> 4, never 0.
    required = int(np.ceil(min_fraction * n - 1e-9))
    return GateResult(
        passed            = n_positive >= required,
        n_positive        = n_positive,
        n_windows         = n,
        positive_fraction = n_positive / n,
        required_fraction = min_fraction,
        required_windows  = required,
    )


# ── Evolved-config plumbing ───────────────────────────────────────────────────

def load_evolved_config() -> Optional[dict]:
    """Return the EVOLVED/selected config (the actual GA output), or None.

    Reads ConfigEvolutionAgent.best_config() so the gate certifies the product
    the GA actually selected, not hardcoded defaults. Returns None (and the
    caller falls back to defaults with a warning) if no population exists yet.
    """
    try:
        from agents.config_evolution import ConfigEvolutionAgent, EVO_PATH
        if not EVO_PATH.exists():
            return None
        return ConfigEvolutionAgent().best_config()
    except Exception as e:    # pragma: no cover - defensive
        print(f"[walk-fwd] WARN: could not load evolved config: {e}")
        return None


def settings_from_evolved(evolved: Optional[dict]) -> "Settings":
    """Build a Settings instance overriding the Settings-owned evolved fields.

    Only the fields the GA actually evolves AND that Settings owns are applied;
    risk-only fields (e.g. min_confidence) are routed via risk_config_from_evolved.
    """
    if not evolved:
        return Settings()
    overrides = {
        k: evolved[k]
        for k in ("sma_short", "sma_long", "rsi_overbought",
                  "rsi_oversold", "max_gap_pct")
        if k in evolved
    }
    try:
        return Settings(**overrides)
    except TypeError:
        # A Settings without one of these fields — apply what sticks.
        s = Settings()
        for k, v in overrides.items():
            if hasattr(s, k):
                setattr(s, k, v)
        return s


def risk_config_from_evolved(evolved: Optional[dict]) -> RiskConfig:
    """RiskConfig carrying the evolved min_confidence (falls back to default)."""
    min_conf = 0.20
    if evolved and "min_confidence" in evolved:
        try:
            min_conf = float(evolved["min_confidence"])
        except (TypeError, ValueError):
            pass
    return RiskConfig(min_confidence=min_conf)


def build_evolved_ga_agent(evolved: Optional[dict]) -> SignalAgent:
    """The 12-strategy GA built from the EVOLVED config (not hardcoded defaults).

    The SMA-crossover head reads the evolved rsi_overbought / rsi_oversold /
    max_gap_pct; the remaining 11 strategies are reused verbatim from the
    canonical builder so this stays in lock-step with backtest_compare.
    """
    s = settings_from_evolved(evolved)
    rest = build_ga_signal_agent()._strategies[1:]   # drop the default SMA head
    return SignalAgent(
        SMACrossoverStrategy(rsi_overbought=s.rsi_overbought,
                             rsi_oversold=s.rsi_oversold,
                             max_gap_pct=s.max_gap_pct),
        *rest,
        epsilon=0.0,
    )


def build_lean_xs_agent(evolved: Optional[dict] = None) -> SignalAgent:
    """Lean GA with only cross-sectional rank-based strategies.

    ``evolved`` is accepted so callers can certify the selected product; the
    cross-sectional strategies are rank-based and currently parameter-free w.r.t.
    the evolved Settings fields, but the signature keeps the gate honest about
    which config it is validating.
    """
    return SignalAgent(
        CrossSectionalMomentumStrategy(long_pct=0.20, short_pct=0.20),
        CrossSectionalRSIReversion    (long_pct=0.20, short_pct=0.20),
        CrossSectionalLowVol          (long_pct=0.20, short_pct=0.20),
        CrossSectionalMACDDivergence  (long_pct=0.20, short_pct=0.20),
        BreadthRegimeFilter           (threshold=0.55, long_pct=0.25),
        epsilon=0.0,
    )


# ── Explicit date-window backend (no randomness) ──────────────────────────────

class _FixedWindowBackend:
    """
    Minimal _DataBackend implementation. Loads ALL universe symbols whose
    CSVs cover the requested [start, end] date window — no fallback padding,
    no random window selection. Drops symbols with insufficient data.
    """
    YFINANCE_DIR = Path(__file__).resolve().parent.parent / "data" / "yfinance"

    def __init__(self, symbols: list[str], start: str, end: str) -> None:
        self._symbols = symbols
        self._start   = pd.Timestamp(start)
        self._end     = pd.Timestamp(end)
        self._loaded  = False
        self._ohlcv_wide: dict[str, pd.DataFrame] = {}
        self._real_syms: list[str] = []

    def load(self) -> None:
        if self._loaded:
            return
        self._loaded = True

        sym_data: dict[str, pd.DataFrame] = {}
        for sym in self._symbols:
            path = self.YFINANCE_DIR / f"{sym}.csv"
            if not path.exists():
                continue
            try:
                df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
            except Exception:
                continue
            df.columns = [c.lower() for c in df.columns]
            df = df[["open", "high", "low", "close", "volume"]].dropna().sort_index()
            df = df.loc[(df.index >= self._start) & (df.index <= self._end)]
            if len(df) >= 50:    # need enough bars for indicators warmup
                sym_data[sym] = df

        if not sym_data:
            raise RuntimeError(
                f"No symbol CSVs cover window {self._start.date()} to {self._end.date()}")

        # Common date index across all loaded symbols
        common_idx = None
        for df in sym_data.values():
            common_idx = df.index if common_idx is None else common_idx.intersection(df.index)
        if common_idx is None or len(common_idx) < 50:
            raise RuntimeError("Insufficient overlap of symbol date ranges")

        self._real_syms = list(sym_data.keys())
        cols = ["open", "high", "low", "close", "volume"]
        self._ohlcv_wide = {
            col: pd.DataFrame({
                sym: sym_data[sym].reindex(common_idx)[col].ffill().bfill()
                for sym in self._real_syms
            })
            for col in cols
        }

    def get_ohlcv(self)      -> dict[str, pd.DataFrame]: return self._ohlcv_wide
    def get_timestamps(self) -> pd.DatetimeIndex:        return next(iter(self._ohlcv_wide.values())).index
    def get_symbols(self)    -> list[str]:               return self._real_syms


# ── Single-window backtest (mirrors backtest_compare) ─────────────────────────

def run_window(
    policy_factory,
    start:        str,
    end:          str,
    label:        str = "",
    settings:     Optional["Settings"] = None,
    risk_config:  Optional[RiskConfig] = None,
) -> dict:
    """Run one policy across a fixed [start, end] window. Returns metrics.

    ``settings`` and ``risk_config`` carry the EVOLVED config so the gate
    certifies the selected product rather than hardcoded defaults.
    """
    backend = _FixedWindowBackend(UNIVERSE, start, end)
    backend.load()

    settings = settings if settings is not None else Settings()
    mda = MarketDataAgent(backend, settings)
    mda.load()

    risk_agent = RiskManagementAgent(
        risk_config if risk_config is not None else RiskConfig(min_confidence=0.20),
        initial_equity=INITIAL_CASH)
    broker = make_realistic_retail_exec(
        max_volume_participation=0.05, eta=0.15, asymmetry_ratio=1.25,
        per_share_fee=0.002, flat_min_fee=0.50,
    )
    portfolio = PortfolioAgent(INITIAL_CASH)
    policy    = policy_factory()

    pending: list = []
    n_fills = 0
    bar = 0

    while mda.has_next():
        ts, prices, features = mda.next_step()

        if pending:
            fills = broker.simulate_execution(pending, prices)
            for f in fills:
                portfolio.on_fill(f)
            n_fills += len(fills)
            pending = []

        portfolio.on_market(ts, prices)
        state = portfolio.get_state()

        try:
            sigs = policy.generate_signals(ts, features, state)
        except Exception:
            sigs = pd.DataFrame({"signal": pd.Series(dtype=int),
                                 "confidence": pd.Series(dtype=float)})
        if sigs is not None and not sigs.empty:
            ms = MarketState(timestamp=ts, prices=prices, features=features)
            try:
                pending = risk_agent.apply_risk(sigs, state, ms)
            except Exception:
                pending = []
        bar += 1

    eq = portfolio.equity_curve
    if eq.empty or len(eq) < 2:
        return _empty(bar, n_fills, start, end, label)

    eq_arr = eq.values.astype(float)
    initial, final = eq_arr[0], eq_arr[-1]
    total_return = (final - initial) / initial
    # H5 consistency: the gate's per-window Sharpe uses the ONE canonical convention
    # (MetricsAgent._sharpe: excess-return vs rf, sample std ddof=1, annualized) so the
    # kill-criterion verdict agrees with every other Sharpe in the engine -- NOT the old
    # ad-hoc rf=0 / hardcoded-252 formula. rf=0.03 = engine default (config.risk_free_rate).
    sharpe = MetricsAgent(0.03)._sharpe(eq_arr)
    running_max = np.maximum.accumulate(eq_arr)
    max_dd = float(((running_max - eq_arr) / running_max).max()) if len(eq_arr) else 0.0
    closed = portfolio.closed_trades
    n_trades = len(closed)
    if n_trades > 0:
        pnls = np.array([t["realized_pnl"] for t in closed])
        win_rate = float((pnls > 0).mean())
    else:
        win_rate = 0.0

    return {
        "label":         label,
        "start":         start, "end": end,
        "bars":          bar,
        "n_symbols":     len(backend.get_symbols()),
        "total_return":  total_return,
        "sharpe":        sharpe,
        "max_drawdown":  max_dd,
        "n_fills":       n_fills,
        "n_trades":      n_trades,
        "win_rate":      win_rate,
        "final_equity":  final,
    }


def _empty(bar, n_fills, start, end, label) -> dict:
    return {
        "label": label, "start": start, "end": end,
        "bars": bar, "n_symbols": 0,
        "total_return": 0.0, "sharpe": 0.0, "max_drawdown": 0.0,
        "n_fills": n_fills, "n_trades": 0, "win_rate": 0.0,
        "final_equity": INITIAL_CASH,
    }


# ── Walk-forward windows (6 non-overlapping ~1yr periods, 2020-2026) ──────────

WINDOWS = [
    ("W1_covid_crash_recovery", "2020-02-01", "2021-01-31"),  # COVID crash + V-recovery
    ("W2_2021_bull",            "2021-02-01", "2022-01-31"),  # 2021 bull run
    ("W3_2022_bear",            "2022-02-01", "2023-01-31"),  # 2022 Fed-rate bear
    ("W4_2023_recovery",        "2023-02-01", "2024-01-31"),  # 2023 AI rally start
    ("W5_2024_bull",            "2024-02-01", "2025-01-31"),  # 2024 AI bull
    ("W6_2025_recent",          "2025-02-01", "2026-01-31"),  # Most recent
]


def main() -> None:
    # Certify the EVOLVED/selected config (the actual GA output), not defaults.
    evolved = load_evolved_config()
    settings    = settings_from_evolved(evolved)
    risk_config = risk_config_from_evolved(evolved)
    if evolved is None:
        print("[walk-fwd] WARN: no evolved population found — falling back to "
              "DEFAULT Settings. The gate cannot certify an evolved product yet.")
    else:
        print(f"[walk-fwd] Certifying EVOLVED config (best_config): "
              f"min_confidence={risk_config.min_confidence:.3f}, "
              f"sma_short={settings.sma_short}, sma_long={settings.sma_long}")

    # The GA / XS policies are built FROM the evolved config so we certify the
    # selected product. BH stays a fixed baseline (a diagnostic, not the gate).
    policies = [
        ("BH",  BuyAndHoldPolicy),                              # baseline diagnostic
        ("GA",  lambda: build_evolved_ga_agent(evolved)),      # evolved 12-strategy GA
        ("XS",  lambda: build_lean_xs_agent(evolved)),         # evolved lean cross-sectional
    ]
    # Which policy IS the certified product? The GA output is the GA agent.
    GATE_POLICY_TAG = "GA"

    print(f"\n[walk-fwd] === Walk-Forward Kill-Criterion Gate ===")
    print(f"[walk-fwd] {len(WINDOWS)} non-overlapping windows. Certifying tag={GATE_POLICY_TAG}.")
    print(f"[walk-fwd] PASS rule (documented kill-criterion): OOS Sharpe > "
          f"{GATE_OOS_SHARPE_THRESHOLD:g} on >= {GATE_MIN_POSITIVE_SHARPE_FRACTION:.3f} "
          f"of windows.\n")

    rows: list[dict] = []
    for label, start, end in WINDOWS:
        print(f"=== {label}  ({start} -> {end}) ===")
        per_window: dict = {"label": label, "start": start, "end": end}
        for tag, factory in policies:
            try:
                m = run_window(factory, start, end, label=f"{label}_{tag}",
                               settings=settings, risk_config=risk_config)
                per_window[tag] = m
                print(f"  {tag:3s}  return={m['total_return']*100:+7.2f}%  "
                      f"sharpe={m['sharpe']:+5.2f}  dd={m['max_drawdown']*100:5.2f}%  "
                      f"trades={m['n_trades']:4d}  syms={m['n_symbols']:2d}  bars={m['bars']:3d}")
            except Exception as e:
                print(f"  {tag:3s}  FAILED: {e}")
                per_window[tag] = _empty(0, 0, start, end, f"{label}_{tag}")
        rows.append(per_window)

    # ── Aggregate report ─────────────────────────────────────────────────────
    print("\n" + "=" * 100)
    print(f"{'Window':<28s}  {'BH_shp':>7s}  {'GA_shp':>7s}  {'XS_shp':>7s}  "
          f"{'XS-GA':>7s}  {'XS-BH':>7s}  {'XS_DD':>7s}")
    print("=" * 100)

    bh_sh, ga_sh, xs_sh = [], [], []
    xs_beats_ga, xs_beats_bh = 0, 0
    for r in rows:
        bh, ga, xs = r["BH"]["sharpe"], r["GA"]["sharpe"], r["XS"]["sharpe"]
        bh_sh.append(bh); ga_sh.append(ga); xs_sh.append(xs)
        if xs > ga:   xs_beats_ga += 1
        if xs > bh:   xs_beats_bh += 1
        print(f"{r['label']:<28s}  {bh:+6.2f}   {ga:+6.2f}   {xs:+6.2f}   "
              f"{xs-ga:+6.2f}   {xs-bh:+6.2f}   {r['XS']['max_drawdown']*100:5.2f}%")
    print("=" * 100)
    bh_avg, ga_avg, xs_avg = np.mean(bh_sh), np.mean(ga_sh), np.mean(xs_sh)
    print(f"{'AVG Sharpe':<28s}  {bh_avg:+6.2f}   {ga_avg:+6.2f}   {xs_avg:+6.2f}   "
          f"{xs_avg-ga_avg:+6.2f}   {xs_avg-bh_avg:+6.2f}")
    print()

    # ── KILL-CRITERION GATE (decides PASS/FAIL on the certified product) ──────
    gate_sharpes = [r[GATE_POLICY_TAG]["sharpe"] for r in rows]
    gate = evaluate_gate(gate_sharpes)
    print(f"  {GATE_POLICY_TAG} windows with OOS Sharpe > {GATE_OOS_SHARPE_THRESHOLD:g}:"
          f"  {gate.n_positive} / {gate.n_windows}  "
          f"(need >= {gate.required_windows} for PASS)")
    # Secondary diagnostics — do NOT decide the verdict.
    print(f"  [diagnostic] XS beats GA by Sharpe:  {xs_beats_ga} / {len(WINDOWS)}")
    print(f"  [diagnostic] XS beats BH by Sharpe:  {xs_beats_bh} / {len(WINDOWS)}")

    print("\n" + "=" * 100)
    if gate.passed:
        print(f"  PASS — evolved {GATE_POLICY_TAG} reached OOS Sharpe > "
              f"{GATE_OOS_SHARPE_THRESHOLD:g} on {gate.n_positive}/{gate.n_windows} "
              f"windows (>= {gate.required_fraction:.3f}).")
        print(f"         Kill-criterion satisfied — continue building on this product.")
    else:
        print(f"  FAIL — evolved {GATE_POLICY_TAG} only reached OOS Sharpe > "
              f"{GATE_OOS_SHARPE_THRESHOLD:g} on {gate.n_positive}/{gate.n_windows} "
              f"windows (need >= {gate.required_windows}).")
        print(f"         Kill-criterion VIOLATED — pivot to B&H + risk overlay.")
    print("=" * 100)
    return gate


if __name__ == "__main__":
    main()
