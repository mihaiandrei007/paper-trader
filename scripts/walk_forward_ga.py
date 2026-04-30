"""
Day 1 kill-criterion experiment: walk-forward GA-only baseline.

Per the architect's plan: if the classical GA SignalAgent (12 strategies)
cannot achieve OOS Sharpe > 0 on >=2 of 3 non-overlapping windows of real
2020-2026 data, then no ML on top can save us — pivot to B&H + risk overlay.

This script:
- Loads real CSVs directly with explicit date windows (no random pick)
- Runs 6 non-overlapping ~1-year windows covering 2020-2026
- Reports per-window: GA Sharpe / return / DD vs B&H
- Aggregates: how many windows are GA Sharpe > 0?

NOT about hyperparameter fitting yet — just measuring whether GA with
defensible defaults has any signal across diverse regimes (COVID crash,
bull run, 2022 bear, AI rally, etc.).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.broker import make_realistic_retail_exec
from agents.market_data import MarketDataAgent
from agents.portfolio import PortfolioAgent
from agents.risk import MarketState, RiskConfig, RiskManagementAgent
from config.settings import Settings
from scripts.backtest_compare import (
    UNIVERSE, INITIAL_CASH, build_ga_signal_agent, BuyAndHoldPolicy,
)
from agents.signal_agent import SignalAgent, CrossSectionalMomentumStrategy
from agents.cross_sectional_strategies import (
    CrossSectionalRSIReversion,
    CrossSectionalLowVol,
    CrossSectionalMACDDivergence,
    BreadthRegimeFilter,
)


def build_lean_xs_agent() -> SignalAgent:
    """Lean GA with only cross-sectional rank-based strategies."""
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
    start:   str,
    end:     str,
    label:   str = "",
) -> dict:
    """Run one policy across a fixed [start, end] window. Returns metrics."""
    backend = _FixedWindowBackend(UNIVERSE, start, end)
    backend.load()

    settings = Settings()
    mda = MarketDataAgent(backend, settings)
    mda.load()

    risk_agent = RiskManagementAgent(RiskConfig(min_confidence=0.20),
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
    rets = np.diff(eq_arr) / eq_arr[:-1]
    sharpe = ((rets.mean() / rets.std()) * np.sqrt(252)) \
        if (len(rets) > 1 and rets.std() > 1e-12) else 0.0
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


POLICIES = [
    ("BH",  BuyAndHoldPolicy),         # baseline
    ("GA",  build_ga_signal_agent),    # original 12-strategy
    ("XS",  build_lean_xs_agent),      # lean cross-sectional (Day 2 candidate)
]


def main() -> None:
    print(f"\n[walk-fwd] === Day 2 Kill-Criterion: Cross-Sectional GA ===")
    print(f"[walk-fwd] {len(WINDOWS)} non-overlapping windows. Comparing:")
    print(f"            BH = buy-and-hold baseline")
    print(f"            GA = original 12-strategy SignalAgent")
    print(f"            XS = lean cross-sectional (5 rank-based strategies)")
    print(f"[walk-fwd] Day 2 pass criteria: XS Sharpe lifts >=+0.15 vs GA AND beats BH on >=2 windows\n")

    rows: list[dict] = []
    for label, start, end in WINDOWS:
        print(f"=== {label}  ({start} -> {end}) ===")
        per_window: dict = {"label": label, "start": start, "end": end}
        for tag, factory in POLICIES:
            try:
                m = run_window(factory, start, end, label=f"{label}_{tag}")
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
    xs_pos, xs_beats_ga, xs_beats_bh = 0, 0, 0
    for r in rows:
        bh, ga, xs = r["BH"]["sharpe"], r["GA"]["sharpe"], r["XS"]["sharpe"]
        bh_sh.append(bh); ga_sh.append(ga); xs_sh.append(xs)
        if xs > 0:    xs_pos += 1
        if xs > ga:   xs_beats_ga += 1
        if xs > bh:   xs_beats_bh += 1
        print(f"{r['label']:<28s}  {bh:+6.2f}   {ga:+6.2f}   {xs:+6.2f}   "
              f"{xs-ga:+6.2f}   {xs-bh:+6.2f}   {r['XS']['max_drawdown']*100:5.2f}%")
    print("=" * 100)
    bh_avg, ga_avg, xs_avg = np.mean(bh_sh), np.mean(ga_sh), np.mean(xs_sh)
    print(f"{'AVG Sharpe':<28s}  {bh_avg:+6.2f}   {ga_avg:+6.2f}   {xs_avg:+6.2f}   "
          f"{xs_avg-ga_avg:+6.2f}   {xs_avg-bh_avg:+6.2f}")
    print()
    print(f"  XS windows with Sharpe > 0:        {xs_pos} / {len(WINDOWS)}")
    print(f"  XS windows beating GA by Sharpe:   {xs_beats_ga} / {len(WINDOWS)}")
    print(f"  XS windows beating BH by Sharpe:   {xs_beats_bh} / {len(WINDOWS)}")

    # ── DAY 2 VERDICT ────────────────────────────────────────────────────────
    print("\n" + "=" * 100)
    lift = xs_avg - ga_avg
    avg_shows_lift   = lift >= 0.15
    enough_pos       = xs_pos >= (len(WINDOWS) * 2 // 3)
    beats_bh_some    = xs_beats_bh >= 2

    if avg_shows_lift and beats_bh_some:
        print(f"  PASS — Cross-sectional features lift avg Sharpe by {lift:+.2f} (>= +0.15)")
        print(f"         and beat BH on {xs_beats_bh} windows. Cross-sectional thesis CONFIRMED.")
        print(f"         Continue to Day 4: XGBoost on next-bar return prediction.")
    elif avg_shows_lift:
        print(f"  PARTIAL — XS lifts vs GA by {lift:+.2f} but doesn't beat BH ({xs_beats_bh}/{len(WINDOWS)} wins).")
        print(f"            Suggests universe has structure but BH is still the gold standard.")
        print(f"            Consider Day 4 XGBoost OR pivot to ship BH + risk overlay.")
    elif enough_pos:
        print(f"  WEAK PASS — XS positive on {xs_pos}/{len(WINDOWS)} but no significant lift over GA ({lift:+.2f}).")
        print(f"              Cross-sectional thesis weakly supported; not worth more compute.")
    else:
        print(f"  FAIL — XS Sharpe lift is only {lift:+.2f} vs GA (need >= +0.15)")
        print(f"         and only {xs_pos}/{len(WINDOWS)} positive Sharpe windows.")
        print(f"         Cross-sectional thesis WRONG for this universe at this frequency.")
        print(f"         RECOMMENDATION: pivot universe (small-caps, hourly, crypto) OR")
        print(f"         ship F (B&H + 200d MA risk-off overlay) and stop investing here.")
    print("=" * 100)


if __name__ == "__main__":
    main()
