"""
Backtest 4 policies side-by-side on real held-out historical data:

  1. Buy-and-Hold      — TRUE baseline: equal-weight ~100% long all symbols at
                          the start of the test window, held at a constant share
                          count to the end (H4: bypasses the risk/sizing layer)
  2. GA SignalAgent    — classical multi-strategy ensemble
  3. PPO solo          — trained PPO model from BC + fine-tune
  4. Agreement-Gating  — PPO + GA ensemble (only trade on agreement)

Each policy runs through the SAME real-data backend with Stage 2 realistic
execution (Almgren-Chriss + asymmetric slippage + IB-style fees + OHLC clip).

OUT-OF-SAMPLE (C4, audit 2026-06-15): evaluation windows are drawn ONLY from the
chronological TEST region — the most-recent OOS_TEST_FRACTION (default 30%) of each
symbol's history (backend region="test"). The teacher trains on the earlier TRAIN
region (region="train"), so train and eval windows are time-disjoint and these
numbers are genuinely held-out rather than in-sample. NOTE: the numbers only become
meaningful once the BC/PPO models are RE-TRAINED with the train-region restriction —
checkpoints trained on the full history are still contaminated.

Reports for each: total_return, annualized_return, sharpe, max_drawdown,
win_rate, num_trades, avg_pnl_per_trade.

SELF-CONSISTENT SHARPE (H5, audit 2026-06-15): the headline Sharpe is computed
by the canonical agents.performance.MetricsAgent (explicit risk-free rate +
sample std ddof=1 + explicit annualization) and the winner is RANKED on it — so
the reported/ranked figure matches MetricsReport exactly rather than the old
no-rf / population-std (ddof=0) formula that ran higher and could pick a
different winner. Hourly annualization is derived from the realized timestamp
spacing instead of a hard-coded 252×6.5.

Usage:
    python scripts/backtest_compare.py [--n-bars 500] [--n-episodes 5]
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.broker import make_realistic_retail_exec
from agents.ensemble_agent import AgreementGatingEnsemble
from agents.performance import MetricsAgent
from core.events import Direction, OrderEvent, OrderType
from agents.learning_agent import LearningAgent
from agents.market_data import MarketDataAgent
from agents.portfolio import PortfolioAgent
from agents.risk import MarketState, RiskConfig, RiskManagementAgent
from agents.signal_agent import (
    SignalAgent,
    SMACrossoverStrategy,
    MeanReversionStrategy,
    MomentumBreakoutStrategy,
    TrendReversalStrategy,
    TimeSeriesMomentumStrategy,
    SupertrendStrategy,
    BollingerSqueezeStrategy,
    ElderImpulseStrategy,
    RSIDivergenceStrategy,
    VolatilityRegimeStrategy,
    PriceMACDDivergenceStrategy,
    CrossSectionalMomentumStrategy,
)
from config.settings import Settings


# ── Universe (must match training) ────────────────────────────────────────────

UNIVERSE = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "AVGO",
    "ORCL", "CRM", "ADBE", "NFLX", "AMD", "INTC", "QCOM", "CSCO",
    "JPM", "V", "MA", "BAC", "WFC", "GS", "MS", "C",
    "JNJ", "PFE", "UNH", "MRK", "LLY", "ABBV", "TMO", "ABT",
    "XOM", "CVX", "COP", "WMT", "HD", "MCD", "KO", "PEP",
]

INITIAL_CASH = 100_000.0

# H5 (audit 2026-06-15): the headline Sharpe must be the SAME convention as the
# canonical agents.performance.MetricsAgent (explicit rf, ddof=1, explicit
# annualization). The risk-free rate used everywhere here is PortfolioAgent's
# default so the backtest, the portfolio, and any MetricsReport all agree.
RISK_FREE_RATE = 0.03

# Daily ≈252 trading days/year. Hourly is derived from realized timestamp spacing
# (see bars_per_year) rather than a hard-coded 6.5-session guess.
_DAILY_BARS_PER_YEAR = 252.0


def bars_per_year(use_hourly: bool,
                  timestamps: "pd.DatetimeIndex | None" = None) -> float:
    """Periods/year used for BOTH Sharpe annualization and the CAGR exponent.

    Daily: 252. Hourly: derive the realized average bars per calendar year from
    the actual timestamp spacing (H5: stop hard-coding 252×6.5, which assumes a
    6.5-hour session that the data may not have). Falls back to the old 252×6.5
    constant only when timestamps are unavailable or degenerate.
    """
    if not use_hourly:
        return _DAILY_BARS_PER_YEAR
    if timestamps is not None and len(timestamps) >= 2:
        ts = pd.DatetimeIndex(timestamps)
        span_seconds = (ts[-1] - ts[0]).total_seconds()
        if span_seconds > 0:
            bars = len(ts) - 1
            seconds_per_year = 365.25 * 24 * 3600.0
            return float(bars * seconds_per_year / span_seconds)
    return _DAILY_BARS_PER_YEAR * 6.5   # legacy fallback


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_learner() -> LearningAgent:
    """Load the LearningAgent with fitted scaler from disk."""
    learner = LearningAgent(symbols=UNIVERSE)
    scaler_path = ROOT / "data" / "training" / "scaler.npz"
    if scaler_path.exists():
        data = np.load(scaler_path)
        learner._scaler_mean    = data["mean"]
        learner._scaler_std     = data["std"]
        learner._n_sym_features = int(len(data["mean"]))
        print(f"[backtest] loaded scaler ({learner._n_sym_features} sym features)")
    return learner


def load_ppo_policy() -> Optional[Any]:
    """Load the trained PPO model as an SB3PolicyAgent. Returns None if missing."""
    model_path = ROOT / "data" / "training" / "sb3_model" / "best_model.zip"
    if not model_path.exists():
        print("[backtest] WARN: no PPO model found at", model_path)
        return None
    try:
        from stable_baselines3 import PPO
        from agents.sb3_agent import SB3PolicyAgent
        learner = load_learner()
        model = PPO.load(str(model_path.with_suffix("")))
        # Pass scaler arrays — without them the policy sees raw (out-of-distribution)
        # observations and the actions degenerate to saturated outputs.
        return SB3PolicyAgent(
            model, UNIVERSE, learner._feature_cols,
            scaler_mean=learner._scaler_mean,
            scaler_std=learner._scaler_std,
        )
    except Exception as e:
        print(f"[backtest] WARN: PPO load failed: {e}")
        return None


def build_ga_signal_agent(include_xs_momentum: bool = False) -> SignalAgent:
    """
    Build the standard 12-strategy GA agent (matches teacher_agent).

    include_xs_momentum=True appends CrossSectionalReturnMomentum (true
    Jegadeesh-Titman lookback-return momentum) as a 13th strategy — used by
    scripts/ab_strategy_upgrades.py to measure its marginal contribution.
    """
    s = Settings()
    strategies: list = [
        SMACrossoverStrategy(rsi_overbought=s.rsi_overbought,
                             rsi_oversold=s.rsi_oversold,
                             max_gap_pct=s.max_gap_pct),
        MeanReversionStrategy(rsi_overbought=min(s.rsi_overbought, 70),
                              rsi_oversold=max(s.rsi_oversold, 30)),
        MomentumBreakoutStrategy(breakout_pct=0.03),
        TrendReversalStrategy(overbought_soft=65, oversold_soft=35),
        TimeSeriesMomentumStrategy(),
        SupertrendStrategy(),
        BollingerSqueezeStrategy(),
        ElderImpulseStrategy(),
        RSIDivergenceStrategy(),
        VolatilityRegimeStrategy(),
        PriceMACDDivergenceStrategy(),
        CrossSectionalMomentumStrategy(),
    ]
    if include_xs_momentum:
        from agents.cross_sectional_strategies import CrossSectionalReturnMomentum
        strategies.append(CrossSectionalReturnMomentum())
    return SignalAgent(*strategies, epsilon=0.0)   # deterministic for reproducible backtest


# ── Buy-and-Hold baseline ─────────────────────────────────────────────────────

class BuyAndHoldPolicy:
    """
    TRUE buy-and-hold baseline (H4, audit 2026-06-15).

    A fair benchmark allocates ~100% of capital EQUAL-WEIGHT across the universe
    at the start of the (test-region) window and then HOLDS a constant share
    count to the end — no per-bar resizing, no 5%/name cap, no stop-loss.

    Previously this class emitted signal=1 on the first bar and 0 forever, but
    those signals were still routed through `risk_agent.apply_risk`, which sized
    ~risk_per_trade_pct, clipped every name to max_position_pct=0.05 of equity,
    dropped low-ATR names and could stop the "baseline" out. That left the book
    ~5%/name invested — a risk-managed strategy, NOT buy-and-hold — making every
    active policy look better than it should against the benchmark.

    `RAW_PASSTHROUGH = True` tells run_backtest_episode to BYPASS the risk/sizing
    layer for this policy and instead deploy the explicit equal-weight orders
    `build_entry_orders` returns. The orders still flow through the SAME realistic
    broker (Almgren-Chriss + asymmetric slippage + IB fees) on the NEXT bar, so
    the entry execution is just as realistic — it is simply a HOLD, not a
    risk-gated strategy.
    """

    # Sentinel read by run_backtest_episode to skip the risk layer for this path.
    RAW_PASSTHROUGH = True

    def __init__(self) -> None:
        self._invested = False

    def build_entry_orders(self, ts, prices_df, portfolio_state) -> list[OrderEvent]:
        """One-shot equal-weight entry: split the starting cash across every
        symbol with a tradeable open price, then hold forever. Returns [] on
        every subsequent bar (constant share count → genuine buy-and-hold).

        Orders are sent straight to the broker (no sizing/cap/stop), executing at
        the NEXT bar's open like every other order in the loop.
        """
        if self._invested:
            return []   # already deployed — hold the constant share count

        # 'open' is what the broker fills at next bar; fall back to close.
        open_px = prices_df["open"] if "open" in prices_df.columns else prices_df["close"]
        tradeable = open_px[(open_px > 0) & open_px.notna()]
        n = len(tradeable)
        if n == 0:
            return []   # nothing to buy yet — try again next bar

        self._invested = True
        cash_per_name = portfolio_state.cash / n
        orders: list[OrderEvent] = []
        for sym, px in tradeable.items():
            qty = cash_per_name / float(px)
            if qty <= 0:
                continue
            orders.append(OrderEvent(
                timestamp  = ts,
                symbol     = sym,
                order_type = OrderType.MARKET,
                direction  = Direction.LONG,
                quantity   = qty,
            ))
        return orders


# ── Single backtest run ───────────────────────────────────────────────────────

def run_backtest_episode(
    policy:      Any,
    n_bars:      int = 500,
    seed:        int = 42,
    use_hourly:  bool = False,
    verbose:     bool = False,
    risk_config: Optional[RiskConfig] = None,
) -> dict:
    """
    Run one episode with the given policy on real held-out data.

    Returns dict with metrics: total_return, sharpe, max_drawdown, num_trades,
    win_rate, avg_pnl_per_trade, equity_curve (list).
    """
    # Lazy imports to avoid teacher dependencies at module load
    from agents.teacher_agent import _RealDataBackend, _HourlyRealDataBackend
    from config.settings import HOURLY_SETTINGS

    # C4 (audit 2026-06-15): evaluate ONLY on the chronological TEST region. Both
    # backends carve the most-recent OOS_TEST_FRACTION (default 30%) of each symbol's
    # history as the out-of-sample TEST slice; training samples region="train" (the
    # earlier 70%), so these eval windows are time-disjoint from the training windows
    # and the reported Sharpe is genuinely held-out — not in-sample. (region= is a
    # keyword arg with default "all", so the 3-positional call signature the teacher
    # loops + the test monkeypatch rely on is unaffected.)
    settings = HOURLY_SETTINGS if use_hourly else Settings()
    if use_hourly:
        backend = _HourlyRealDataBackend(UNIVERSE, n_bars, seed, region="test")
    else:
        backend = _RealDataBackend(UNIVERSE, n_bars, seed, region="test")

    mda = MarketDataAgent(backend, settings)
    mda.load()

    # Stage 2 realistic execution + standard risk management
    risk_agent = RiskManagementAgent(risk_config or RiskConfig(min_confidence=0.20),
                                     initial_equity=INITIAL_CASH)
    broker     = make_realistic_retail_exec(
        max_volume_participation=0.05, eta=0.15, asymmetry_ratio=1.25,
        per_share_fee=0.002, flat_min_fee=0.50,
    )
    portfolio  = PortfolioAgent(INITIAL_CASH)

    # H4 (audit 2026-06-15): a policy advertising RAW_PASSTHROUGH (the true
    # buy-and-hold baseline) BYPASSES the risk/sizing layer entirely. Its
    # explicit equal-weight orders go straight to the broker so ~100% of capital
    # is deployed and held at a CONSTANT share count — a fair benchmark, not a
    # risk-managed ~5%/name strategy.
    raw_passthrough = bool(getattr(policy, "RAW_PASSTHROUGH", False)) \
        and hasattr(policy, "build_entry_orders")

    n_fills = 0
    bar_count = 0
    pending_orders: list = []  # one-bar delay: orders execute on NEXT bar
    timestamps: list = []      # realized bar times (drives hourly bars/year, H5)
    qty_history: list = []     # per-bar {symbol: shares} snapshots (B&H constancy)

    while mda.has_next():
        ts, prices, features = mda.next_step()
        timestamps.append(ts)

        # Execute pending orders from previous bar (no lookahead)
        if pending_orders:
            fills = broker.simulate_execution(pending_orders, prices)
            for fill in fills:
                portfolio.on_fill(fill)
            n_fills += len(fills)
            pending_orders = []

        # Mark portfolio at this bar's close
        portfolio.on_market(ts, prices)

        # Snapshot current share counts AFTER this bar's fills/marking so the
        # buy-and-hold constancy check sees the post-entry, held positions.
        before = portfolio.get_state()
        qty_history.append({s: p.quantity for s, p in before.positions.items()})

        # Generate new orders for execution NEXT bar
        if raw_passthrough:
            # TRUE buy-and-hold: explicit equal-weight orders, NO risk layer.
            try:
                pending_orders = policy.build_entry_orders(ts, prices, before)
            except Exception as e:
                if verbose:
                    print(f"  B&H entry error at bar {bar_count}: {e}")
                pending_orders = []
        else:
            try:
                sigs = policy.generate_signals(ts, features, before)
            except Exception as e:
                if verbose:
                    print(f"  policy error at bar {bar_count}: {e}")
                sigs = pd.DataFrame({"signal": pd.Series(dtype=int),
                                     "confidence": pd.Series(dtype=float)})

            # Always run the risk layer — even with no signals it must evaluate
            # stop-loss exits for open positions on every bar.
            if sigs is None:
                sigs = pd.DataFrame({"signal": pd.Series(dtype=int),
                                     "confidence": pd.Series(dtype=float)})
            ms = MarketState(timestamp=ts, prices=prices, features=features)
            try:
                pending_orders = risk_agent.apply_risk(sigs, before, ms)
            except Exception as e:
                if verbose:
                    print(f"  risk error at bar {bar_count}: {e}")
                pending_orders = []

        bar_count += 1

    # Compute metrics from equity curve
    eq = portfolio.equity_curve
    if eq.empty:
        return _empty_metrics(bar_count, n_fills)

    eq_arr = eq.values.astype(float)
    initial = eq_arr[0]
    final   = eq_arr[-1]
    total_return = (final - initial) / initial

    # H5 (audit 2026-06-15): annualize on the REALIZED bar frequency. Daily=252;
    # hourly is derived from the actual timestamp span, not a hard-coded 252×6.5.
    periods_per_year = bars_per_year(use_hourly, pd.DatetimeIndex(timestamps))

    # H5: ONE Sharpe convention for the whole engine. Use the canonical
    # MetricsAgent._sharpe (explicit rf + ddof=1 + explicit annualization) so the
    # ranked figure is identical to what MetricsReport / PortfolioAgent report —
    # not the old no-rf / population-std (ddof=0) formula that ran higher and
    # could crown a different winner.
    sharpe = MetricsAgent(RISK_FREE_RATE)._sharpe(eq_arr, periods_per_year=periods_per_year)

    # Max drawdown
    running_max = np.maximum.accumulate(eq_arr)
    drawdowns   = (running_max - eq_arr) / running_max
    max_dd      = float(drawdowns.max()) if len(drawdowns) else 0.0

    # Closed-trade stats
    closed = portfolio.closed_trades
    n_trades = len(closed)
    if n_trades > 0:
        pnls     = np.array([t["realized_pnl"] for t in closed])
        win_rate = float((pnls > 0).mean())
        avg_pnl  = float(pnls.mean())
    else:
        win_rate, avg_pnl = 0.0, 0.0

    # Annualized return (geometric) — same periods/year as the Sharpe.
    years = max(bar_count / periods_per_year, 1e-9)
    if final > 0 and initial > 0:
        ann_return = (final / initial) ** (1 / years) - 1
    else:
        ann_return = -1.0

    # Fraction of final equity deployed in positions (the B&H benchmark must be
    # ~fully invested; a risk-gated baseline would sit at ~5%/name → mostly cash).
    final_state   = portfolio.get_state()
    invested_val  = sum(abs(p.market_value) for p in final_state.positions.values())
    invested_frac = float(invested_val / final) if final > 0 else 0.0

    return {
        "total_return":  total_return,
        "ann_return":    ann_return,
        "sharpe":        sharpe,
        "max_drawdown":  max_dd,
        "win_rate":      win_rate,
        "num_trades":    n_trades,
        "num_fills":     n_fills,
        "avg_pnl":       avg_pnl,
        "final_equity":  final,
        "bars":          bar_count,
        # Diagnostics / test hooks (H4, H5):
        "equity_curve":     eq_arr.tolist(),
        "periods_per_year": periods_per_year,
        "bh_qty_history":   qty_history,
        "bh_invested_frac": invested_frac,
    }


def _empty_metrics(bars: int, fills: int) -> dict:
    return {
        "total_return": 0.0, "ann_return": 0.0, "sharpe": 0.0,
        "max_drawdown": 0.0, "win_rate": 0.0, "num_trades": 0,
        "num_fills": fills, "avg_pnl": 0.0,
        "final_equity": INITIAL_CASH, "bars": bars,
        "equity_curve": [], "periods_per_year": _DAILY_BARS_PER_YEAR,
        "bh_qty_history": [], "bh_invested_frac": 0.0,
    }


# ── Comparison harness ────────────────────────────────────────────────────────

def run_comparison(n_episodes: int = 3, n_bars: int = 500, use_hourly: bool = False) -> None:
    """Run all 4 policies across N episodes, print per-policy summary."""
    print(f"\n[backtest] Loading policies...")
    ppo_policy = load_ppo_policy()

    if ppo_policy is None:
        print("[backtest] FATAL: PPO model not loadable — cannot run PPO/Ensemble comparisons")

    policies = [
        ("buy_and_hold", lambda: BuyAndHoldPolicy()),
        ("ga_alone",     lambda: build_ga_signal_agent()),    # fresh per-episode for stateless GA
    ]
    if ppo_policy is not None:
        policies.append(("ppo_alone",    lambda: ppo_policy))
        policies.append(("ens_flat",     lambda: AgreementGatingEnsemble(
            ppo_policy, build_ga_signal_agent(), on_disagreement="flat")))
        policies.append(("ens_use_ppo",  lambda: AgreementGatingEnsemble(
            ppo_policy, build_ga_signal_agent(), on_disagreement="use_ppo")))

    # Aggregate per-policy metrics across episodes
    results: dict = {name: [] for name, _ in policies}

    for ep in range(n_episodes):
        seed = 1000 + ep   # deterministic but distinct seeds
        print(f"\n=== Episode {ep+1}/{n_episodes} (seed={seed}) ===")
        for name, factory in policies:
            policy = factory()
            try:
                m = run_backtest_episode(policy, n_bars=n_bars, seed=seed,
                                         use_hourly=use_hourly)
                results[name].append(m)
                print(f"  {name:14s}  return={m['total_return']*100:+6.2f}%  "
                      f"sharpe={m['sharpe']:+5.2f}  dd={m['max_drawdown']*100:5.2f}%  "
                      f"trades={m['num_trades']:3d}  win_rate={m['win_rate']*100:5.1f}%")
            except Exception as e:
                print(f"  {name:14s}  FAILED: {e}")

    # ── Aggregate report ─────────────────────────────────────────────────────
    print("\n" + "=" * 78)
    print(f"{'Policy':<14s}  {'AvgReturn':>10s}  {'AvgSharpe':>10s}  "
          f"{'AvgDD':>8s}  {'AvgTrades':>10s}  {'AvgWinRate':>11s}")
    print("=" * 78)
    for name, _ in policies:
        m_list = results[name]
        if not m_list:
            print(f"{name:<14s}  (no successful runs)")
            continue
        avg = lambda k: np.mean([m[k] for m in m_list])
        print(f"{name:<14s}  {avg('total_return')*100:+9.2f}%  "
              f"{avg('sharpe'):+10.2f}  {avg('max_drawdown')*100:7.2f}%  "
              f"{avg('num_trades'):10.0f}  {avg('win_rate')*100:10.1f}%")

    # Pick winner by Sharpe — the SAME canonical MetricsAgent Sharpe
    # (rf + ddof=1) computed in run_backtest_episode, so the ranking is on a
    # metric consistent with the rest of the engine (H5).
    print("\n" + "=" * 78)
    winners = sorted(
        [(name, np.mean([m['sharpe'] for m in results[name]])) for name, _ in policies if results[name]],
        key=lambda x: -x[1],
    )
    print("Ranking by avg Sharpe:")
    for i, (name, sharpe) in enumerate(winners, 1):
        print(f"  {i}. {name:<14s}  Sharpe = {sharpe:+.3f}")
    print("=" * 78)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="Backtest comparison of 4 policies")
    p.add_argument("--n-episodes", type=int, default=3, help="episodes per policy")
    p.add_argument("--n-bars",     type=int, default=500, help="bars per episode")
    p.add_argument("--hourly",     action="store_true", help="use hourly data")
    args = p.parse_args()

    run_comparison(n_episodes=args.n_episodes, n_bars=args.n_bars, use_hourly=args.hourly)


if __name__ == "__main__":
    main()
