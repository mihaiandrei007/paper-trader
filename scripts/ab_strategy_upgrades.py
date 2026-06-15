"""
A/B harness for the 2026-06 strategy upgrades, on real cached daily data.

Four configurations, identical data windows (same seeds), identical realistic
execution (Almgren-Chriss + asymmetric slippage + IB-style fees):

  baseline   — 12-strategy GA blend, no stop-loss (the pre-upgrade system)
  stops      — + ATR trailing stop-loss (2×ATR, matches the sizing assumption)
  xs_mom     — + CrossSectionalReturnMomentum (true lookback-return momentum)
  stops+xs   — both upgrades together

Buy-and-hold runs once per window as the reference.

Usage:
    python scripts/ab_strategy_upgrades.py [--n-bars 400] [--n-windows 3]

Honest-measurement notes:
  * Windows are drawn from the SAME cached real data the GA was originally
    tuned against — treat results as in-sample evidence, not proof of edge.
    The decisive test remains scripts/backtest_compare.py on held-out data.
  * Same seed per window across configs → identical price paths, so deltas
    are attributable to the upgrade, not data luck.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.risk import RiskConfig
from scripts.backtest_compare import (
    BuyAndHoldPolicy,
    build_ga_signal_agent,
    run_backtest_episode,
)


def make_risk(stop_mult: float) -> RiskConfig:
    """Risk config identical to backtest_compare's default, ± the stop-loss."""
    return RiskConfig(min_confidence=0.20,
                      stop_loss_atr_mult=stop_mult,
                      trailing_stop=True)


CONFIGS: dict[str, dict] = {
    # name        → (include_xs_momentum, stop_loss_atr_mult)
    "baseline": {"xs": False, "stop": 0.0},
    "stops":    {"xs": False, "stop": 2.0},
    "xs_mom":   {"xs": True,  "stop": 0.0},
    "stops+xs": {"xs": True,  "stop": 2.0},
}


def main() -> None:
    p = argparse.ArgumentParser(description="A/B test of strategy upgrades")
    p.add_argument("--n-bars",    type=int, default=400)
    p.add_argument("--n-windows", type=int, default=3)
    args = p.parse_args()

    results: dict[str, list[dict]] = {name: [] for name in CONFIGS}
    bh_results: list[dict] = []

    for w in range(args.n_windows):
        seed = 1000 + w   # same seed across configs → identical data window
        print(f"\n=== Window {w + 1}/{args.n_windows} (seed={seed}, "
              f"{args.n_bars} bars of real daily data) ===")

        bh = run_backtest_episode(BuyAndHoldPolicy(), n_bars=args.n_bars,
                                  seed=seed, risk_config=make_risk(0.0))
        bh_results.append(bh)
        print(f"  {'buy&hold':10s}  return={bh['total_return']*100:+7.2f}%  "
              f"sharpe={bh['sharpe']:+5.2f}  dd={bh['max_drawdown']*100:5.2f}%")

        for name, c in CONFIGS.items():
            policy = build_ga_signal_agent(include_xs_momentum=c["xs"])
            m = run_backtest_episode(policy, n_bars=args.n_bars, seed=seed,
                                     risk_config=make_risk(c["stop"]))
            results[name].append(m)
            print(f"  {name:10s}  return={m['total_return']*100:+7.2f}%  "
                  f"sharpe={m['sharpe']:+5.2f}  dd={m['max_drawdown']*100:5.2f}%  "
                  f"trades={m['num_trades']:4d}  win={m['win_rate']*100:5.1f}%")

    # ── Aggregate ─────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print(f"{'Config':<12s} {'AvgReturn':>10s} {'AvgSharpe':>10s} "
          f"{'AvgMaxDD':>9s} {'AvgTrades':>10s} {'AvgWin%':>8s}")
    print("=" * 80)

    def row(name: str, ms: list[dict]) -> None:
        avg = lambda k: float(np.mean([m[k] for m in ms]))
        print(f"{name:<12s} {avg('total_return')*100:+9.2f}% "
              f"{avg('sharpe'):+10.2f} {avg('max_drawdown')*100:8.2f}% "
              f"{avg('num_trades'):10.0f} {avg('win_rate')*100:7.1f}%")

    row("buy&hold", bh_results)
    for name in CONFIGS:
        row(name, results[name])

    print("=" * 80)
    base_sharpe = float(np.mean([m["sharpe"] for m in results["baseline"]]))
    print("Delta vs baseline (avg Sharpe):")
    for name in CONFIGS:
        if name == "baseline":
            continue
        s = float(np.mean([m["sharpe"] for m in results[name]]))
        print(f"  {name:10s}  {s - base_sharpe:+.3f}")
    print("\nReminder: in-sample evidence. Confirm on held-out data with "
          "scripts/backtest_compare.py before trusting any improvement.")


if __name__ == "__main__":
    main()
