"""
Diagnostic: trace which RiskManagementAgent filter rule is dropping all of
PPO's high-confidence signals. Loads bar 0 of seed=1000 / n_bars=500 and
manually walks each rule, reporting how many of the 40 PPO signals survive
each filter step.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.learning_agent import LearningAgent
from agents.market_data import MarketDataAgent
from agents.portfolio import PortfolioAgent
from agents.risk import MarketState, RiskConfig, RiskManagementAgent
from config.settings import Settings
from scripts.backtest_compare import UNIVERSE, INITIAL_CASH, load_ppo_policy

SEED   = 1000
N_BARS = 500


def main() -> None:
    print("[diag] loading PPO ...")
    ppo = load_ppo_policy()
    if ppo is None:
        raise SystemExit("no ppo")

    from agents.teacher_agent import _RealDataBackend
    backend = _RealDataBackend(UNIVERSE, N_BARS, SEED)
    settings = Settings()
    mda = MarketDataAgent(backend, settings)
    mda.load()

    portfolio = PortfolioAgent(INITIAL_CASH)
    risk_agent = RiskManagementAgent(RiskConfig(min_confidence=0.20),
                                     initial_equity=INITIAL_CASH)
    cfg = risk_agent._config

    # Step to bar 0
    ts, prices, features = mda.next_step()
    portfolio.on_market(ts, prices)
    state = portfolio.get_state()

    print(f"\n[diag] bar 0 ts={ts}")
    print(f"  cash={state.cash:.2f}  total_value={state.total_value:.2f}")
    print(f"  prices index sample: {list(prices.index)[:5]}")
    print(f"  features columns: {list(features.columns)}")
    print(f"  features index sample: {list(features.index)[:5]}")
    print(f"  features rows / symbols: {len(features)}")

    sigs = ppo.generate_signals(ts, features, state)
    print(f"\n[diag] PPO sigs: total={len(sigs)}  "
          f"long={int((sigs['signal']==1).sum())}  "
          f"short={int((sigs['signal']==-1).sum())}  "
          f"high_conf={int((sigs['confidence']>=0.20).sum())}")

    # ── Walk filter rules manually ─────────────────────────────────────────────
    idx = sigs.index
    # Build existing_qty (all zeros at bar 0)
    existing_qty = pd.Series(0.0, index=idx)

    # Rule 1: signal != 0 AND confidence >= min_confidence
    keep1 = (sigs["signal"] != 0) & (sigs["confidence"] >= cfg.min_confidence)
    print(f"\n[rule1] non-flat & high-confidence: {int(keep1.sum())}/{len(idx)}")

    # Rule 2: long-only — drop shorts when not long
    keep2 = keep1.copy()
    if cfg.long_only:
        is_short = sigs["signal"] == -1
        has_long = existing_qty > 0
        keep2 &= ~is_short | has_long
        keep2 &= ~(is_short & (existing_qty <= 0))
    print(f"[rule2] after long-only short block (long_only={cfg.long_only}): "
          f"{int(keep2.sum())}")

    # Rule 3: drawdown halt — N/A at bar 0
    print(f"[rule3] drawdown halt (initial peak): N/A")

    # Rule 4: ATR filter
    keep4 = keep2.copy()
    has_atr_col = "atr" in features.columns
    print(f"\n[rule4] 'atr' in features.columns: {has_atr_col}")
    if has_atr_col:
        close   = prices["close"].reindex(idx)
        atr     = features["atr"].reindex(idx)
        atr_pct = (atr / close.replace(0, np.nan)).fillna(0.0)
        is_exit_open = (sigs["signal"] == -1) & (existing_qty.abs() > 0)
        passes_atr   = (atr_pct >= cfg.min_atr_pct) | is_exit_open
        keep4 &= passes_atr
        print(f"  cfg.min_atr_pct = {cfg.min_atr_pct}")
        print(f"  ATR sample (first 10):")
        for sym in idx[:10]:
            print(f"     {sym}: close={close.get(sym, float('nan')):.2f}  "
                  f"atr={atr.get(sym, float('nan')):.4f}  "
                  f"atr_pct={atr_pct.get(sym, float('nan')):.6f}  "
                  f"passes={bool(passes_atr.get(sym, False))}")
        print(f"  symbols passing ATR filter: {int(passes_atr.sum())}/{len(idx)}")
    print(f"[rule4] after ATR filter: {int(keep4.sum())}")

    # Rule 5: re-entry guard — N/A on empty portfolio
    print(f"[rule5] re-entry guard: N/A (no positions)")

    print(f"\n[diag] FINAL signals after all filter rules: {int(keep4.sum())}")
    if int(keep4.sum()) > 0:
        survivors = sigs[keep4]
        print(f"  survivors:\n{survivors.head(10)}")


if __name__ == "__main__":
    main()
