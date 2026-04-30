"""
Diagnostic: dump PPO action distribution across seeds 1000-1009 to find out
why ppo_alone produced 0 trades in the 10-episode backtest.

For each seed, we:
  - Load real-data backend (same as backtest_compare)
  - Step ~100 bars, calling SB3PolicyAgent.generate_signals at each
  - Record actions / confidences / signals
  - Report distribution stats:
      * |action| mean, std, min, max
      * fraction above min_confidence thresholds (0.10, 0.20)
      * sign distribution
      * any NaN/inf in scaled state

Also reports the RISK gate: how many signals would survive
RiskManagementAgent.apply_risk -> orders ?
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.broker import make_realistic_retail_exec
from agents.learning_agent import LearningAgent
from agents.market_data import MarketDataAgent
from agents.portfolio import PortfolioAgent
from agents.risk import MarketState, RiskConfig, RiskManagementAgent
from config.settings import Settings

UNIVERSE = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "AVGO",
    "ORCL", "CRM", "ADBE", "NFLX", "AMD", "INTC", "QCOM", "CSCO",
    "JPM", "V", "MA", "BAC", "WFC", "GS", "MS", "C",
    "JNJ", "PFE", "UNH", "MRK", "LLY", "ABBV", "TMO", "ABT",
    "XOM", "CVX", "COP", "WMT", "HD", "MCD", "KO", "PEP",
]
INITIAL_CASH = 100_000.0


def load_ppo():
    from stable_baselines3 import PPO
    from agents.sb3_agent import SB3PolicyAgent
    learner = LearningAgent(symbols=UNIVERSE)
    scaler_path = ROOT / "data" / "training" / "scaler.npz"
    data = np.load(scaler_path)
    learner._scaler_mean    = data["mean"]
    learner._scaler_std     = data["std"]
    learner._n_sym_features = int(len(data["mean"]))
    model_path = ROOT / "data" / "training" / "sb3_model" / "best_model.zip"
    model = PPO.load(str(model_path.with_suffix("")))
    return SB3PolicyAgent(
        model, UNIVERSE, learner._feature_cols,
        scaler_mean=learner._scaler_mean,
        scaler_std=learner._scaler_std,
    ), learner


def diag_seed(ppo, learner, seed: int, n_bars: int = 100, n_steps: int = 50) -> dict:
    """Step n_steps bars on seed, collect action stats and risk-gate survival."""
    from agents.teacher_agent import _RealDataBackend

    settings = Settings()
    backend  = _RealDataBackend(UNIVERSE, n_bars, seed)
    mda = MarketDataAgent(backend, settings)
    mda.load()

    risk_agent = RiskManagementAgent(RiskConfig(min_confidence=0.20),
                                     initial_equity=INITIAL_CASH)
    portfolio  = PortfolioAgent(INITIAL_CASH)

    all_actions:    list[np.ndarray] = []
    all_signals:    list[np.ndarray] = []
    all_confs:      list[np.ndarray] = []
    nan_state_bars  = 0
    risk_orders     = []  # one entry per bar = number of orders that pass risk
    raw_state_norms = []
    scaled_state_norms = []

    bar = 0
    while mda.has_next() and bar < n_steps:
        ts, prices, features = mda.next_step()
        portfolio.on_market(ts, prices)
        before = portfolio.get_state()

        # === run PPO inference manually so we can capture state ===
        raw = LearningAgent.encode_state(features, before, UNIVERSE,
                                         ppo._feature_cols)
        if ppo._scaler_mean is not None:
            scaled = raw.copy()
            n      = ppo._n_sym
            denom  = np.where(ppo._scaler_std > 1e-8, ppo._scaler_std, 1.0)
            scaled[:n] = (raw[:n] - ppo._scaler_mean) / denom
        else:
            scaled = raw
        if np.isnan(scaled).any() or np.isinf(scaled).any():
            nan_state_bars += 1
        scaled = np.nan_to_num(scaled, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)

        raw_state_norms.append(float(np.linalg.norm(raw[:ppo._n_sym])))
        scaled_state_norms.append(float(np.linalg.norm(scaled[:ppo._n_sym])))

        action, _ = ppo._model.predict(scaled, deterministic=True)
        action    = np.clip(action, -1.0, 1.0)
        signal    = np.where(action >= 0, 1, -1).astype(int)
        confidence = np.abs(action)

        all_actions.append(action)
        all_signals.append(signal)
        all_confs.append(confidence)

        # === risk gate ===
        sigs = pd.DataFrame({"signal": signal, "confidence": confidence},
                            index=UNIVERSE)
        ms = MarketState(timestamp=ts, prices=prices, features=features)
        try:
            orders = risk_agent.apply_risk(sigs, before, ms)
            risk_orders.append(len(orders))
        except Exception:
            risk_orders.append(0)

        bar += 1

    A = np.concatenate(all_actions)
    C = np.concatenate(all_confs)
    S = np.concatenate(all_signals)
    return {
        "seed":              seed,
        "n_bars":            bar,
        "action_mean":       float(A.mean()),
        "action_std":        float(A.std()),
        "abs_action_mean":   float(np.abs(A).mean()),
        "abs_action_std":    float(np.abs(A).std()),
        "frac_abs_ge_0.10":  float((np.abs(A) >= 0.10).mean()),
        "frac_abs_ge_0.20":  float((np.abs(A) >= 0.20).mean()),
        "frac_abs_ge_0.50":  float((np.abs(A) >= 0.50).mean()),
        "frac_saturated":    float((np.abs(A) >= 0.99).mean()),
        "frac_long":         float((S == 1).mean()),
        "frac_short":        float((S == -1).mean()),
        "nan_state_bars":    nan_state_bars,
        "raw_state_norm_mean":    float(np.mean(raw_state_norms)),
        "scaled_state_norm_mean": float(np.mean(scaled_state_norms)),
        "total_orders_passed_risk": int(sum(risk_orders)),
        "bars_with_any_order":      int(sum(1 for x in risk_orders if x > 0)),
    }


def main() -> None:
    print("[diag] loading PPO + scaler ...")
    ppo, learner = load_ppo()
    print(f"[diag] feature_cols={len(ppo._feature_cols)}  n_sym_features={ppo._n_sym}")
    print(f"[diag] scaler_mean[:5]={ppo._scaler_mean[:5] if ppo._scaler_mean is not None else None}")

    rows = []
    for seed in range(1000, 1010):
        print(f"\n[diag] running seed={seed} ...")
        r = diag_seed(ppo, learner, seed, n_bars=500, n_steps=20)
        rows.append(r)
        print(f"  bars={r['n_bars']:3d}  "
              f"|a|_mean={r['abs_action_mean']:.3f}  "
              f">=0.10={r['frac_abs_ge_0.10']*100:5.1f}%  "
              f">=0.20={r['frac_abs_ge_0.20']*100:5.1f}%  "
              f"sat={r['frac_saturated']*100:5.1f}%  "
              f"long={r['frac_long']*100:5.1f}%  "
              f"orders_passed_risk={r['total_orders_passed_risk']:4d}  "
              f"bars_with_orders={r['bars_with_any_order']:3d}/{r['n_bars']}  "
              f"nan_state={r['nan_state_bars']}")

    print("\n=== summary across seeds ===")
    df = pd.DataFrame(rows)
    print(df[["seed", "abs_action_mean", "frac_abs_ge_0.20", "frac_saturated",
              "frac_long", "total_orders_passed_risk",
              "bars_with_any_order"]].to_string(index=False))


if __name__ == "__main__":
    main()
