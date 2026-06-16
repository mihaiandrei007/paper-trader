"""Tests for the 2026-06-16 'trades directly better' features (all opt-in, OFF by default):
vol-targeted inverse-vol sizing, the cost-aware entry gate, and hysteresis.

Red-then-green: each asserts the NEW behavior, which the pre-feature code does not have.
Backward-compat is guarded by the existing test_risk.py / test_risk_buying_power.py staying
green with the new config at defaults.
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from agents.risk import MarketState, RiskConfig, RiskManagementAgent
from core.events import Direction, PortfolioState, Position


T0 = datetime(2024, 1, 2, 16, 0, 0)
TS = pd.Timestamp("2024-01-02")


def _market(rows: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """rows: {sym: {'close': float, 'atr': float}} -> (prices_df, features_df)."""
    syms = list(rows)
    close = {s: rows[s]["close"] for s in syms}
    atr = {s: rows[s]["atr"] for s in syms}
    prices = pd.DataFrame({
        "open": close,
        "high": {s: close[s] * 1.01 for s in syms},
        "low": {s: close[s] * 0.99 for s in syms},
        "close": close,
        "volume": {s: 1e6 for s in syms},
    })
    features = pd.DataFrame({"close": close, "rsi": {s: 50.0 for s in syms}, "atr": atr})
    return prices, features


def _candidates(d: dict) -> pd.DataFrame:
    """d: {sym: (signal, confidence)} -> candidates frame."""
    return pd.DataFrame(
        {"signal": [v[0] for v in d.values()], "confidence": [v[1] for v in d.values()]},
        index=list(d),
    )


def _state(cash: float, positions: dict | None = None, total_value: float | None = None):
    positions = positions or {}
    total = (cash + sum(p.market_value for p in positions.values())
             if total_value is None else total_value)
    return PortfolioState(timestamp=T0, cash=cash, positions=positions,
                          realised_pnl=0.0, total_value=total)


def _market_state(rows):
    prices, features = _market(rows)
    return MarketState(timestamp=TS, prices=prices, features=features)


# ── Vol-targeted, inverse-vol sizing ──────────────────────────────────────────

def test_vol_target_inverse_vol_gives_equal_risk():
    """Two symbols with sigma_A = 2*sigma_B and equal confidence must be sized so
    notional_A = 0.5*notional_B (equal risk contribution = inverse-vol)."""
    cfg = RiskConfig(vol_target_annual=0.12, vol_floor=0.005, min_confidence=0.1,
                     max_open_positions=20)
    agent = RiskManagementAgent(cfg, initial_equity=100_000.0)
    prices, features = _market({"A": {"close": 100.0, "atr": 4.0},   # sigma=0.04
                                "B": {"close": 100.0, "atr": 2.0}})  # sigma=0.02
    cands = _candidates({"A": (1, 0.5), "B": (1, 0.5)})
    qty = agent._size_positions(cands, prices, features, 100_000.0, cfg)
    # close is equal, so qty ratio == notional ratio == sigma_A/sigma_B == 2.
    assert np.isclose(qty["B"] / qty["A"], 2.0, rtol=1e-6)


def test_vol_target_matches_formula():
    """Single-position notional must equal (sigma_target_daily / sqrt(N)) / sigma * equity."""
    cfg = RiskConfig(vol_target_annual=0.12, vol_floor=0.005, min_confidence=0.1,
                     max_open_positions=20)
    agent = RiskManagementAgent(cfg, initial_equity=100_000.0)
    prices, features = _market({"X": {"close": 100.0, "atr": 4.0}})  # sigma=0.04
    cands = _candidates({"X": (1, 0.1)})   # conf == min_confidence -> conf_scalar = 0.7
    qty = agent._size_positions(cands, prices, features, 100_000.0, cfg)

    sigma = 0.04
    std_target_daily = 0.12 / np.sqrt(252)
    B = std_target_daily / np.sqrt(20)
    expected_qty = 0.7 * (B / sigma) * 100_000.0 / 100.0
    assert np.isclose(qty["X"], expected_qty, rtol=1e-6)


def test_vol_floor_prevents_blowup():
    """A near-zero-vol symbol must be floored at vol_floor, not produce an enormous qty."""
    cfg = RiskConfig(vol_target_annual=0.12, vol_floor=0.005, min_confidence=0.1,
                     max_open_positions=20)
    agent = RiskManagementAgent(cfg, initial_equity=100_000.0)
    prices, features = _market({"X": {"close": 100.0, "atr": 0.0001}})  # sigma -> floored 0.005
    cands = _candidates({"X": (1, 0.1)})
    qty = agent._size_positions(cands, prices, features, 100_000.0, cfg)

    std_target_daily = 0.12 / np.sqrt(252)
    B = std_target_daily / np.sqrt(20)
    floored = 0.7 * (B / 0.005) * 100_000.0 / 100.0   # uses the FLOOR, not 0.0001
    assert np.isfinite(qty["X"]) and np.isclose(qty["X"], floored, rtol=1e-6)


def test_vol_target_off_by_default_uses_atr_method():
    """With vol_target_annual=0 (default) sizing must use the legacy ATR method."""
    cfg = RiskConfig(min_confidence=0.1)   # vol_target_annual defaults to 0
    agent = RiskManagementAgent(cfg, initial_equity=100_000.0)
    prices, features = _market({"X": {"close": 100.0, "atr": 4.0}})
    cands = _candidates({"X": (1, 0.1)})
    qty = agent._size_positions(cands, prices, features, 100_000.0, cfg)

    # Legacy ATR method: risk_amount / (atr_mult*atr), * conf_scalar(0.7 at min conf).
    risk_amount = 100_000.0 * cfg.risk_per_trade_pct
    stop = max(cfg.atr_multiplier * 4.0, 100.0 * 0.003)
    expected = 0.7 * risk_amount / stop
    assert np.isclose(qty["X"], expected, rtol=1e-6)


# ── Cost-aware entry gate ─────────────────────────────────────────────────────

def test_cost_gate_rejects_entry_below_cost_hurdle():
    """A new entry whose expected edge (conf*atr_pct) < cost hurdle must be dropped."""
    cfg = RiskConfig(cost_aware=True, round_trip_cost_pct=0.01, cost_edge_multiple=1.0,
                     min_confidence=0.1, min_atr_pct=0.001)
    agent = RiskManagementAgent(cfg, initial_equity=100_000.0)
    # atr_pct = 0.5/100 = 0.005 ; conf 0.5 -> edge 0.0025 < hurdle 0.01 -> reject.
    orders = agent.apply_risk(_candidates({"AAA": (1, 0.5)}),
                              _state(cash=100_000.0, total_value=100_000.0),
                              _market_state({"AAA": {"close": 100.0, "atr": 0.5}}))
    assert orders == [], "weak-edge entry should be rejected by the cost gate"


def test_cost_gate_allows_entry_above_cost_hurdle():
    cfg = RiskConfig(cost_aware=True, round_trip_cost_pct=0.01, cost_edge_multiple=1.0,
                     min_confidence=0.1, min_atr_pct=0.001)
    agent = RiskManagementAgent(cfg, initial_equity=100_000.0)
    # atr_pct = 4/100 = 0.04 ; conf 0.5 -> edge 0.02 > hurdle 0.01 -> allowed.
    orders = agent.apply_risk(_candidates({"AAA": (1, 0.5)}),
                              _state(cash=100_000.0, total_value=100_000.0),
                              _market_state({"AAA": {"close": 100.0, "atr": 4.0}}))
    assert len(orders) == 1 and orders[0].direction == Direction.LONG


def test_cost_gate_never_blocks_an_exit():
    """An exit (signal opposing an existing position) must never be cost-gated."""
    cfg = RiskConfig(cost_aware=True, round_trip_cost_pct=0.01, cost_edge_multiple=1.0,
                     min_confidence=0.1, min_atr_pct=0.001)
    agent = RiskManagementAgent(cfg, initial_equity=100_000.0)
    pos = {"AAA": Position("AAA", 10.0, 100.0, 100.0)}
    orders = agent.apply_risk(_candidates({"AAA": (-1, 0.5)}),   # weak-edge exit
                              _state(cash=50_000.0, positions=pos, total_value=100_000.0),
                              _market_state({"AAA": {"close": 100.0, "atr": 0.5}}))
    assert [o.symbol for o in orders] == ["AAA"]
    assert orders[0].direction == Direction.SHORT   # selling to close the long


# ── Hysteresis (anti-churn deadband) ──────────────────────────────────────────

def test_hysteresis_blocks_entry_inside_deadband():
    """A flat-symbol entry with confidence between exit and enter bands is not taken."""
    cfg = RiskConfig(enter_confidence=0.6, exit_confidence=0.4, min_confidence=0.1)
    agent = RiskManagementAgent(cfg, initial_equity=100_000.0)
    orders = agent.apply_risk(_candidates({"AAA": (1, 0.5)}),   # 0.4 < 0.5 < 0.6
                              _state(cash=100_000.0, total_value=100_000.0),
                              _market_state({"AAA": {"close": 100.0, "atr": 2.0}}))
    assert orders == [], "entry inside the hysteresis deadband should be blocked"


def test_hysteresis_allows_strong_entry():
    cfg = RiskConfig(enter_confidence=0.6, exit_confidence=0.4, min_confidence=0.1)
    agent = RiskManagementAgent(cfg, initial_equity=100_000.0)
    orders = agent.apply_risk(_candidates({"AAA": (1, 0.7)}),   # >= enter 0.6
                              _state(cash=100_000.0, total_value=100_000.0),
                              _market_state({"AAA": {"close": 100.0, "atr": 2.0}}))
    assert len(orders) == 1 and orders[0].direction == Direction.LONG


def test_hysteresis_defaults_preserve_min_confidence_behavior():
    """With enter/exit unset they default to min_confidence -> no deadband -> a
    min_confidence-passing entry still goes through (backward compatible)."""
    cfg = RiskConfig(min_confidence=0.25)   # enter/exit default to min_confidence
    agent = RiskManagementAgent(cfg, initial_equity=100_000.0)
    orders = agent.apply_risk(_candidates({"AAA": (1, 0.30)}),
                              _state(cash=100_000.0, total_value=100_000.0),
                              _market_state({"AAA": {"close": 100.0, "atr": 2.0}}))
    assert len(orders) == 1
