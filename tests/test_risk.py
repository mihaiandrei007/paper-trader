"""
Unit tests for RiskManagementAgent — the gatekeeper between signals and broker.

Covers the documented filtering rules (confidence, long-only, drawdown halt,
ATR liquidity, re-entry guard), ATR position sizing with confidence scaling,
the per-symbol equity cap, portfolio-level gates (gross exposure headroom,
max open positions) and high-water-mark drawdown tracking.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytest

from agents.risk import MarketState, RiskConfig, RiskManagementAgent
from core.events import Direction, PortfolioState, Position


T0 = datetime(2024, 1, 2, 16, 0, 0)
TS = pd.Timestamp("2024-01-02")


# ── Fixture helpers ───────────────────────────────────────────────────────────

def make_state(cash: float, positions: dict | None = None) -> PortfolioState:
    positions = positions or {}
    total = cash + sum(p.market_value for p in positions.values())
    return PortfolioState(timestamp=T0, cash=cash, positions=positions,
                          realised_pnl=0.0, total_value=total)


def make_market(symbols: list[str], price: float = 100.0,
                atr: float = 2.0) -> MarketState:
    prices = pd.DataFrame({
        "open":   price,
        "high":   price * 1.01,
        "low":    price * 0.99,
        "close":  price,
        "volume": 1_000_000.0,
    }, index=list(symbols))
    features = pd.DataFrame(
        {"close": price, "rsi": 50.0, "atr": atr}, index=list(symbols)
    )
    return MarketState(timestamp=TS, prices=prices, features=features)


def make_signals(per_symbol: dict[str, tuple[int, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {"signal":     [v[0] for v in per_symbol.values()],
         "confidence": [v[1] for v in per_symbol.values()]},
        index=list(per_symbol.keys()),
    )


# ── Signal filters ────────────────────────────────────────────────────────────

def test_flat_and_low_confidence_signals_are_dropped():
    agent  = RiskManagementAgent(RiskConfig(), initial_equity=100_000.0)
    orders = agent.apply_risk(
        make_signals({"AAPL": (0, 0.9), "MSFT": (1, 0.10)}),   # flat / below 0.25
        make_state(100_000.0),
        make_market(["AAPL", "MSFT"]),
    )
    assert orders == []


def test_malformed_signals_frame_raises():
    agent = RiskManagementAgent(RiskConfig(), initial_equity=100_000.0)
    bad   = pd.DataFrame({"signal": [1]}, index=["AAPL"])      # missing confidence
    with pytest.raises(ValueError, match="confidence"):
        agent.apply_risk(bad, make_state(100_000.0), make_market(["AAPL"]))


def test_long_only_blocks_new_short_but_allows_closing_long():
    cfg = RiskConfig(long_only=True)

    # Flat book: a short signal must produce nothing.
    agent  = RiskManagementAgent(cfg, initial_equity=100_000.0)
    orders = agent.apply_risk(
        make_signals({"AAPL": (-1, 0.9)}),
        make_state(100_000.0),
        make_market(["AAPL"]),
    )
    assert orders == []

    # Existing long: the same short signal is an exit and must pass.
    agent     = RiskManagementAgent(cfg, initial_equity=100_000.0)
    positions = {"AAPL": Position("AAPL", 30.0, 90.0, 100.0)}
    orders    = agent.apply_risk(
        make_signals({"AAPL": (-1, 0.9)}),
        make_state(97_000.0, positions),     # total = 100k → no drawdown
        make_market(["AAPL"]),
    )
    assert len(orders) == 1
    assert orders[0].direction == Direction.SHORT
    assert orders[0].quantity == pytest.approx(30.0)


def test_drawdown_halt_blocks_new_longs_but_allows_exits():
    agent = RiskManagementAgent(RiskConfig(), initial_equity=100_000.0)
    # Equity dropped to 75k → 25% drawdown vs the 100k HWM → halt is active.
    positions = {"MSFT": Position("MSFT", 10.0, 100.0, 100.0)}
    orders = agent.apply_risk(
        make_signals({"AAPL": (1, 0.9), "MSFT": (-1, 0.9)}),
        make_state(74_000.0, positions),     # total = 75k
        make_market(["AAPL", "MSFT"]),
    )
    # Only the MSFT exit survives; the new AAPL long is halted.
    assert [o.symbol for o in orders] == ["MSFT"]
    assert orders[0].direction == Direction.SHORT


def test_hwm_rises_with_equity_then_halts_on_23pct_drawdown():
    agent = RiskManagementAgent(RiskConfig(), initial_equity=100_000.0)

    # Bar 1: equity ran up to 130k — HWM must follow. (Flat signal so the
    # pipeline runs but produces no orders.)
    agent.apply_risk(make_signals({"AAPL": (0, 0.0)}),
                     make_state(130_000.0), make_market(["AAPL"]))

    # Bar 2: equity back to 100k = 23% below the 130k HWM → new longs halted.
    orders = agent.apply_risk(make_signals({"AAPL": (1, 0.9)}),
                              make_state(100_000.0), make_market(["AAPL"]))
    assert orders == []


def test_atr_liquidity_filter_blocks_entries_but_not_exits():
    # ATR 0.1 on a 100 EUR stock = 0.1% < min_atr_pct (0.2%) → too quiet.
    quiet = make_market(["AAPL"], price=100.0, atr=0.1)

    agent  = RiskManagementAgent(RiskConfig(), initial_equity=100_000.0)
    orders = agent.apply_risk(make_signals({"AAPL": (1, 0.9)}),
                              make_state(100_000.0), quiet)
    assert orders == []

    # The same quiet bar must NOT trap an existing long.
    agent     = RiskManagementAgent(RiskConfig(), initial_equity=100_000.0)
    positions = {"AAPL": Position("AAPL", 10.0, 90.0, 100.0)}
    orders    = agent.apply_risk(make_signals({"AAPL": (-1, 0.9)}),
                                 make_state(99_000.0, positions), quiet)
    assert len(orders) == 1
    assert orders[0].quantity == pytest.approx(10.0)


def test_existing_long_is_not_topped_up_on_repeat_signal():
    agent     = RiskManagementAgent(RiskConfig(), initial_equity=100_000.0)
    positions = {"AAPL": Position("AAPL", 10.0, 100.0, 100.0)}
    orders    = agent.apply_risk(make_signals({"AAPL": (1, 0.9)}),
                                 make_state(99_000.0, positions),
                                 make_market(["AAPL"]))
    assert orders == []


# ── Position sizing ───────────────────────────────────────────────────────────

def test_atr_sizing_with_confidence_scaling():
    # Large per-symbol cap so the raw ATR formula is observable.
    cfg = RiskConfig(max_position_pct=0.50)

    # qty = (equity × 1%) / (2 × ATR) = 1000 / 4 = 250, then conf-scaled.
    # At conf = min_confidence (0.25) the scalar is exactly 0.7 → 175.
    agent  = RiskManagementAgent(cfg, initial_equity=100_000.0)
    orders = agent.apply_risk(make_signals({"AAPL": (1, 0.25)}),
                              make_state(100_000.0),
                              make_market(["AAPL"], price=100.0, atr=2.0))
    assert len(orders) == 1
    assert orders[0].direction == Direction.LONG
    assert orders[0].quantity == pytest.approx(175.0)

    # At full confidence the scalar caps at 1.4 → 350.
    agent  = RiskManagementAgent(cfg, initial_equity=100_000.0)
    orders = agent.apply_risk(make_signals({"AAPL": (1, 1.0)}),
                              make_state(100_000.0),
                              make_market(["AAPL"], price=100.0, atr=2.0))
    assert orders[0].quantity == pytest.approx(350.0)


def test_per_symbol_equity_cap_clips_quantity():
    # Default cap: 5% of 100k = 5 000 EUR → 50 shares at 100 EUR.
    agent  = RiskManagementAgent(RiskConfig(), initial_equity=100_000.0)
    orders = agent.apply_risk(make_signals({"AAPL": (1, 0.9)}),
                              make_state(100_000.0),
                              make_market(["AAPL"], price=100.0, atr=2.0))
    assert len(orders) == 1
    assert orders[0].quantity == pytest.approx(50.0)


def test_new_short_entry_is_sized_like_a_long():
    agent  = RiskManagementAgent(RiskConfig(), initial_equity=100_000.0)
    orders = agent.apply_risk(make_signals({"AAPL": (-1, 0.9)}),
                              make_state(100_000.0),
                              make_market(["AAPL"], price=100.0, atr=2.0))
    assert len(orders) == 1
    assert orders[0].direction == Direction.SHORT
    assert orders[0].quantity == pytest.approx(50.0)   # same 5% cap


# ── Portfolio-level gates ─────────────────────────────────────────────────────

def test_max_open_positions_blocks_new_entries():
    cfg       = RiskConfig(max_open_positions=1)
    agent     = RiskManagementAgent(cfg, initial_equity=100_000.0)
    positions = {"MSFT": Position("MSFT", 10.0, 100.0, 100.0)}
    orders    = agent.apply_risk(make_signals({"AAPL": (1, 0.9)}),
                                 make_state(99_000.0, positions),
                                 make_market(["AAPL", "MSFT"]))
    assert orders == []


def test_gross_exposure_headroom_trims_entry():
    # Book is already 94% gross; only 1 000 EUR of the 95% budget remains,
    # so the new entry is trimmed to 10 shares at 100 EUR.
    cfg       = RiskConfig(max_position_pct=0.50)
    agent     = RiskManagementAgent(cfg, initial_equity=100_000.0)
    positions = {"MSFT": Position("MSFT", 940.0, 100.0, 100.0)}   # 94 000 EUR
    orders    = agent.apply_risk(make_signals({"AAPL": (1, 0.25)}),
                                 make_state(6_000.0, positions),
                                 make_market(["AAPL", "MSFT"]))
    assert len(orders) == 1
    assert orders[0].symbol == "AAPL"
    assert orders[0].quantity == pytest.approx(10.0)


def test_exits_are_processed_before_entries():
    # One exit and one entry in the same bar: the exit must come first so the
    # freed exposure is available to the entry.
    agent     = RiskManagementAgent(RiskConfig(), initial_equity=100_000.0)
    positions = {"MSFT": Position("MSFT", 10.0, 100.0, 100.0)}
    orders    = agent.apply_risk(
        make_signals({"AAPL": (1, 0.9), "MSFT": (-1, 0.9)}),
        make_state(99_000.0, positions),
        make_market(["AAPL", "MSFT"]),
    )
    assert [o.symbol for o in orders] == ["MSFT", "AAPL"]
    assert orders[0].direction == Direction.SHORT   # exit first
    assert orders[1].direction == Direction.LONG    # entry second


# ── ATR stop-loss ─────────────────────────────────────────────────────────────

def no_signals() -> pd.DataFrame:
    return pd.DataFrame({"signal": pd.Series(dtype=int),
                         "confidence": pd.Series(dtype=float)})


def test_stop_loss_disabled_by_default():
    # Backward compatibility: default config (stop_loss_atr_mult=0) must not
    # emit exits even when a position is deep underwater.
    agent     = RiskManagementAgent(RiskConfig(), initial_equity=100_000.0)
    positions = {"AAPL": Position("AAPL", 10.0, 100.0, 80.0)}
    orders    = agent.apply_risk(no_signals(),
                                 make_state(99_200.0, positions),
                                 make_market(["AAPL"], price=80.0, atr=2.0))
    assert orders == []


def test_static_stop_exits_below_entry_minus_atr():
    cfg       = RiskConfig(stop_loss_atr_mult=2.0, trailing_stop=False)
    agent     = RiskManagementAgent(cfg, initial_equity=100_000.0)
    positions = {"AAPL": Position("AAPL", 10.0, 100.0, 95.0)}
    # Stop level = entry 100 − 2×ATR(2) = 96; close 95 breaches it.
    orders    = agent.apply_risk(no_signals(),
                                 make_state(99_050.0, positions),
                                 make_market(["AAPL"], price=95.0, atr=2.0))
    assert len(orders) == 1
    assert orders[0].symbol == "AAPL"
    assert orders[0].direction == Direction.SHORT
    assert orders[0].quantity == pytest.approx(10.0)


def test_trailing_stop_follows_the_peak():
    cfg       = RiskConfig(stop_loss_atr_mult=2.0, trailing_stop=True)
    agent     = RiskManagementAgent(cfg, initial_equity=100_000.0)
    positions = {"AAPL": Position("AAPL", 10.0, 100.0, 120.0)}

    # Bar 1: close 120 → anchor rides up to 120; stop=116; no breach.
    orders = agent.apply_risk(no_signals(),
                              make_state(98_800.0, positions),
                              make_market(["AAPL"], price=120.0, atr=2.0))
    assert orders == []

    # Bar 2: close 115 < 120 − 4 → trailing stop fires.
    positions = {"AAPL": Position("AAPL", 10.0, 100.0, 115.0)}
    orders = agent.apply_risk(no_signals(),
                              make_state(98_850.0, positions),
                              make_market(["AAPL"], price=115.0, atr=2.0))
    assert len(orders) == 1
    assert orders[0].direction == Direction.SHORT
    assert orders[0].quantity == pytest.approx(10.0)


def test_stopped_symbol_is_not_reentered_same_bar():
    cfg       = RiskConfig(stop_loss_atr_mult=2.0, trailing_stop=False)
    agent     = RiskManagementAgent(cfg, initial_equity=100_000.0)
    positions = {"AAPL": Position("AAPL", 10.0, 100.0, 95.0)}
    # Stop breached AND a fresh high-confidence long signal arrives — only the
    # exit may go through; re-entry on the stop bar is suppressed.
    orders = agent.apply_risk(make_signals({"AAPL": (1, 0.9)}),
                              make_state(99_050.0, positions),
                              make_market(["AAPL"], price=95.0, atr=2.0))
    assert len(orders) == 1
    assert orders[0].direction == Direction.SHORT
    assert orders[0].quantity == pytest.approx(10.0)


def test_short_position_trailing_stop_covers():
    cfg   = RiskConfig(stop_loss_atr_mult=2.0, trailing_stop=True)
    agent = RiskManagementAgent(cfg, initial_equity=100_000.0)

    # Bar 1: short from 100, close 90 → anchor trails down to 90; stop=94.
    positions = {"TSLA": Position("TSLA", -10.0, 100.0, 90.0)}
    orders = agent.apply_risk(no_signals(),
                              make_state(100_900.0, positions),
                              make_market(["TSLA"], price=90.0, atr=2.0))
    assert orders == []

    # Bar 2: close 95 > 90 + 4 → cover.
    positions = {"TSLA": Position("TSLA", -10.0, 100.0, 95.0)}
    orders = agent.apply_risk(no_signals(),
                              make_state(100_850.0, positions),
                              make_market(["TSLA"], price=95.0, atr=2.0))
    assert len(orders) == 1
    assert orders[0].direction == Direction.LONG
    assert orders[0].quantity == pytest.approx(10.0)


def test_stop_config_loads_from_yaml(tmp_path):
    yaml_text = (
        "stops:\n"
        "  atr_mult: 3.0\n"
        "  trailing: false\n"
    )
    path = tmp_path / "risk.yaml"
    path.write_text(yaml_text)
    cfg = RiskConfig.from_yaml(path)
    assert cfg.stop_loss_atr_mult == pytest.approx(3.0)
    assert cfg.trailing_stop is False
    # Untouched sections keep their defaults
    assert cfg.max_position_pct == pytest.approx(0.05)
