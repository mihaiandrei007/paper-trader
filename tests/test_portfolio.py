"""
Unit tests for PortfolioAgent — double-entry position accounting.

Covers all eight position transitions documented in agents/portfolio.py:

    flat  → long        flat  → short
    long  → longer      short → shorter
    long  → flat        short → flat
    long  → short flip  short → long flip

plus pro-rata commission allocation on flips, malformed-fill rejection,
bar repricing, equity-curve logging and snapshot immutability.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytest

from agents.portfolio import PortfolioAgent
from core.events import Direction, FillEvent


T0 = datetime(2024, 1, 2, 16, 0, 0)


def buy(symbol: str, qty: float, price: float, comm: float = 0.0,
        ts: datetime = T0) -> FillEvent:
    return FillEvent(timestamp=ts, symbol=symbol, direction=Direction.LONG,
                     quantity=qty, fill_price=price, commission=comm)


def sell(symbol: str, qty: float, price: float, comm: float = 0.0,
         ts: datetime = T0) -> FillEvent:
    return FillEvent(timestamp=ts, symbol=symbol, direction=Direction.SHORT,
                     quantity=qty, fill_price=price, commission=comm)


# ── Long side ─────────────────────────────────────────────────────────────────

def test_flat_to_long():
    pf = PortfolioAgent(initial_cash=100_000.0)
    pf.on_fill(buy("AAPL", 10, 100.0, comm=1.0))

    state = pf.get_state()
    assert state.cash == pytest.approx(100_000.0 - 10 * 100.0 - 1.0)
    pos = state.positions["AAPL"]
    assert pos.quantity == pytest.approx(10.0)
    # H9: entry commission is embedded in the cost basis (100 + 1.0/10),
    # consistent with the flip path. The fill price (100) still drives market value.
    assert pos.avg_cost == pytest.approx(100.1)
    # Commission is the only value lost at this point
    assert state.total_value == pytest.approx(100_000.0 - 1.0)
    assert state.realised_pnl == pytest.approx(0.0)


def test_long_to_longer_weighted_average():
    pf = PortfolioAgent(initial_cash=100_000.0)
    pf.on_fill(buy("AAPL", 10, 100.0))
    pf.on_fill(buy("AAPL", 10, 120.0))

    pos = pf.get_state().positions["AAPL"]
    assert pos.quantity == pytest.approx(20.0)
    assert pos.avg_cost == pytest.approx(110.0)   # (10×100 + 10×120) / 20


def test_partial_close_books_pnl_and_keeps_avg_cost():
    pf = PortfolioAgent(initial_cash=100_000.0)
    pf.on_fill(buy("AAPL", 10, 100.0))
    pf.on_fill(sell("AAPL", 4, 110.0))

    state = pf.get_state()
    pos = state.positions["AAPL"]
    assert pos.quantity == pytest.approx(6.0)
    assert pos.avg_cost == pytest.approx(100.0)          # unchanged on partial close
    assert state.realised_pnl == pytest.approx(4 * 10.0)  # 4 shares × 10 EUR


def test_long_to_flat_with_commissions():
    pf = PortfolioAgent(initial_cash=100_000.0)
    pf.on_fill(buy("AAPL", 10, 100.0, comm=1.0))
    pf.on_fill(sell("AAPL", 10, 110.0, comm=1.0))

    state = pf.get_state()
    assert "AAPL" not in state.positions
    # H9: realised PnL subtracts BOTH commissions (entry is in the cost basis,
    # exit on the close): 10 × (110 − 100) − entry(1) − exit(1) = 98.
    assert state.realised_pnl == pytest.approx(10 * 10.0 - 1.0 - 1.0)
    assert state.cash == pytest.approx(100_000.0 - 1001.0 + 1099.0)
    assert len(pf.closed_trades) == 1


def test_long_to_short_flip_allocates_commission_pro_rata():
    pf = PortfolioAgent(initial_cash=100_000.0)
    pf.on_fill(buy("AAPL", 10, 100.0))
    # Sell 25: closes the 10-share long, opens a 15-share short. comm=2.5
    pf.on_fill(sell("AAPL", 25, 110.0, comm=2.5))

    state = pf.get_state()
    pos = state.positions["AAPL"]
    assert pos.quantity == pytest.approx(-15.0)
    # Closing portion gets 10/25 of the commission: pnl = 10×10 − 1.0
    assert state.realised_pnl == pytest.approx(99.0)
    # Opening portion (1.5 EUR over 15 shares) is embedded in the short entry:
    # avg_cost = 110 − 0.1
    assert pos.avg_cost == pytest.approx(109.9)


# ── Short side ────────────────────────────────────────────────────────────────

def test_flat_to_short_and_cover_to_flat():
    pf = PortfolioAgent(initial_cash=100_000.0)
    pf.on_fill(sell("TSLA", 10, 100.0, comm=1.0))   # open short

    state = pf.get_state()
    pos = state.positions["TSLA"]
    assert pos.quantity == pytest.approx(-10.0)
    # H9: short entry commission lowers the effective basis (100 − 1.0/10).
    assert pos.avg_cost == pytest.approx(99.9)
    assert state.cash == pytest.approx(100_000.0 + 999.0)

    pf.on_fill(buy("TSLA", 10, 90.0, comm=1.0))     # cover at a profit

    state = pf.get_state()
    assert "TSLA" not in state.positions
    # H9: friction-inclusive — gross 10×(100−90) minus entry(1) minus exit(1) = 98.
    assert state.realised_pnl == pytest.approx(10 * (100.0 - 90.0) - 1.0 - 1.0)
    assert state.cash == pytest.approx(100_000.0 + 999.0 - 901.0)


def test_short_to_shorter_weighted_average():
    pf = PortfolioAgent(initial_cash=100_000.0)
    pf.on_fill(sell("TSLA", 10, 100.0))
    pf.on_fill(sell("TSLA", 10, 120.0))

    pos = pf.get_state().positions["TSLA"]
    assert pos.quantity == pytest.approx(-20.0)
    assert pos.avg_cost == pytest.approx(110.0)


def test_short_to_long_flip_allocates_commission_pro_rata():
    pf = PortfolioAgent(initial_cash=100_000.0)
    pf.on_fill(sell("TSLA", 10, 100.0))
    # Buy 25: covers the 10-share short, opens a 15-share long. comm=2.5
    pf.on_fill(buy("TSLA", 25, 90.0, comm=2.5))

    state = pf.get_state()
    pos = state.positions["TSLA"]
    assert pos.quantity == pytest.approx(15.0)
    # Cover pnl = 10 × (100 − 90) − 1.0 (pro-rata commission)
    assert state.realised_pnl == pytest.approx(99.0)
    # Opening commission embedded: avg_cost = 90 + 1.5/15
    assert pos.avg_cost == pytest.approx(90.1)


# ── Malformed fills ───────────────────────────────────────────────────────────

def test_zero_quantity_fill_is_ignored():
    pf = PortfolioAgent(initial_cash=100_000.0)
    pf.on_fill(buy("AAPL", 0.0, 100.0, comm=1.0))

    state = pf.get_state()
    assert state.cash == pytest.approx(100_000.0)
    assert state.positions == {}


def test_nan_price_fill_is_ignored():
    pf = PortfolioAgent(initial_cash=100_000.0)
    pf.on_fill(buy("AAPL", 10.0, float("nan"), comm=1.0))

    state = pf.get_state()
    assert state.cash == pytest.approx(100_000.0)
    assert state.positions == {}


# ── Repricing & reporting ─────────────────────────────────────────────────────

def test_on_market_reprices_positions_and_logs_equity():
    pf = PortfolioAgent(initial_cash=100_000.0)
    pf.on_fill(buy("AAPL", 10, 100.0))

    bar = pd.DataFrame({"close": {"AAPL": 110.0}})
    pf.on_market(pd.Timestamp("2024-01-03"), bar)

    state = pf.get_state()
    assert state.positions["AAPL"].current_price == pytest.approx(110.0)
    assert state.total_value == pytest.approx(99_000.0 + 10 * 110.0)
    assert len(pf.equity_curve) == 1
    assert pf.equity_curve.iloc[0] == pytest.approx(100_100.0)


def test_get_state_returns_immutable_snapshot():
    pf = PortfolioAgent(initial_cash=100_000.0)
    pf.on_fill(buy("AAPL", 10, 100.0))

    snapshot = pf.get_state()
    snapshot.positions["AAPL"].quantity = 999.0   # tamper with the copy

    assert pf.get_state().positions["AAPL"].quantity == pytest.approx(10.0)


def test_realised_pnl_accumulates_across_trades():
    pf = PortfolioAgent(initial_cash=100_000.0)
    pf.on_fill(buy("AAPL", 10, 100.0))
    pf.on_fill(sell("AAPL", 10, 110.0))    # +100
    pf.on_fill(buy("MSFT", 5, 200.0))
    pf.on_fill(sell("MSFT", 5, 190.0))     # −50

    state = pf.get_state()
    assert state.realised_pnl == pytest.approx(100.0 - 50.0)
    assert len(pf.closed_trades) == 2
