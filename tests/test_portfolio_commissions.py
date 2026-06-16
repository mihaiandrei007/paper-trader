"""
Regression tests for audit H9 — consistent entry-commission handling in
realised-PnL accounting (agents/portfolio.py).

The bug: realised PnL on a plain round-trip (open then close the same
direction) OMITTED the entry commission, while a flip (long->short /
short->long) INCLUDED the opening commission via a pro-rata avg_cost embed.
That made round-trip PnL overstated relative to flips and biased win-rate high.

The fix embeds the entry commission into avg_cost on every open/add, so a
realised round-trip's PnL subtracts BOTH the (pro-rata) entry commission and
the exit commission — exactly as the flip path already did.

These tests assert the FIXED, friction-consistent behavior with precise
numbers. Equity/cash totals are unchanged by the fix (cash already captured
every commission); only the realised-vs-unrealised / per-trade attribution
moves.
"""

from __future__ import annotations

from datetime import datetime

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


# ── (a) Round-trip realised PnL includes the entry commission ─────────────────

def test_long_round_trip_realised_pnl_includes_entry_commission():
    """
    buy 10@100 comm=2, sell 10@110 comm=1.

    Gross PnL = 10 × (110 − 100) = 100.
    Realised PnL must subtract BOTH commissions: 100 − 2 (entry) − 1 (exit) = 97.
    The entry commission is NOT omitted.
    """
    pf = PortfolioAgent(initial_cash=100_000.0)
    pf.on_fill(buy("AAPL", 10, 100.0, comm=2.0))
    pf.on_fill(sell("AAPL", 10, 110.0, comm=1.0))

    state = pf.get_state()
    assert "AAPL" not in state.positions
    gross = 10 * (110.0 - 100.0)
    assert state.realised_pnl == pytest.approx(gross - 2.0 - 1.0)   # 97.0
    # Single closed trade carries the same friction-inclusive PnL.
    assert pf.closed_trades[0]["realized_pnl"] == pytest.approx(97.0)


def test_short_round_trip_realised_pnl_includes_entry_commission():
    """
    sell 10@100 comm=2 (open short), buy 10@90 comm=1 (cover).

    Gross PnL = 10 × (100 − 90) = 100.
    Realised PnL = 100 − 2 (entry) − 1 (exit) = 97.
    """
    pf = PortfolioAgent(initial_cash=100_000.0)
    pf.on_fill(sell("TSLA", 10, 100.0, comm=2.0))
    pf.on_fill(buy("TSLA", 10, 90.0, comm=1.0))

    state = pf.get_state()
    assert "TSLA" not in state.positions
    gross = 10 * (100.0 - 90.0)
    assert state.realised_pnl == pytest.approx(gross - 2.0 - 1.0)   # 97.0


def test_round_trip_cash_and_equity_unchanged_by_fix():
    """
    The fix only re-attributes realised vs unrealised PnL; cash and total
    equity totals must stay exactly what the cash settlement produces.
    buy 10@100 comm=2, sell 10@110 comm=1.
    """
    pf = PortfolioAgent(initial_cash=100_000.0)
    pf.on_fill(buy("AAPL", 10, 100.0, comm=2.0))
    pf.on_fill(sell("AAPL", 10, 110.0, comm=1.0))

    state = pf.get_state()
    # cash = 100000 − (1000 + 2) + (1100 − 1) = 100097
    assert state.cash == pytest.approx(100_000.0 - 1002.0 + 1099.0)
    assert state.total_value == pytest.approx(100_097.0)
    # Realised PnL equals the net change in equity for a fully-closed trade.
    assert state.realised_pnl == pytest.approx(state.total_value - 100_000.0)


# ── (b) Partial close books the pro-rata share of the entry commission ────────

def test_partial_close_books_pro_rata_entry_commission():
    """
    buy 10@100 comm=5 (0.5/share entry friction), then sell 4@110 comm=0.

    Pro-rata entry commission on the 4 closed shares = 4/10 × 5 = 2.
    Realised PnL = 4 × (110 − 100) − 2 (entry share) − 0 (exit) = 38.
    Remaining 6 shares keep the friction-inclusive basis (100 + 0.5 = 100.5).
    """
    pf = PortfolioAgent(initial_cash=100_000.0)
    pf.on_fill(buy("AAPL", 10, 100.0, comm=5.0))
    pf.on_fill(sell("AAPL", 4, 110.0, comm=0.0))

    state = pf.get_state()
    pos = state.positions["AAPL"]
    assert pos.quantity == pytest.approx(6.0)
    # Basis carries the entry commission so future closes stay consistent.
    assert pos.avg_cost == pytest.approx(100.5)
    gross = 4 * (110.0 - 100.0)
    entry_share = 5.0 * (4.0 / 10.0)
    assert state.realised_pnl == pytest.approx(gross - entry_share)   # 38.0


# ── (c) Round-trip and equivalent flip attribute commissions on SAME basis ────

def test_round_trip_and_flip_attribute_commission_symmetrically():
    """
    H9 core: a round-trip and an equivalent flip must charge the closing
    portion's entry commission identically — no asymmetry.

    Scenario A (round-trip): buy 10@100 comm=1, then sell 10@110 comm=1.
        Closing 10 shares carries the full entry comm (1) + exit comm (1).
        realised = 10×10 − 1 − 1 = 98.

    Scenario B (flip): buy 10@100 comm=1, then sell 20@110 comm=2.
        The closing portion is 10/20 of the 20-share sell. Its exit comm share
        is 2×(10/20)=1; the entry comm on those 10 long shares is 1.
        The booked closing trade must be 10×10 − 1 (entry) − 1 (exit) = 98 —
        IDENTICAL to the round-trip's closing attribution.
    """
    # Scenario A — round-trip.
    pf_rt = PortfolioAgent(initial_cash=100_000.0)
    pf_rt.on_fill(buy("AAPL", 10, 100.0, comm=1.0))
    pf_rt.on_fill(sell("AAPL", 10, 110.0, comm=1.0))
    rt_close = pf_rt.closed_trades[-1]["realized_pnl"]

    # Scenario B — flip (long -> short), same closing leg economics.
    pf_flip = PortfolioAgent(initial_cash=100_000.0)
    pf_flip.on_fill(buy("AAPL", 10, 100.0, comm=1.0))
    pf_flip.on_fill(sell("AAPL", 20, 110.0, comm=2.0))
    flip_close = pf_flip.closed_trades[-1]["realized_pnl"]

    assert rt_close == pytest.approx(98.0)
    assert flip_close == pytest.approx(98.0)
    # The defining symmetry: same closing-leg attribution on both paths.
    assert rt_close == pytest.approx(flip_close)
