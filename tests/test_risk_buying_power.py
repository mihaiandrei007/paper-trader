"""
Regression tests for audit finding H8 (agents/risk.py).

Three defects this file pins down:

  (1) Position sizing ignored available cash / buying power. A high-confidence
      long could be sized as if the account had unlimited cash, "buying" more
      than the cash on hand. The fix clips new-long quantity to what cash can
      actually afford.

  (2) Short-sale proceeds inflated buying power. PortfolioAgent credits short
      proceeds straight into cash (portfolio.py:178), so an open short made the
      reported cash larger than the spendable cash for new longs. The risk layer
      must NOT treat that short-credited cash as free buying power for a
      subsequent long — an open short reduces (or at least does not inflate)
      long buying power.

  (3) The drawdown breaker:
        - halts NEW entries in BOTH directions past the threshold (the old code
          only halted new longs, leaving shorts unrestricted in a short book),
        - still allows EXITS while halted,
        - RE-ARMS once equity recovers above the threshold (it must not latch
          into a permanent halt).

These are written to fail against the pre-fix behavior and pass after the fix.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytest

from agents.risk import MarketState, RiskConfig, RiskManagementAgent
from core.events import Direction, PortfolioState, Position


T0 = datetime(2024, 1, 2, 16, 0, 0)
TS = pd.Timestamp("2024-01-02")


# ── Fixture helpers (mirror tests/test_risk.py) ───────────────────────────────

def make_state(cash: float, positions: dict | None = None,
               total_value: float | None = None) -> PortfolioState:
    positions = positions or {}
    total = (cash + sum(p.market_value for p in positions.values())
             if total_value is None else total_value)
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


# ── Defect (1): sizing must respect available cash / buying power ─────────────

def test_high_confidence_long_is_clipped_to_affordable_cash():
    """With only 1 000 EUR cash, a max-confidence long at 100 EUR/share can buy
    at most ~10 shares — NOT the unconstrained ATR/cap-based size."""
    # Large per-symbol + gross caps so cash is the ONLY binding constraint.
    cfg   = RiskConfig(max_position_pct=0.95, max_gross_exposure_pct=0.95)
    agent = RiskManagementAgent(cfg, initial_equity=100_000.0)

    # Equity is high (100k of mostly-illiquid value) but spendable cash is tiny.
    orders = agent.apply_risk(
        make_signals({"AAPL": (1, 1.0)}),
        make_state(cash=1_000.0, total_value=100_000.0),
        make_market(["AAPL"], price=100.0, atr=2.0),
    )
    assert len(orders) == 1
    assert orders[0].direction == Direction.LONG
    # 1 000 cash / 100 price = 10 shares max. Pre-fix this came back as the
    # equity-based size (hundreds of shares).
    assert float(orders[0].quantity) <= 10.0 + 1e-6
    assert orders[0].quantity > 0


def test_long_cost_never_exceeds_available_cash():
    """The sized long must cost no more than the cash on hand."""
    cfg   = RiskConfig(max_position_pct=0.95, max_gross_exposure_pct=0.95)
    agent = RiskManagementAgent(cfg, initial_equity=100_000.0)
    cash  = 2_500.0
    price = 50.0
    orders = agent.apply_risk(
        make_signals({"MSFT": (1, 0.9)}),
        make_state(cash=cash, total_value=100_000.0),
        make_market(["MSFT"], price=price, atr=1.0),
    )
    assert len(orders) == 1
    assert orders[0].quantity * price <= cash + 1e-6


# ── Defect (2): an open short must not inflate buying power for a long ────────

def test_open_short_does_not_inflate_buying_power_for_a_long():
    """A short position credits proceeds into cash (portfolio.py:178). That
    short-credited cash must NOT be treated as free buying power for a new long:
    the long is clipped to the cash that EXCLUDES short-sale credits."""
    cfg   = RiskConfig(max_position_pct=0.95, max_gross_exposure_pct=2.0)
    agent = RiskManagementAgent(cfg, initial_equity=100_000.0)

    # Book: short 100 sh @ 100 → short notional 10 000. PortfolioAgent has
    # credited +10 000 of proceeds, so reported cash is inflated to 11 000 even
    # though the real long-spendable cash is only 1 000.
    short_pos = {"TSLA": Position("TSLA", -100.0, 100.0, 100.0)}  # mv = -10 000
    # total_value = cash 11 000 + (-10 000) = 1 000 equity contribution from the
    # short pair, but keep equity comfortably positive so drawdown is inactive.
    state = make_state(cash=11_000.0, positions=short_pos, total_value=100_000.0)

    orders = agent.apply_risk(
        make_signals({"AAPL": (1, 1.0)}),
        state,
        make_market(["AAPL", "TSLA"], price=100.0, atr=2.0),
    )
    aapl = [o for o in orders if o.symbol == "AAPL"]
    assert len(aapl) == 1
    # Real long buying power excludes the 10 000 short credit → ~1 000 cash →
    # ~10 shares. Pre-fix (cash-blind) this was the full equity-based size;
    # a naive "use cash" fix would wrongly allow 110 shares from the inflated
    # 11 000. Both are rejected by this bound.
    assert float(aapl[0].quantity) <= 10.0 + 1e-6
    assert aapl[0].quantity > 0


# ── Defect (3): drawdown breaker halts both directions, allows exits, re-arms ─

def test_drawdown_halt_blocks_new_short_entries_too():
    """In a short-enabled book the halt must block NEW shorts as well as new
    longs — the old code left shorts unrestricted."""
    agent = RiskManagementAgent(RiskConfig(), initial_equity=100_000.0)
    # Equity at 75k = 25% drawdown vs the 100k HWM → halt active.
    orders = agent.apply_risk(
        make_signals({"AAPL": (-1, 0.9)}),     # brand-new short, no position
        make_state(cash=75_000.0, total_value=75_000.0),
        make_market(["AAPL"], price=100.0, atr=2.0),
    )
    assert orders == []


def test_drawdown_halt_still_allows_exits():
    """Even while halted, an exit of an existing position must go through."""
    agent     = RiskManagementAgent(RiskConfig(), initial_equity=100_000.0)
    positions = {"MSFT": Position("MSFT", 10.0, 100.0, 100.0)}
    orders = agent.apply_risk(
        make_signals({"MSFT": (-1, 0.9)}),          # exit the long
        make_state(cash=74_000.0, positions=positions, total_value=75_000.0),
        make_market(["MSFT"], price=100.0, atr=2.0),
    )
    assert [o.symbol for o in orders] == ["MSFT"]
    assert orders[0].direction == Direction.SHORT   # selling to close the long


def test_drawdown_breaker_rearms_after_equity_recovers():
    """The breaker must NOT latch: once equity recovers above the threshold,
    new entries are allowed again — even after equity dipped below the HWM
    floor (50% of initial)."""
    agent = RiskManagementAgent(RiskConfig(), initial_equity=100_000.0)

    # Bar 1: deep drawdown well BELOW the 50% HWM floor (equity 40k). New longs
    # must be halted here.
    halted = agent.apply_risk(
        make_signals({"AAPL": (1, 0.9)}),
        make_state(cash=40_000.0, total_value=40_000.0),
        make_market(["AAPL"], price=100.0, atr=2.0),
    )
    assert halted == []   # halt is active at a 60% drawdown

    # Bar 2: equity fully recovers to 100k. The breaker must re-arm and allow a
    # new long again — it must not stay latched because the HWM got pinned at
    # the floor.
    recovered = agent.apply_risk(
        make_signals({"AAPL": (1, 0.9)}),
        make_state(cash=100_000.0, total_value=100_000.0),
        make_market(["AAPL"], price=100.0, atr=2.0),
    )
    assert len(recovered) == 1
    assert recovered[0].direction == Direction.LONG
    assert recovered[0].quantity > 0
