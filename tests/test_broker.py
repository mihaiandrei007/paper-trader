"""
Tests for agents/broker.py — Stage 2 execution realism.

Covers:
  - FixedBpsSlippage    (backward compat)
  - VolumeProportionalSlippage
  - AlmgrenChrissSlippage (sqrt-law correctness, zero-participation, caps)
  - AsymmetricSlippage   (all 4 direction×trend cases, zero-base robustness,
                          anti-double-wrap)
  - CombinedFeeModel    (tiered logic, regulatory cap, minimum floor)
  - ExecutionAgent      (OHLC clipping, partial fills, NaN-safe skips)
  - make_realistic_retail_exec preset
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

import pandas as pd
import pytest

from agents.broker import (
    AlmgrenChrissSlippage,
    AsymmetricSlippage,
    CombinedFeeModel,
    ExecutionAgent,
    FixedBpsSlippage,
    FlatFeeModel,
    PercentageFeeModel,
    PerShareFeeModel,
    VolumeProportionalSlippage,
    make_realistic_retail_exec,
)
from core.events import Direction, OrderEvent, OrderType


# ── helpers ───────────────────────────────────────────────────────────────────

def _bar(open_=100.0, high=100.5, low=99.5, close=100.0, volume=10_000, volatility=0.02):
    return pd.Series(
        {"open": open_, "high": high, "low": low, "close": close,
         "volume": volume, "volatility": volatility}
    )


def _prices_df(bar: pd.Series, symbol: str = "ABC") -> pd.DataFrame:
    df = pd.DataFrame(columns=bar.index.tolist(), index=[symbol])
    df.loc[symbol] = bar
    return df


def _order(symbol="ABC", qty=10, direction=Direction.LONG) -> OrderEvent:
    return OrderEvent(
        timestamp=datetime.now(timezone.utc),
        symbol=symbol, order_type=OrderType.MARKET,
        direction=direction, quantity=qty,
    )


# ── FixedBpsSlippage ──────────────────────────────────────────────────────────

def test_fixed_bps_buy_pays_more():
    s = FixedBpsSlippage(bps=10)
    fp = s.apply(100.0, Direction.LONG, 10, _bar())
    assert fp == pytest.approx(100.10, abs=1e-6)


def test_fixed_bps_sell_gets_less():
    s = FixedBpsSlippage(bps=10)
    fp = s.apply(100.0, Direction.SHORT, 10, _bar())
    assert fp == pytest.approx(99.90, abs=1e-6)


# ── AlmgrenChrissSlippage ─────────────────────────────────────────────────────

def test_ac_sqrt_law_scaling():
    """4x participation → 2x impact (sqrt law)."""
    ac = AlmgrenChrissSlippage(eta=0.1, max_bps=1000)
    bar = _bar(volume=1000)
    p1 = ac.apply(100.0, Direction.LONG,  10, bar)  # 1% participation
    p4 = ac.apply(100.0, Direction.LONG,  40, bar)  # 4% participation
    impact1 = (p1 - 100.0) / 100.0 * 10_000
    impact4 = (p4 - 100.0) / 100.0 * 10_000
    assert impact4 / impact1 == pytest.approx(2.0, rel=0.05)


def test_ac_zero_participation_zero_impact():
    """Dust orders produce ZERO impact (sqrt-law purity, no min_bps floor)."""
    ac = AlmgrenChrissSlippage(eta=0.1, min_bps=1.0, max_bps=100)
    bar = _bar(volume=1_000_000)
    fp = ac.apply(100.0, Direction.LONG, 0.0, bar)   # 0 qty
    assert fp == pytest.approx(100.0, abs=1e-9)


def test_ac_max_bps_cap():
    """Huge participation is clamped below max_bps."""
    ac = AlmgrenChrissSlippage(eta=10.0, max_bps=50, fallback_sigma=0.5)  # crazy settings
    bar = _bar(volume=100)
    fp = ac.apply(100.0, Direction.LONG, 10_000, bar)
    impact_bps = (fp - 100.0) / 100.0 * 10_000
    assert impact_bps <= 50.0 + 1e-6


def test_ac_nan_volatility_falls_back():
    ac = AlmgrenChrissSlippage(eta=0.1, fallback_sigma=0.02, max_bps=100)
    bar = _bar(volume=1000, volatility=float("nan"))
    fp = ac.apply(100.0, Direction.LONG, 10, bar)   # should use 0.02
    expected = 0.1 * 200 * math.sqrt(0.01)   # 2 bps
    assert (fp - 100.0) / 100.0 * 10_000 == pytest.approx(expected, rel=0.05)


# ── AsymmetricSlippage ────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "trend,direction,expect_more",
    [
        ( 0.015, Direction.LONG,  True),   # buy gap-up   → chase
        ( 0.015, Direction.SHORT, False),  # sell gap-up  → favorable
        (-0.015, Direction.LONG,  False),  # buy gap-down → favorable
        (-0.015, Direction.SHORT, True),   # sell gap-down→ chase
    ],
)
def test_asymmetric_all_four_cases(trend, direction, expect_more):
    """Each (direction, trend) combo scales slippage in the correct direction.

    H2 fix: directional pressure is the OPENING GAP (open vs prev_close), which
    is knowable at the fill instant — NOT the fill bar's own (close-open) move,
    which is future info at the open. `trend` is therefore expressed as a
    prev_close→open gap; the fill bar's own close is left at the open to prove
    it is never read.
    """
    base = FixedBpsSlippage(bps=10)
    asym = AsymmetricSlippage(base, asymmetry_ratio=1.25)
    prev_close = 100.0 / (1.0 + trend)   # open=100 gaps by `trend` from prev_close
    bar = _bar(open_=100.0, close=100.0, high=100.5, low=99.5)
    bar["prev_close"] = prev_close
    fp_base = base.apply(100.0, direction, 10, bar)
    fp_asym = asym.apply(100.0, direction, 10, bar)

    sign = 1 if direction == Direction.LONG else -1
    # "more" means further in the direction the buyer/seller already pays
    if sign > 0:
        more = fp_asym > fp_base
    else:
        more = fp_asym < fp_base
    assert more == expect_more


def test_asymmetric_flat_bar_passthrough():
    """Flat bar (|trend| < threshold) → no asymmetry applied."""
    base = FixedBpsSlippage(bps=10)
    asym = AsymmetricSlippage(base, asymmetry_ratio=1.25, trend_threshold=0.001)
    flat = _bar(open_=100.0, close=100.0001)  # +0.0001% trend, below threshold
    fp_base = base.apply(100.0, Direction.LONG, 10, flat)
    fp_asym = asym.apply(100.0, Direction.LONG, 10, flat)
    assert fp_asym == pytest.approx(fp_base, abs=1e-9)


def test_asymmetric_signal_survives_zero_base_slip():
    """When base_slip is zero, additive bias still produces a directional signal
    in against-trend cases. With-trend cases are realistic no-ops (no free money).
    """
    class ZeroSlip(FixedBpsSlippage):
        def __init__(self): super().__init__(bps=0)
    base = ZeroSlip()
    asym = AsymmetricSlippage(base, asymmetry_ratio=1.25)

    # Gap-up (+1%): buy is against-pressure (chase), sell is with-pressure.
    # Pressure is the OPENING GAP (prev_close→open), not the fill bar's close.
    rising  = _bar(open_=100.0, close=100.0, high=101.5, low=99.5)
    rising["prev_close"] = 100.0 / 1.01   # open=100 is ~+1% above prev_close
    fp_buy  = asym.apply(100.0, Direction.LONG,  10, rising)
    fp_sell = asym.apply(100.0, Direction.SHORT, 10, rising)
    assert fp_buy  > 100.0       # buy gap-up: chase cost, fill above ref
    assert fp_sell == pytest.approx(100.0, abs=1e-9)   # sell gap-up: best-case, at ref

    # Gap-down (-1%): buy is with-pressure (favorable), sell is against-pressure.
    falling  = _bar(open_=100.0, close=100.0, high=100.5, low=98.5)
    falling["prev_close"] = 100.0 / 0.99   # open=100 is ~-1% below prev_close
    fp_buy2  = asym.apply(100.0, Direction.LONG,  10, falling)
    fp_sell2 = asym.apply(100.0, Direction.SHORT, 10, falling)
    assert fp_buy2  == pytest.approx(100.0, abs=1e-9)   # buy gap-down: best-case, at ref
    assert fp_sell2 < 100.0      # sell gap-down: chase cost, fill below ref


def test_asymmetric_rejects_ratio_below_one():
    with pytest.raises(ValueError):
        AsymmetricSlippage(FixedBpsSlippage(5), asymmetry_ratio=0.9)


def test_asymmetric_rejects_double_wrap():
    """Anti-footgun: cannot wrap AsymmetricSlippage in another AsymmetricSlippage."""
    inner = AsymmetricSlippage(FixedBpsSlippage(5))
    with pytest.raises(ValueError):
        AsymmetricSlippage(inner, asymmetry_ratio=1.5)


# ── CombinedFeeModel ──────────────────────────────────────────────────────────

def test_combined_fee_min_floor_applied():
    fee = CombinedFeeModel(per_share=0.001, flat_min=1.0, pct_bps=0.0, max_pct=0.1)
    # 10 shares * 0.001 = 0.01, floor = 1.0, cap = 0.1 * notional
    # Notional large enough that cap doesn't bind
    assert fee.compute(100_000, 10) == pytest.approx(1.0, abs=1e-9)


def test_combined_fee_per_share_scales():
    fee = CombinedFeeModel(per_share=0.002, flat_min=0.0, pct_bps=0.0, max_pct=0.1)
    assert fee.compute(10_000, 1000) == pytest.approx(2.0, abs=1e-9)


def test_combined_fee_cap_protects_small_orders():
    """Regulatory cap prevents min floor from dominating microscopic trades."""
    fee = CombinedFeeModel(per_share=0.002, flat_min=1.0, pct_bps=0.0, max_pct=0.01)
    # notional 50, cap = 0.5, min_floor = 1.0 → capped at 0.5
    assert fee.compute(50, 1) == pytest.approx(0.5, abs=1e-9)


def test_combined_fee_zero_params_means_free():
    fee = CombinedFeeModel(per_share=0.0, flat_min=0.0, pct_bps=0.0)
    assert fee.compute(10_000, 100) == 0.0


def test_fee_backward_compat_no_quantity():
    """Old callers that omit quantity still work."""
    flat = FlatFeeModel(2.0)
    pct  = PercentageFeeModel(bps=10)
    assert flat.compute(10_000) == 2.0
    assert pct.compute(10_000)  == pytest.approx(10.0)  # 10 bps of 10_000 = 10


# ── ExecutionAgent ────────────────────────────────────────────────────────────

def test_ohlc_clip_blocks_impossible_fills():
    """Absurd slippage is clipped to bar.high for buys / bar.low for sells."""
    agent = ExecutionAgent(FixedBpsSlippage(bps=500), FlatFeeModel(0.0))  # 5% slippage
    narrow = _bar(open_=100.0, high=100.5, low=99.5)
    df     = _prices_df(narrow)
    fills  = agent.simulate_execution([_order(direction=Direction.LONG)], df)
    assert len(fills) == 1
    assert fills[0].fill_price == pytest.approx(100.5)

    fills_s = agent.simulate_execution([_order(direction=Direction.SHORT)], df)
    assert fills_s[0].fill_price == pytest.approx(99.5)


def test_exec_skips_nan_open():
    agent = ExecutionAgent(FixedBpsSlippage(5), FlatFeeModel(1))
    bad   = _bar(open_=float("nan"))
    df    = _prices_df(bad)
    assert agent.simulate_execution([_order()], df) == []


def test_exec_skips_missing_symbol():
    agent = ExecutionAgent(FixedBpsSlippage(5), FlatFeeModel(1))
    df    = _prices_df(_bar(), symbol="XYZ")
    assert agent.simulate_execution([_order(symbol="ABC")], df) == []


def test_exec_partial_fill_on_low_volume():
    agent = ExecutionAgent(FixedBpsSlippage(5), FlatFeeModel(0), max_volume_participation=0.10)
    # 100 shares * 0.10 participation = max 10 share fill
    bar = _bar(volume=100)
    df  = _prices_df(bar)
    fills = agent.simulate_execution([_order(qty=50)], df)
    assert len(fills) == 1
    assert fills[0].quantity == pytest.approx(10.0)


def test_exec_uses_open_not_close():
    """Lookahead fix — fills use bar['open'], not bar['close']."""
    agent = ExecutionAgent(FixedBpsSlippage(bps=0), FlatFeeModel(0))
    bar   = _bar(open_=100.0, close=110.0)   # bar ran 10%
    df    = _prices_df(bar)
    fills = agent.simulate_execution([_order()], df)
    # Zero slippage + clip to [low,high]=[99.5,100.5] → exactly 100.0
    assert fills[0].fill_price == pytest.approx(100.0, abs=1e-6)


# ── make_realistic_retail_exec ────────────────────────────────────────────────

def test_realistic_preset_returns_exec_agent():
    agent = make_realistic_retail_exec()
    bar   = _bar(volume=100_000)
    df    = _prices_df(bar)
    fills = agent.simulate_execution([_order(qty=10)], df)
    assert len(fills) == 1
    # Commission should be at least flat_min=0.50 for small order
    assert fills[0].commission >= 0.50


def test_realistic_preset_accepts_overrides():
    agent = make_realistic_retail_exec(eta=0.3, per_share_fee=0.005, flat_min_fee=1.0)
    bar   = _bar(volume=100_000)
    df    = _prices_df(bar)
    fills = agent.simulate_execution([_order(qty=100)], df)
    assert len(fills) == 1
    # per_share_fee=0.005 * 100 shares = 0.5 → floored at 1.0
    assert fills[0].commission == pytest.approx(1.0, abs=1e-6)
