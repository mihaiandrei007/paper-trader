"""
Regression tests for audit finding H2 — intra-fill-bar lookahead in slippage.

The execution agent fills at the NEXT bar's OPEN (correct, post C1). But the
slippage models must then depend ONLY on information knowable AT that open
instant — the bar's open and anything strictly prior. They must NOT peek at the
fill bar's own realized outcome (its close / high / low / intra-bar volatility),
because that information does not exist yet when the order executes at the open.

These tests pin that invariant directly: hold the fill bar's OPEN (and all
strictly-prior inputs) fixed, vary ONLY the fill bar's own future-only fields
(close, high, low, and the rolling volatility that is computed *through* this
bar), and assert the fill price does NOT move. If it moves, the model leaked
intra-fill-bar future information.

Written red-then-green: on the pre-fix code (AsymmetricSlippage reading
(close-open)/open, AlmgrenChriss reading bar["volatility"]) these assertions
FAIL; after the H2 fix they PASS.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import pytest

from agents.broker import (
    AlmgrenChrissSlippage,
    AsymmetricSlippage,
    ExecutionAgent,
    FixedBpsSlippage,
    FlatFeeModel,
    make_realistic_retail_exec,
)
from core.events import Direction, OrderEvent, OrderType


# ── helpers ───────────────────────────────────────────────────────────────────

def _bar(
    open_=100.0,
    high=110.0,
    low=90.0,
    close=100.0,
    volume=10_000,
    *,
    prev_close=None,
    volatility=None,
    prev_volatility=None,
    exec_volatility=None,
):
    """
    Build an OHLCV bar Series. Only the keys explicitly provided are set, so a
    bar can be constructed WITHOUT a volatility / prev_close column (mirroring
    the production prices_df, which carries only [open,high,low,close,volume]).
    """
    data = {
        "open": open_, "high": high, "low": low, "close": close, "volume": volume,
    }
    if prev_close is not None:
        data["prev_close"] = prev_close
    if volatility is not None:
        data["volatility"] = volatility
    if prev_volatility is not None:
        data["prev_volatility"] = prev_volatility
    if exec_volatility is not None:
        data["exec_volatility"] = exec_volatility
    return pd.Series(data)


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


# ── AsymmetricSlippage: fill price must be invariant to the FILL bar's close ──
# The pre-fix model set its directional trend from (close-open)/open of the
# fill bar — the bar's own close is future info at the open instant.

@pytest.mark.parametrize("direction", [Direction.LONG, Direction.SHORT])
def test_asymmetric_fill_invariant_to_fill_bar_close(direction):
    """
    Hold open fixed; vary ONLY the fill bar's CLOSE (and high/low to keep the
    bar self-consistent). The asymmetric fill price must NOT change — otherwise
    the model leaked the sign/magnitude of the fill bar's own return.
    """
    base = FixedBpsSlippage(bps=10)
    asym = AsymmetricSlippage(base, asymmetry_ratio=1.25)

    open_px = 100.0
    # prev_close held fixed across both bars: only the FUTURE (close/high/low)
    # of the fill bar differs. A point-in-time-safe model can't see it.
    up_bar   = _bar(open_=open_px, close=130.0, high=135.0, low=99.0, prev_close=100.0)
    down_bar = _bar(open_=open_px, close=70.0,  high=101.0, low=65.0, prev_close=100.0)

    fp_up   = asym.apply(open_px, direction, 10, up_bar)
    fp_down = asym.apply(open_px, direction, 10, down_bar)

    assert fp_up == pytest.approx(fp_down, abs=1e-9), (
        "AsymmetricSlippage fill price changed when only the FILL bar's own "
        "close/high/low changed — intra-fill-bar lookahead."
    )


def test_asymmetric_uses_prior_gap_not_fill_bar_close():
    """
    Positive control: the model SHOULD still react to information available at
    the open — here the gap (open vs prev_close). A sharp gap up makes a buy an
    against-trend chase (worse fill) vs a flat gap.
    """
    base = FixedBpsSlippage(bps=10)
    asym = AsymmetricSlippage(base, asymmetry_ratio=1.25)

    open_px = 100.0
    # Gap UP at the open: prev_close=98 -> open=100 is a +2% overnight move,
    # knowable at the open. Fill bar close held identical (and irrelevant).
    gap_up   = _bar(open_=open_px, close=100.0, prev_close=98.0)
    flat_gap = _bar(open_=open_px, close=100.0, prev_close=100.0)

    fp_gap  = asym.apply(open_px, Direction.LONG, 10, gap_up)
    fp_flat = asym.apply(open_px, Direction.LONG, 10, flat_gap)

    # Buying into a gap-up = chasing → strictly worse (higher) fill than flat.
    assert fp_gap > fp_flat


# ── AlmgrenChriss: fill price must be invariant to the FILL bar's own vol ─────
# The pre-fix model read bar["volatility"], which market_data.py computes as a
# rolling std THROUGH the current bar's close — intra-fill-bar info.

@pytest.mark.parametrize("direction", [Direction.LONG, Direction.SHORT])
def test_almgren_fill_invariant_to_fill_bar_realized_volatility(direction):
    """
    Hold a fixed prior/exec volatility; vary ONLY bar["volatility"] (the rolling
    std computed through THIS bar). The fill must not change — bar["volatility"]
    is intra-fill-bar info and must be ignored.
    """
    ac = AlmgrenChrissSlippage(eta=0.5, fallback_sigma=0.02, max_bps=1000)

    # Same point-in-time-safe volatility (exec_volatility = prior rolling std,
    # shifted to exclude the current bar). Only the current-bar inclusive
    # "volatility" differs wildly.
    calm_bar  = _bar(volume=1000, exec_volatility=0.02, volatility=0.02)
    spike_bar = _bar(volume=1000, exec_volatility=0.02, volatility=0.40)

    fp_calm  = ac.apply(100.0, direction, 10, calm_bar)
    fp_spike = ac.apply(100.0, direction, 10, spike_bar)

    assert fp_calm == pytest.approx(fp_spike, abs=1e-9), (
        "AlmgrenChriss fill price changed when only the FILL bar's own realized "
        "(current-bar-inclusive) volatility changed — intra-fill-bar lookahead."
    )


def test_almgren_still_uses_prior_volatility():
    """
    Positive control: the model SHOULD still scale impact with a point-in-time
    volatility input (the prior/exec volatility carried in). Higher prior vol →
    larger impact.
    """
    ac = AlmgrenChrissSlippage(eta=0.5, fallback_sigma=0.02, max_bps=1000)

    low_vol  = _bar(volume=1000, exec_volatility=0.01)
    high_vol = _bar(volume=1000, exec_volatility=0.30)

    fp_low  = ac.apply(100.0, Direction.LONG, 10, low_vol)
    fp_high = ac.apply(100.0, Direction.LONG, 10, high_vol)

    impact_low  = (fp_low  - 100.0) / 100.0
    impact_high = (fp_high - 100.0) / 100.0
    assert impact_high > impact_low > 0.0


# ── End-to-end via ExecutionAgent + the realistic-retail preset ──────────────

def test_realistic_preset_fill_invariant_to_fill_bar_close_and_vol():
    """
    Full path through ExecutionAgent.simulate_execution with the headline
    'realistic retail' preset (AlmgrenChriss wrapped in Asymmetric). Holding the
    open fixed and a wide OHLC band (so OHLC clipping never binds), the fill must
    be identical whether the fill bar ran up or down with high/low realized vol.
    """
    agent = make_realistic_retail_exec(max_volume_participation=0.10)

    open_px = 100.0
    # Wide band [80,120] so clip-to-OHLC never masks a leak.
    up_bar = _bar(open_=open_px, high=120.0, low=80.0, close=119.0, volume=100_000,
                  prev_close=100.0, exec_volatility=0.02, volatility=0.40)
    dn_bar = _bar(open_=open_px, high=120.0, low=80.0, close=81.0, volume=100_000,
                  prev_close=100.0, exec_volatility=0.02, volatility=0.01)

    fills_up = agent.simulate_execution([_order(qty=50)], _prices_df(up_bar))
    fills_dn = agent.simulate_execution([_order(qty=50)], _prices_df(dn_bar))

    assert len(fills_up) == 1 and len(fills_dn) == 1
    assert fills_up[0].fill_price == pytest.approx(fills_dn[0].fill_price, abs=1e-9), (
        "End-to-end fill price changed when only the fill bar's own close / "
        "realized volatility changed — intra-fill-bar lookahead survived."
    )


def test_asymmetric_no_prior_info_is_passthrough():
    """
    Robustness: a bar with NO prev_close column (the production prices_df shape)
    must NOT fall back to reading the fill bar's close. With no prior gap signal
    available, AsymmetricSlippage degrades to a no-op (base price), regardless of
    how the fill bar's close moved.
    """
    base = FixedBpsSlippage(bps=10)
    asym = AsymmetricSlippage(base, asymmetry_ratio=1.25)

    open_px = 100.0
    ran_up   = _bar(open_=open_px, close=140.0, high=145.0, low=99.0)   # no prev_close
    ran_down = _bar(open_=open_px, close=60.0,  high=101.0, low=55.0)   # no prev_close

    fp_base    = base.apply(open_px, Direction.LONG, 10, ran_up)
    fp_up      = asym.apply(open_px, Direction.LONG, 10, ran_up)
    fp_down    = asym.apply(open_px, Direction.LONG, 10, ran_down)

    assert fp_up == pytest.approx(fp_base, abs=1e-9)
    assert fp_up == pytest.approx(fp_down, abs=1e-9)
