# STATUS: COMPLETE (Session 3 + Stage 2 realism upgrade)
#
# Responsibilities:
#   - Translate OrderEvents into FillEvents with simulated market frictions
#   - Pluggable slippage models:
#       FixedBpsSlippage          — constant bps (simple default)
#       VolumeProportionalSlippage — linear in participation rate
#       AlmgrenChrissSlippage     — sqrt-law market impact (academic standard)
#       AsymmetricSlippage        — wraps any model to add direction-aware bias
#   - Pluggable fee models:
#       FlatFeeModel       — fixed EUR per trade
#       PercentageFeeModel — bps of notional
#       PerShareFeeModel   — fixed EUR per share
#       CombinedFeeModel   — max(flat_min, per_share*qty + pct*notional), IB-style
#   - Partial fills when order size exceeds volume participation cap
#   - Post-slippage OHLC clipping — fill_price cannot leave [bar.low, bar.high]
#
# Lookahead fix (Session 7):
#   Callers MUST pass the NEXT bar's prices (post-advance) to simulate_execution.
#   Fills use bar["open"] — the price at which real orders execute, not the close.
#
# Interface:
#   agent = ExecutionAgent(
#       slippage_model=AlmgrenChrissSlippage(eta=0.1),
#       fee_model=CombinedFeeModel(per_share=0.005, flat_min=0.35),
#       max_volume_participation=0.10,
#   )
#   fills = agent.simulate_execution(orders, next_bar_prices)

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import pandas as pd

from core.events import Direction, FillEvent, OrderEvent


# ── Helpers ───────────────────────────────────────────────────────────────────

def _direction_sign(direction: Direction) -> int:
    """Return +1 for buys, -1 for sells, 0 for unknown (safer default than -1)."""
    if direction == Direction.LONG:
        return 1
    if direction == Direction.SHORT:
        return -1
    return 0


def _open_gap(bar: pd.Series) -> float:
    """
    Return the OPENING GAP as (open - prev_close) / prev_close.
    Positive = gapped up overnight, negative = gapped down. NaN-safe.

    Lookahead fix (H2): asymmetric slippage previously used the FILL bar's own
    (close - open) / open trend to detect directional pressure. But the fill
    executes at this bar's OPEN, and the bar's close is *future* information at
    that instant — so reading it leaked the sign/size of the bar's own return
    into the fill price. The opening gap (this open vs the PRIOR bar's close) is
    fully known at the open, so it is a point-in-time-safe directional proxy.

    Requires a `prev_close` column. When it is absent (e.g. the production
    prices_df carries only OHLCV), this returns 0.0 → no asymmetry, rather than
    silently falling back to the fill bar's close. We deliberately do NOT read
    this bar's close/high/low here.
    """
    try:
        o  = float(bar.get("open", 0.0))
        pc = bar.get("prev_close", None)
        if pc is None:
            return 0.0
        pc = float(pc)
        if pc <= 0 or o <= 0 or pc != pc or o != o:   # NaN-safe
            return 0.0
        return (o - pc) / pc
    except (TypeError, ValueError):
        return 0.0


# ── Slippage Models ───────────────────────────────────────────────────────────

class SlippageModel(ABC):
    """
    Computes the fill price from the bar's reference (open) price.
    Buys receive a worse (higher) price; sells receive a lower price.
    """

    @abstractmethod
    def apply(
        self,
        price:     float,
        direction: Direction,
        quantity:  float,
        bar:       pd.Series,   # full OHLCV row for this symbol
    ) -> float:
        """Return the fill price after slippage."""
        ...


class FixedBpsSlippage(SlippageModel):
    """
    Slippage = constant N basis points, independent of order size.
    Simple and predictable — good default for liquid, large-cap symbols.

    fill_price = price × (1 + bps/10_000)   for buys
    fill_price = price × (1 − bps/10_000)   for sells
    """

    def __init__(self, bps: float = 5.0) -> None:
        self._factor = bps / 10_000

    def apply(self, price: float, direction: Direction, _quantity: float, _bar: pd.Series) -> float:
        sign = _direction_sign(direction)
        return price * (1 + sign * self._factor)


class VolumeProportionalSlippage(SlippageModel):
    """
    Linear market impact: slippage scales with participation rate.

    participation = order_value / bar_volume_eur
    slippage_bps  = min(participation × 100 × bps_per_pct, max_bps)

    Suitable for small-cap / thinly-traded symbols or large block orders.
    Simpler than Almgren-Chriss but less theoretically grounded.
    """

    def __init__(self, bps_per_pct_volume: float = 10.0, max_bps: float = 50.0) -> None:
        self._bps_per_pct = bps_per_pct_volume
        self._max_bps     = max_bps

    def apply(self, price: float, direction: Direction, quantity: float, bar: pd.Series) -> float:
        bar_volume_eur  = float(bar.get("volume", 0)) * float(bar.get("close", price))
        order_value     = quantity * price
        participation   = order_value / bar_volume_eur if bar_volume_eur > 0 else 1.0
        slippage_bps    = min(participation * 100 * self._bps_per_pct, self._max_bps)
        sign            = _direction_sign(direction)
        return price * (1 + sign * slippage_bps / 10_000)


class AlmgrenChrissSlippage(SlippageModel):
    """
    Square-root law market impact (Almgren & Chriss 2000).

    impact_bps = eta × sigma_bps × sqrt(participation)

      eta           — market impact coefficient (typical retail: 0.1 - 0.5)
      sigma_bps     — a POINT-IN-TIME volatility in bps. We read a pre-bar
                      estimate that EXCLUDES the fill bar's own realized move
                      (bar["exec_volatility"], else bar["prev_volatility"]),
                      else fallback_sigma. 1 sigma ≈ 2% daily = 200 bps.
                      We deliberately do NOT read bar["volatility"]: in this
                      project that column is a rolling std computed THROUGH the
                      current bar's close (market_data.py), i.e. intra-fill-bar
                      lookahead at the open instant where the order fills (H2).
      participation — order_qty / ADV_proxy (bar volume)

    Widely used in academic finance and industry TCA tools. The sqrt scaling
    means doubling an order size only increases impact by ~41%, not 100%.

    Has a hard cap (max_bps) to prevent pathological inputs from producing
    unrealistic fills (e.g., participation > 100% or volatility spikes).
    """

    def __init__(
        self,
        eta:            float = 0.15,    # retail-calibrated (Kissell 2013: 0.1-0.5)
        fallback_sigma: float = 0.02,    # 2% daily vol if bar has no volatility column
        max_bps:        float = 100.0,   # hard cap on impact
        min_bps:        float = 0.0,     # floor; 0.0 preserves sqrt-law purity at low participation
    ) -> None:
        self._eta            = eta
        self._fallback_sigma = fallback_sigma
        self._max_bps        = max_bps
        self._min_bps        = min_bps

    def apply(self, price: float, direction: Direction, quantity: float, bar: pd.Series) -> float:
        # Point-in-time volatility in fractional terms (not bps). NaN-safe;
        # negative or missing → fallback. We use a PRE-BAR estimate so the fill
        # price cannot depend on the fill bar's own realized volatility (H2):
        #   1) bar["exec_volatility"] — an execution-vol input carried in,
        #      intended to be volatility.shift(1) (excludes the current bar);
        #   2) bar["prev_volatility"] — an explicit prior-bar value;
        #   3) fallback_sigma — when neither is supplied (e.g. the production
        #      prices_df carries only OHLCV).
        # bar["volatility"] is intentionally NOT consulted: it is a rolling std
        # computed through this bar's close and would leak intra-fill-bar info.
        # A halted bar with genuine 0 volatility also falls back to the default
        # (halted bars typically see violent re-opens, so using fallback is more
        # realistic than zero impact).
        sigma = bar.get("exec_volatility", bar.get("prev_volatility", self._fallback_sigma))
        sigma = float(sigma)
        if sigma != sigma or sigma <= 0:
            sigma = self._fallback_sigma
        sigma_bps = sigma * 10_000         # convert to basis points

        # Participation rate: order qty / bar volume (both in shares)
        bar_vol = float(bar.get("volume", 0))
        if bar_vol <= 0:
            participation = 1.0   # zero-volume bar (halt) — assume 100% participation
        else:
            participation = quantity / bar_vol

        # Clamp to avoid sqrt of negative or silly values
        participation = max(0.0, min(participation, 1.0))

        # Preserve sqrt-law purity: no impact when participation is effectively
        # zero. Only apply min_bps floor when we actually executed against the
        # market. Fee model handles the base commission/friction instead.
        if participation < 1e-9:
            impact_bps = 0.0
        else:
            impact_bps = self._eta * sigma_bps * math.sqrt(participation)
            impact_bps = max(self._min_bps, min(impact_bps, self._max_bps))

        sign = _direction_sign(direction)
        return price * (1 + sign * impact_bps / 10_000)


class AsymmetricSlippage(SlippageModel):
    """
    Decorator that adds direction-aware asymmetry to any base slippage model.

    Reality: buying into upward overnight pressure costs more than selling into
    it, because you're chasing momentum. Sells in the same direction benefit
    from being against the pressure.

    Directional pressure is measured by the OPENING GAP (this open vs the prior
    bar's close), NOT the fill bar's own (close - open) move. The gap is known
    at the open instant where the order fills; the fill bar's close is future
    information (see H2 / _open_gap). When no prev_close is available, the model
    degrades to a pass-through (no asymmetry) rather than peeking at the close.

    Two components compose to form the asymmetric fill:
      1. Multiplicative: scale base_slip by `asymmetry_ratio` (against the gap)
         or by `1/asymmetry_ratio` (with the gap).
      2. Additive: add a bps bias proportional to gap magnitude. This ensures
         the directional signal survives even when base_slip is very small
         (low-vol regimes), so PPO always sees a directional cost gradient.

    Raises if `asymmetry_ratio < 1.0` — the decorator cannot "reduce" asymmetry
    below 1 (would invert the directional economics).

    Anti-double-wrap: the constructor rejects wrapping another AsymmetricSlippage.
    """

    def __init__(
        self,
        base:              SlippageModel,
        asymmetry_ratio:   float = 1.25,
        trend_threshold:   float = 0.001,   # +/- 0.1% opening gap to trigger asymmetry
    ) -> None:
        if asymmetry_ratio < 1.0:
            raise ValueError("asymmetry_ratio must be >= 1.0")
        if isinstance(base, AsymmetricSlippage):
            raise ValueError(
                "Cannot wrap AsymmetricSlippage with itself — ratios compound silently. "
                "Construct a single AsymmetricSlippage with the combined ratio instead."
            )
        self._base       = base
        self._ratio      = asymmetry_ratio
        self._threshold  = trend_threshold

    def apply(self, price: float, direction: Direction, quantity: float, bar: pd.Series) -> float:
        base_price = self._base.apply(price, direction, quantity, bar)
        if price <= 0:
            return base_price

        # Point-in-time-safe directional pressure: the opening gap, NOT the fill
        # bar's own (close-open) move (which is future info at the open). See H2.
        trend = _open_gap(bar)
        sign  = _direction_sign(direction)

        # No/flat gap or unknown direction → pass-through (no asymmetry).
        # (A bar without a prev_close column yields trend == 0.0 here.)
        if abs(trend) < self._threshold or sign == 0:
            return base_price

        # Direction logic (trend = opening gap):
        #   Buys (sign=+1)  on a gap-up (trend>0)   → against-pressure → chase (cost)
        #   Sells (sign=-1) on a gap-up             → with-pressure    → favorable
        #   Buys on a gap-down                      → with-pressure    → favorable
        #   Sells on a gap-down                     → against-pressure → chase (cost)
        trade_against_trend = (sign > 0 and trend > 0) or (sign < 0 and trend < 0)

        # 1. Multiplicative component — scales the base slippage symmetrically.
        #    Against-trend: scale up by ratio (worse fill).
        #    With-trend:    scale down by 1/ratio (fill closer to reference,
        #                   but never BETTER than reference — base_slip sign is preserved).
        base_slip   = (base_price - price) / price        # signed fraction
        scale       = self._ratio if trade_against_trend else (1.0 / self._ratio)
        scaled_slip = base_slip * scale

        # 2. Additive component — only adds EXTRA cost against-trend. Never
        #    generates "negative slippage" (free money) in with-trend cases.
        #    This preserves a directional signal even when base_slip≈0 (low-vol
        #    regime) without producing unrealistic fills better than reference.
        #    Strength = (ratio - 1) * |trend| × sign:
        #      ratio=1.25, |trend|=1% → 25 bps extra cost when against-trend
        if trade_against_trend:
            strength      = self._ratio - 1.0
            additive_bias = sign * abs(trend) * strength
        else:
            additive_bias = 0.0

        return price * (1 + scaled_slip + additive_bias)


# ── Fee Models ────────────────────────────────────────────────────────────────

class FeeModel(ABC):
    """
    Computes commission cost (EUR) for a trade.

    Note: compute() accepts quantity for per-share models. Existing callers
    passing only notional continue to work via the default quantity=0.
    """

    @abstractmethod
    def compute(self, notional: float, quantity: float = 0.0) -> float: ...


class FlatFeeModel(FeeModel):
    """Fixed EUR amount per trade regardless of size. Models broker minimum tickets."""

    def __init__(self, fee_eur: float = 1.0) -> None:
        self._fee = fee_eur

    def compute(self, _notional: float, _quantity: float = 0.0) -> float:
        return self._fee


class PercentageFeeModel(FeeModel):
    """Commission = bps fraction of notional. Models percentage-of-trade brokers."""

    def __init__(self, bps: float = 10.0) -> None:
        self._factor = bps / 10_000

    def compute(self, notional: float, _quantity: float = 0.0) -> float:
        return notional * self._factor


class PerShareFeeModel(FeeModel):
    """Per-share commission (e.g., Interactive Brokers tiered)."""

    def __init__(self, per_share: float = 0.005) -> None:
        self._per_share = per_share

    def compute(self, _notional: float, quantity: float = 0.0) -> float:
        return self._per_share * max(0.0, quantity)


class CombinedFeeModel(FeeModel):
    """
    Realistic retail fee model: minimum floor + per-share + percentage of notional.

    formula: cost = max(flat_min, per_share × qty + pct × notional)
    capped at: min(cost, max_pct × notional)   — protects tiny orders

    All currency values are CURRENCY-AGNOSTIC — they are in whatever currency
    the portfolio quotes (EUR in this project, per CLAUDE.md). Calibrate defaults
    to your broker + currency:

      IBKR Europe tiered (EUR):    per_share=0.0035, flat_min=1.70
      IBKR US Fixed (USD):         per_share=0.005,  flat_min=1.00
      Alpaca / Robinhood (USD):    per_share=0.0,    flat_min=0.0
      Degiro / free EU broker:     per_share=0.0,    flat_min=0.50

    Default preset below matches a conservative EU retail schedule
    (per_share=0.002, flat_min=0.50) — override for your broker.
    """

    def __init__(
        self,
        per_share: float = 0.002,   # 0.002/share (conservative EU retail)
        flat_min:  float = 0.50,    # 0.50 minimum ticket (EU retail)
        pct_bps:   float = 0.0,     # extra % of notional
        max_pct:   float = 0.01,    # cap at 1% of notional (regulatory-ish)
    ) -> None:
        self._per_share = per_share
        self._flat_min  = flat_min
        self._pct       = pct_bps / 10_000
        self._max_pct   = max_pct

    def compute(self, notional: float, quantity: float = 0.0) -> float:
        raw  = self._per_share * max(0.0, quantity) + self._pct * max(0.0, notional)
        cost = max(self._flat_min, raw)
        # Regulatory cap: cost can never exceed max_pct of notional
        if notional > 0:
            cost = min(cost, self._max_pct * notional)
        return cost


# ── Execution Agent ───────────────────────────────────────────────────────────

class ExecutionAgent:
    """
    Paper-trading execution simulator. No real orders are sent.

    For each OrderEvent:
      1. Look up the bar for the symbol (caller must pass NEXT bar post-advance).
      2. Use bar['open'] as the reference fill price (no same-bar lookahead).
      3. Apply the volume participation cap → partial fill if needed.
      4. Apply slippage to get fill_price.
      5. Clip fill_price to [bar.low, bar.high] — impossible fills outside range.
      6. Compute commission via the fee model.
      7. Emit a FillEvent.

    Swap models at construction time:
      ExecutionAgent(FixedBpsSlippage(5), FlatFeeModel(1.0))
      ExecutionAgent(AlmgrenChrissSlippage(eta=0.1), CombinedFeeModel())
    """

    def __init__(
        self,
        slippage_model:           SlippageModel | None = None,
        fee_model:                FeeModel       | None = None,
        max_volume_participation: float                = 0.10,
        clip_to_ohlc:             bool                 = True,
    ) -> None:
        self._slippage     = slippage_model or FixedBpsSlippage(bps=5.0)
        self._fees         = fee_model      or PercentageFeeModel(bps=10.0)
        self._max_part     = max_volume_participation
        self._clip_to_ohlc = clip_to_ohlc

    def simulate_execution(
        self,
        orders:      list[OrderEvent],
        prices_at_t: pd.DataFrame,    # index=symbol, cols=[open,high,low,close,volume]
    ) -> list[FillEvent]:
        """
        Simulate fills for all orders against the current bar.
        Orders for symbols missing from prices_at_t are silently skipped.
        Callers must pass the NEXT bar's prices (post time-advance) so fills
        happen at bar.open of the bar AFTER the signal was generated.
        """
        fills: list[FillEvent] = []

        for order in orders:
            if order.symbol not in prices_at_t.index:
                continue

            bar   = prices_at_t.loc[order.symbol]
            # Reference price = NEXT bar's open (no lookahead).
            # Fall back to close if open is missing (some synthetic backends).
            price = float(bar.get("open", bar.get("close", 0.0)))
            if price <= 0 or price != price:   # NaN-safe
                continue

            # Volume participation cap — produces partial fills on illiquid bars
            bar_volume = float(bar.get("volume", 0))
            max_qty    = bar_volume * self._max_part if bar_volume > 0 else order.quantity
            fill_qty   = min(order.quantity, max_qty)
            if fill_qty <= 0:
                continue

            # Apply slippage model
            fill_price = self._slippage.apply(price, order.direction, fill_qty, bar)

            # Clip to OHLC range — a fill price outside [low, high] is impossible
            # in real markets. Protects against pathological slippage configs.
            if self._clip_to_ohlc:
                lo = float(bar.get("low",  price))
                hi = float(bar.get("high", price))
                # NaN / degenerate bar (lo > hi) — skip clipping
                if lo == lo and hi == hi and lo <= hi:
                    if fill_price < lo:
                        fill_price = lo
                    elif fill_price > hi:
                        fill_price = hi

            notional   = fill_qty * fill_price
            commission = self._fees.compute(notional, fill_qty)

            fills.append(FillEvent(
                timestamp  = order.timestamp,
                symbol     = order.symbol,
                direction  = order.direction,
                quantity   = fill_qty,
                fill_price = fill_price,
                commission = commission,
            ))

        return fills


# ── Preset factories ──────────────────────────────────────────────────────────

def make_realistic_retail_exec(
    max_volume_participation: float = 0.05,
    eta:                      float = 0.15,
    asymmetry_ratio:          float = 1.25,
    per_share_fee:            float = 0.002,
    flat_min_fee:             float = 0.50,
) -> ExecutionAgent:
    """
    Build an ExecutionAgent with realistic retail parameters.

    Parameters expose the knobs most commonly tuned for A/B testing:
      - eta:            market-impact coefficient (Almgren-Chriss).
                        Retail range 0.1-0.5 (Kissell 2013); 0.15 is moderate.
      - asymmetry_ratio: directional bias multiplier.
      - per_share_fee:   per-share commission in portfolio currency (EUR).
      - flat_min_fee:    minimum ticket (EUR).
      - max_volume_participation: fraction of bar volume the order may consume.

    Defaults match a conservative EU retail schedule. Override for USD / IB /
    Alpaca etc. Fees are currency-agnostic; the portfolio (EUR per CLAUDE.md)
    defines the unit.
    """
    base_slip = AlmgrenChrissSlippage(eta=eta, fallback_sigma=0.02)
    slip      = AsymmetricSlippage(base_slip, asymmetry_ratio=asymmetry_ratio)
    fees      = CombinedFeeModel(
        per_share=per_share_fee, flat_min=flat_min_fee, pct_bps=0.0, max_pct=0.01,
    )
    return ExecutionAgent(
        slip, fees,
        max_volume_participation=max_volume_participation,
        clip_to_ohlc=True,
    )
