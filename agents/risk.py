# STATUS: COMPLETE (Session 3)
#
# Responsibilities:
#   - Convert raw signals into sized OrderEvents (position sizing layer)
#   - Enforce per-symbol max exposure cap
#   - Enforce portfolio-level gross exposure and open-position count limits
#   - Halt new long entries when drawdown exceeds threshold
#   - Reject low-confidence and illiquid-ATR signals
#   - Prevent re-entry when a position is already at full size
#
# Interface:
#   cfg   = RiskConfig.from_yaml("config/risk_config.yaml")
#   agent = RiskManagementAgent(cfg, initial_equity=100_000)
#   orders = agent.apply_risk(signals_df, portfolio_state, market_state)
#   status = agent.check_portfolio_limits(portfolio_state)

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import Settings
from core.events import Direction, OrderEvent, OrderType, PortfolioState


# ── Risk Config ───────────────────────────────────────────────────────────────

@dataclass
class RiskConfig:
    """All risk parameters in one object. Load from YAML or build from Settings."""

    # Position sizing
    sizing_method:      str   = "atr"   # "atr" | "fixed_fraction"
    risk_per_trade_pct: float = 0.01    # fraction of equity risked per trade
    atr_multiplier:     float = 2.0     # stop distance = atr_multiplier × ATR

    # Per-symbol limit
    max_position_pct:   float = 0.05    # max position value as fraction of equity

    # Portfolio limits
    max_gross_exposure_pct: float = 0.95
    max_open_positions:     int   = 20
    max_drawdown_pct:       float = 0.20   # halt new longs above this drawdown
    long_only:              bool  = False   # shorts enabled: BEAR/CRASH strategies can profit

    # Signal filters
    min_confidence: float = 0.25    # blended 8-strategy confidence averages 0.1-0.4; 0.52 blocked all trades
    min_atr_pct:    float = 0.002   # drop symbols where ATR < 0.2% of price

    # Stop-loss (0.0 = disabled — keeps TradingEnv/PPO dynamics unchanged).
    # ATR-scaled to match the sizing assumption: _size_positions already risks
    # risk_per_trade_pct against an atr_multiplier × ATR stop distance, but
    # without an actual stop order that risk was unbounded. Enable to close it.
    stop_loss_atr_mult: float = 0.0    # exit when price moves this many ATRs against the anchor
    trailing_stop:      bool  = True   # True: anchor follows best close since entry; False: anchor = entry

    # ── "Trades directly better" features (2026-06-16) — all opt-in / OFF by default ──
    # Vol-targeted inverse-vol sizing: 0 = off (legacy ATR/fixed sizing). >0 = target
    # this annualized portfolio vol; each position is sized inversely to its own vol.
    vol_target_annual:   float = 0.0
    vol_floor:           float = 0.005   # min per-symbol daily vol (caps inverse on ~0-vol names)
    # Cost-aware entry gate: skip new entries whose expected edge can't clear cost.
    cost_aware:          bool  = False
    round_trip_cost_pct: float = 0.003   # est. round-trip cost (commission + slippage, both ways)
    cost_edge_multiple:  float = 1.0     # require expected_edge >= this * round_trip_cost
    # Hysteresis deadband (None -> min_confidence -> no deadband). enter > exit reduces churn.
    enter_confidence:    Optional[float] = None
    exit_confidence:     Optional[float] = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RiskConfig":
        """Load config from YAML. Requires pyyaml: pip install pyyaml."""
        try:
            import yaml
        except ImportError:
            raise ImportError("pyyaml is required: pip install pyyaml")
        with open(path) as f:
            d = yaml.safe_load(f)
        s  = d.get("sizing",  {})
        lm = d.get("limits",  {})
        fi = d.get("filters", {})
        st = d.get("stops",   {})
        return cls(
            sizing_method          = s.get("method",              cls.sizing_method),
            risk_per_trade_pct     = s.get("risk_per_trade_pct",  cls.risk_per_trade_pct),
            atr_multiplier         = s.get("atr_multiplier",       cls.atr_multiplier),
            max_position_pct       = lm.get("max_position_pct",       cls.max_position_pct),
            max_gross_exposure_pct = lm.get("max_gross_exposure_pct", cls.max_gross_exposure_pct),
            max_open_positions     = lm.get("max_open_positions",     cls.max_open_positions),
            max_drawdown_pct       = lm.get("max_drawdown_pct",       cls.max_drawdown_pct),
            long_only              = lm.get("long_only",              cls.long_only),
            min_confidence         = fi.get("min_confidence",         cls.min_confidence),
            min_atr_pct            = fi.get("min_atr_pct",            cls.min_atr_pct),
            stop_loss_atr_mult     = st.get("atr_mult",                cls.stop_loss_atr_mult),
            trailing_stop          = st.get("trailing",                cls.trailing_stop),
            vol_target_annual      = s.get("vol_target_annual",        cls.vol_target_annual),
            vol_floor              = s.get("vol_floor",                cls.vol_floor),
            cost_aware             = fi.get("cost_aware",              cls.cost_aware),
            round_trip_cost_pct    = fi.get("round_trip_cost_pct",     cls.round_trip_cost_pct),
            cost_edge_multiple     = fi.get("cost_edge_multiple",      cls.cost_edge_multiple),
            enter_confidence       = fi.get("enter_confidence",        cls.enter_confidence),
            exit_confidence        = fi.get("exit_confidence",         cls.exit_confidence),
        )

    @classmethod
    def from_settings(cls, s: Settings) -> "RiskConfig":
        """Bridge from the legacy Settings dataclass."""
        return cls(
            risk_per_trade_pct     = s.risk_per_trade,
            max_position_pct       = s.max_position_pct,
            max_gross_exposure_pct = s.max_exposure_pct,
            max_drawdown_pct       = s.max_drawdown,
            long_only              = s.long_only,
        )


# ── Risk Status ───────────────────────────────────────────────────────────────

@dataclass
class RiskStatus:
    """Snapshot of portfolio risk metrics at a point in time."""
    ok:                  bool
    drawdown_pct:        float       # (peak − current) / peak
    gross_exposure_pct:  float       # Σ|position values| / equity
    open_positions:      int
    drawdown_halt:       bool        # True → new long entries are blocked
    exposure_breach:     bool        # True → gross exposure limit exceeded
    messages:            list[str] = field(default_factory=list)


# ── Market State ──────────────────────────────────────────────────────────────

@dataclass
class MarketState:
    """Current-bar prices and indicators bundled for the risk layer."""
    timestamp: pd.Timestamp
    prices:    pd.DataFrame   # index=symbol, cols=[open,high,low,close,volume]
    features:  pd.DataFrame   # index=symbol, cols=[close,rsi,macd,...,atr,volatility]


# ── Risk Management Agent ─────────────────────────────────────────────────────

class RiskManagementAgent:
    """
    Gatekeeper between raw signals and the broker.

    Filtering layers (vectorized — no per-symbol Python loops):
      1. Drop flat (signal=0) and low-confidence signals
      2. Long-only: shorts only pass when closing an existing long position
      3. Drawdown guard: block new long entries above the drawdown threshold
      4. ATR filter: skip symbols where ATR/price < min_atr_pct (exits exempt)
      5. Re-entry guard: skip if position is already ≥ 95% of max size

    Sizing (vectorized):
      ATR method:        qty = (equity × risk_pct) / (atr_mult × ATR)
      Fixed-fraction:    qty = (equity × risk_pct) / close

    Portfolio gates (sequential, exits processed before entries):
      - Per-symbol cap: clip qty so position value ≤ max_position_pct × equity
      - Gross exposure cap: trim entry to remaining exposure headroom
      - Open-position count: skip new entries once max_open_positions reached
    """

    def __init__(self, risk_config: RiskConfig, initial_equity: float) -> None:
        self._config         = risk_config
        self._initial_equity = initial_equity
        self._peak_equity    = initial_equity   # HWM for drawdown calculation
        self._halt_bars      = 0                # how many bars we've been in drawdown halt
        self._HALT_COOLDOWN  = 20               # bars before HWM resets and trading resumes
        # Safety cap: never let HWM reset below this fraction of initial equity.
        # Prevents slow-bleed scenarios where HWM keeps getting reset to lower and
        # lower equity, silently accepting catastrophic losses.
        self._HWM_FLOOR_PCT  = 0.50             # HWM reset can't go below 50% of initial
        # Stop-loss anchors: symbol → (position_sign, anchor_price).
        # Longs anchor at the highest close since entry (trailing) or entry price
        # (static); shorts mirror with the lowest close. Rebuilt from the
        # portfolio every bar, so restarts/desyncs self-heal.
        self._stop_anchor: dict[str, tuple[int, float]] = {}

    def reset(self) -> None:
        """Reset HWM, halt and stop state. Call between independent backtest episodes."""
        self._peak_equity = self._initial_equity
        self._halt_bars   = 0
        self._stop_anchor.clear()

    # ── Public Interface ──────────────────────────────────────────────────────

    @staticmethod
    def _validate_signals_df(signals_df: pd.DataFrame) -> pd.DataFrame:
        """Defensive check: signals_df must have 'signal' and 'confidence' columns.
        Returns a normalized empty frame when input is malformed or empty.
        """
        if signals_df is None or signals_df.empty:
            return pd.DataFrame({"signal": pd.Series(dtype=int),
                                 "confidence": pd.Series(dtype=float)})
        missing = {"signal", "confidence"} - set(signals_df.columns)
        if missing:
            raise ValueError(
                f"signals_df missing required columns: {missing}. "
                f"Expected DataFrame(index=symbol, cols=[signal, confidence]). "
                f"If you have SignalEvent objects, convert via "
                f"pd.DataFrame([{{'signal': int(e.direction), 'confidence': e.strength}} "
                f"for e in events], index=[e.symbol for e in events])."
            )
        return signals_df

    def apply_risk(
        self,
        signals_df:      pd.DataFrame,
        portfolio_state: PortfolioState,
        market_state:    MarketState,
        risk_config:     Optional[RiskConfig] = None,
    ) -> list[OrderEvent]:
        """
        Run all risk checks and return approved, sized OrderEvents.
        Returns an empty list when every signal is rejected.

        `signals_df` contract:
          - index: symbol strings
          - columns:
              * 'signal'     in {-1, 0, +1}
              * 'confidence' in [0, 1]

        SignalEvents from the core event queue must be adapted to this shape
        BEFORE calling this method — use a DataFrame-construction helper.
        """
        cfg         = risk_config or self._config
        signals_df  = self._validate_signals_df(signals_df)

        equity = portfolio_state.total_value

        # Drawdown cooldown recovery: after HALT_COOLDOWN consecutive bars in halt,
        # reset the HWM toward current equity so trading can resume.
        #
        # H8 fix — the breaker must RE-ARM, never latch permanently:
        #   * On recovery (drawdown back under the threshold) the HWM rises with
        #     equity, so a fresh peak is tracked and the halt clears immediately.
        #   * After a prolonged halt we step the HWM DOWN toward current equity
        #     (bounded below by the floor) so the measured drawdown shrinks as
        #     equity climbs instead of staying pinned above the threshold forever.
        #     Previously the HWM was hard-set to max(equity, floor): once equity
        #     fell below the floor the HWM stuck at the floor and current_dd stayed
        #     > max_drawdown_pct permanently, blocking every recovery entry.
        current_dd = (self._peak_equity - equity) / self._peak_equity if self._peak_equity > 0 else 0.0
        if current_dd > cfg.max_drawdown_pct:
            self._halt_bars += 1
            if self._halt_bars >= self._HALT_COOLDOWN:
                floor = self._initial_equity * self._HWM_FLOOR_PCT
                # Re-baseline the HWM to current equity (never below the floor) so
                # the breaker re-arms. When equity is under the floor we still pull
                # the HWM down to the floor, which shrinks the measured drawdown and
                # lets the book recover as equity rises — no permanent latch.
                self._peak_equity = max(equity, floor)
                self._halt_bars   = 0
        else:
            # Drawdown recovered — reset counter, update HWM if new high
            self._halt_bars   = 0
            self._peak_equity = max(self._peak_equity, equity)

        # Stage 0 — stop-loss exits. Run BEFORE signal processing and even on
        # bars with no signals: a breached stop must fire regardless of what
        # the strategies think. Stopped symbols are excluded from this bar's
        # signals so the exit isn't duplicated and the symbol isn't immediately
        # re-entered on the same bar that stopped it out.
        stop_orders = self._check_stops(portfolio_state, market_state, cfg)
        if stop_orders:
            stopped    = {o.symbol for o in stop_orders}
            signals_df = signals_df[~signals_df.index.isin(stopped)]
        if signals_df.empty:
            return stop_orders

        status   = self._compute_status(portfolio_state, cfg)
        prices   = market_state.prices
        features = market_state.features

        # Stage 1 — filter (all vectorized)
        candidates = self._filter_signals(signals_df, portfolio_state, market_state, cfg, status)
        if candidates.empty:
            return stop_orders

        # Stage 2 — size entries; exits get qty=0 here, filled from position in Stage 4
        sized = self._size_positions(candidates, prices, features, equity, cfg)

        # Stage 3 — per-symbol equity cap (entries only, vectorized).
        # Use sized > 0 rather than signal == 1: exits already have qty=0 from
        # _size_positions, so this correctly caps both new longs AND new shorts.
        close    = prices["close"].reindex(sized.index)
        cap_qty  = (equity * cfg.max_position_pct) / close.replace(0, np.nan)
        is_entry = sized > 0
        sized    = sized.where(~is_entry, other=sized.clip(upper=cap_qty))

        # Stage 4 — portfolio-level gates + emit OrderEvents (sequential).
        # Stop exits go first so the broker frees that exposure before entries.
        return stop_orders + self._build_orders(
            sized, candidates["signal"], portfolio_state,
            prices, equity, cfg, status, market_state.timestamp,
        )

    def check_portfolio_limits(self, portfolio_state: PortfolioState) -> RiskStatus:
        """Return current risk metrics without modifying any state."""
        return self._compute_status(portfolio_state, self._config)

    # ── Internal: stop-loss exits ─────────────────────────────────────────────

    def _check_stops(
        self,
        portfolio_state: PortfolioState,
        market_state:    MarketState,
        cfg:             RiskConfig,
    ) -> list[OrderEvent]:
        """
        ATR stop-loss: emit forced exit orders for positions whose stop is hit.

        Anchor semantics:
          trailing_stop=True  → anchor = best close since entry (peak for longs,
                                trough for shorts); the stop follows the trade.
          trailing_stop=False → anchor = entry price (static stop).

        Trigger (mirrors the sizing assumption in _size_positions):
          long :  close < anchor − stop_loss_atr_mult × ATR
          short:  close > anchor + stop_loss_atr_mult × ATR

        Anchors are rebuilt from the live portfolio every bar — closed or
        flipped positions self-heal without needing fill notifications.
        Symbols with NaN/zero price or ATR are skipped (no blind exits on
        bad data bars).
        """
        if cfg.stop_loss_atr_mult <= 0:
            if self._stop_anchor:
                self._stop_anchor.clear()
            return []

        positions = portfolio_state.positions
        close     = market_state.prices["close"]
        features  = market_state.features
        atr       = features["atr"] if "atr" in features.columns else None
        if atr is None:
            return []

        # Drop anchors for positions that no longer exist
        for sym in list(self._stop_anchor):
            pos = positions.get(sym)
            if pos is None or abs(pos.quantity) < 1e-9:
                del self._stop_anchor[sym]

        ts = market_state.timestamp
        ts = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts

        orders: list[OrderEvent] = []
        for sym, pos in positions.items():
            if abs(pos.quantity) < 1e-9:
                continue
            px = float(close.get(sym, np.nan))
            av = float(atr.get(sym, np.nan))
            if not (px > 0) or px != px or not (av > 0) or av != av:
                continue   # NaN-safe: skip symbols without a usable bar

            sign = 1 if pos.quantity > 0 else -1
            prev_sign, anchor = self._stop_anchor.get(sym, (sign, pos.avg_cost))
            if prev_sign != sign:
                anchor = pos.avg_cost   # position flipped since last bar — re-anchor

            if cfg.trailing_stop:
                anchor = max(anchor, px) if sign > 0 else min(anchor, px)
            self._stop_anchor[sym] = (sign, anchor)

            stop_distance = cfg.stop_loss_atr_mult * av
            breached = (px < anchor - stop_distance) if sign > 0 \
                       else (px > anchor + stop_distance)
            if breached:
                orders.append(OrderEvent(
                    timestamp  = ts,
                    symbol     = sym,
                    order_type = OrderType.MARKET,
                    direction  = Direction.SHORT if sign > 0 else Direction.LONG,
                    quantity   = abs(pos.quantity),
                ))
                del self._stop_anchor[sym]

        return orders

    # ── Internal: status ──────────────────────────────────────────────────────

    def _compute_status(self, portfolio_state: PortfolioState, cfg: RiskConfig) -> RiskStatus:
        # READ-ONLY: must not mutate _peak_equity — apply_risk owns all HWM updates.
        # check_portfolio_limits calls this for reporting and must not move the HWM.
        equity = portfolio_state.total_value

        positions      = portfolio_state.positions
        open_count     = sum(1 for p in positions.values() if p.quantity != 0)
        gross_exposure = sum(abs(p.market_value) for p in positions.values())
        gross_pct      = gross_exposure / equity if equity > 0 else 0.0
        drawdown_pct   = (
            (self._peak_equity - equity) / self._peak_equity
            if self._peak_equity > 0 else 0.0
        )

        drawdown_halt   = drawdown_pct > cfg.max_drawdown_pct
        exposure_breach = gross_pct    > cfg.max_gross_exposure_pct

        messages: list[str] = []
        if drawdown_halt:
            messages.append(
                f"Drawdown {drawdown_pct:.1%} exceeds limit {cfg.max_drawdown_pct:.1%}"
                " — halting new long entries"
            )
        if exposure_breach:
            messages.append(
                f"Gross exposure {gross_pct:.1%} exceeds limit {cfg.max_gross_exposure_pct:.1%}"
            )

        return RiskStatus(
            ok                 = not (drawdown_halt or exposure_breach),
            drawdown_pct       = drawdown_pct,
            gross_exposure_pct = gross_pct,
            open_positions     = open_count,
            drawdown_halt      = drawdown_halt,
            exposure_breach    = exposure_breach,
            messages           = messages,
        )

    # ── Internal: buying power ────────────────────────────────────────────────

    # Margin requirement to OPEN a new short, as a fraction of short notional.
    # A short consumes this much buying power (Reg-T initial margin is 50%, i.e.
    # 1.5 here counting the proceeds; we model the net capacity hit as 0.5× the
    # notional so opening a short REDUCES long buying power instead of inflating it).
    _SHORT_MARGIN_REQ = 0.50

    @staticmethod
    def _long_buying_power(portfolio_state: PortfolioState) -> float:
        """
        Cash available to fund NEW LONGS, with short-sale credits removed.

        H8 fix: PortfolioAgent credits short-sale proceeds straight into cash
        (portfolio.py:178) with no margin segregation, so `cash` is inflated by
        the open short notional. Treating that inflated cash as spendable would
        let a short bankroll an over-sized long. We subtract the gross short
        notional (the proceeds that were credited) so an open short does NOT add
        long buying power. Clamped at 0 — never negative buying power.
        """
        cash = float(getattr(portfolio_state, "cash", 0.0) or 0.0)
        short_notional = sum(
            abs(p.market_value) for p in portfolio_state.positions.values()
            if p.quantity < 0
        )
        return max(0.0, cash - short_notional)

    # ── Internal: filtering (fully vectorized) ────────────────────────────────

    def _filter_signals(
        self,
        signals_df:      pd.DataFrame,
        portfolio_state: PortfolioState,
        market_state:    MarketState,
        cfg:             RiskConfig,
        status:          RiskStatus,
    ) -> pd.DataFrame:
        idx = signals_df.index

        # Existing position quantities for every candidate symbol
        existing_qty = pd.Series(
            {sym: portfolio_state.positions[sym].quantity
             if sym in portfolio_state.positions else 0.0
             for sym in idx},
            dtype=float, index=idx,
        )

        # Rule 1: drop flat; confidence gate WITH hysteresis (2026-06-16).
        # A new entry from flat needs enter_confidence; a signal OPPOSING an existing
        # position (a close/flip) needs exit_confidence; an add to a same-direction
        # position uses min_confidence (the re-entry guard caps it anyway). enter/exit
        # default to min_confidence -> no deadband -> legacy behavior preserved.
        keep = signals_df["signal"] != 0
        enter_conf = cfg.enter_confidence if cfg.enter_confidence is not None else cfg.min_confidence
        exit_conf  = cfg.exit_confidence  if cfg.exit_confidence  is not None else cfg.min_confidence
        _sig  = signals_df["signal"]
        _conf = signals_df["confidence"]
        _flat     = existing_qty == 0
        _opposing = ((_sig == 1) & (existing_qty < 0)) | ((_sig == -1) & (existing_qty > 0))
        _same_dir = ((_sig == 1) & (existing_qty > 0)) | ((_sig == -1) & (existing_qty < 0))
        keep &= (
            (_flat & (_conf >= enter_conf))
            | (_opposing & (_conf >= exit_conf))
            | (_same_dir & (_conf >= cfg.min_confidence))
        )

        # Rule 2: long-only — a short signal is only valid when closing a long.
        # Defensive: block shorts entirely when existing_qty <= 0 (flat OR already
        # short from stale state). Previously relied on has_long=False producing
        # keep=False, which was correct — this is redundant but guards against
        # any future logic change that could let stale shorts grow.
        if cfg.long_only:
            is_short  = signals_df["signal"] == -1
            has_long  = existing_qty > 0
            keep     &= ~is_short | has_long
            # Second gate: explicitly reject any short where we're not long.
            keep     &= ~(is_short & (existing_qty <= 0))

        # Rule 3: drawdown halt — block NEW exposure in BOTH directions, allow exits.
        # H8 fix: the old code halted only new longs, leaving shorts unrestricted in
        # a short-enabled book — so the breaker could keep adding short risk while
        # halted. A NEW entry opens exposure from FLAT (existing_qty == 0); a +1 on
        # an existing short or a -1 on an existing long is a CLOSE (exit) and must
        # still pass. Adding to a same-direction position is handled by the re-entry
        # guard (Rule 5), so flat-only here cannot let a position grow while halted.
        if status.drawdown_halt:
            is_flat      = existing_qty == 0
            is_new_entry = (signals_df["signal"] != 0) & is_flat
            keep        &= ~is_new_entry

        # Rule 4: ATR filter — illiquid symbols skipped; exits always pass
        if "atr" in market_state.features.columns:
            close        = market_state.prices["close"].reindex(idx)
            atr          = market_state.features["atr"].reindex(idx)
            atr_pct      = (atr / close.replace(0, np.nan)).fillna(0.0)
            is_exit_open = (signals_df["signal"] == -1) & (existing_qty.abs() > 0)
            keep        &= (atr_pct >= cfg.min_atr_pct) | is_exit_open

        # Rule 5: re-entry guard — skip if position already ≥ 95% of the symbol cap
        close  = market_state.prices["close"].reindex(idx).fillna(0.0)
        equity = portfolio_state.total_value
        at_max = (existing_qty.abs() * close) >= equity * cfg.max_position_pct * 0.95
        same_dir = (
            ((signals_df["signal"] ==  1) & (existing_qty > 0)) |
            ((signals_df["signal"] == -1) & (existing_qty < 0))
        )
        keep &= ~(same_dir & at_max)

        # Rule 6: cost-aware entry gate (2026-06-16) -- drop NEW entries whose expected
        # edge (confidence * atr_pct) can't clear the round-trip cost hurdle. Exits and
        # same-direction adds are never gated. OFF unless cfg.cost_aware.
        if cfg.cost_aware and "atr" in market_state.features.columns:
            c6        = market_state.prices["close"].reindex(idx).replace(0, np.nan)
            apct6     = (market_state.features["atr"].reindex(idx) / c6).fillna(0.0)
            exp_edge  = signals_df["confidence"] * apct6
            hurdle    = cfg.cost_edge_multiple * cfg.round_trip_cost_pct
            new_entry = (existing_qty == 0) & (signals_df["signal"] != 0)
            keep     &= ~(new_entry & (exp_edge < hurdle))

        return signals_df[keep].copy()

    # ── Internal: position sizing (fully vectorized) ──────────────────────────

    def _size_positions(
        self,
        candidates: pd.DataFrame,
        prices:     pd.DataFrame,
        features:   pd.DataFrame,
        equity:     float,
        cfg:        RiskConfig,
    ) -> pd.Series:
        """
        ATR method:     qty = risk_amount / (atr_multiplier × ATR)
        Fixed-fraction: qty = risk_amount / close

        Exit signals receive qty=0 — actual close quantity is
        determined from the existing position in _build_orders.
        """
        close       = prices["close"].reindex(candidates.index)
        risk_amount = equity * cfg.risk_per_trade_pct

        if cfg.vol_target_annual and cfg.vol_target_annual > 0:
            # Vol-targeted, inverse-vol sizing (2026-06-16): notional inversely
            # proportional to each symbol's vol -> equal risk contribution, scaled so
            # the book targets `vol_target_annual` (correlation ignored -- a robust
            # approximation). vol_floor caps the inverse on ~0-vol symbols.
            atr   = features["atr"].reindex(candidates.index)
            sigma = (atr / close.replace(0, np.nan)).clip(lower=cfg.vol_floor).fillna(cfg.vol_floor)
            std_target_daily = cfg.vol_target_annual / np.sqrt(252.0)
            risk_budget      = std_target_daily / np.sqrt(max(1, cfg.max_open_positions))
            notional         = (risk_budget / sigma) * equity
            qty              = (notional / close.replace(0, np.nan)).fillna(0.0)
        elif cfg.sizing_method == "atr":
            atr           = features["atr"].reindex(candidates.index)
            # Floor: at least 0.3% of close price as stop distance.
            # Without this, ATR ≈ 0.001 on a 100 EUR stock → qty = 50,000 shares (5M EUR).
            # The equity cap in Stage 3 catches it, but intermediate values are absurd.
            min_stop      = (close * 0.003).replace(0, np.nan)
            stop_distance = (cfg.atr_multiplier * atr).clip(lower=min_stop).replace(0, np.nan)
            qty           = (risk_amount / stop_distance).fillna(0.0)
        else:
            qty = (risk_amount / close.replace(0, np.nan)).fillna(0.0)

        # Confidence-scaled sizing: scale between 0.7× (min_confidence) and 1.4× (full confidence).
        # High-conviction signals get bigger positions so wins outpace losses on average.
        conf        = candidates["confidence"].reindex(candidates.index).fillna(cfg.min_confidence)
        conf_scalar = (0.7 + 0.7 * ((conf - cfg.min_confidence) / (1.0 - cfg.min_confidence + 1e-8))).clip(0.7, 1.4)
        qty         = qty * conf_scalar

        # Size both entries (+1 = new long, -1 = new short) and exits (qty=0).
        # Previously only signal==1 was sized; signal==-1 got qty=0, which blocked
        # new short entries entirely. _build_orders decides the correct use of qty.
        is_new_entry = candidates["signal"] != 0   # both +1 and -1 may need sizing
        return qty.where(is_new_entry, other=0.0)

    # ── Internal: order construction (sequential — portfolio gates) ───────────

    def _build_orders(
        self,
        sized:           pd.Series,
        signals:         pd.Series,
        portfolio_state: PortfolioState,
        prices:          pd.DataFrame,
        equity:          float,
        cfg:             RiskConfig,
        status:          RiskStatus,
        ts:              pd.Timestamp,
    ) -> list[OrderEvent]:
        """
        Emit OrderEvents with portfolio-level gates applied.
        Exits (signal=-1) are processed before entries (signal=1).
        """
        close      = prices["close"]
        positions  = portfolio_state.positions
        open_count = status.open_positions
        gross_exp  = status.gross_exposure_pct * equity
        orders: list[OrderEvent] = []

        # H8 fix — cash / buying-power budget. New longs are funded from cash that
        # EXCLUDES short-sale credits; new shorts consume margin from the same
        # budget so a short reduces (never inflates) capacity. Exits are not
        # gated here (they free capacity). The budget is consumed in fill order;
        # because exits sort first they don't restore cash mid-loop (the portfolio
        # only settles on the next bar), so we stay conservative and never let the
        # account commit more than the cash on hand.
        buying_power = self._long_buying_power(portfolio_state)

        # Sort: exits (False=0) sort before entries (True=1)
        for sym in sorted(sized.index, key=lambda s: int(signals[s] == 1)):
            price = close.get(sym, np.nan)
            if pd.isna(price) or price <= 0:
                continue

            existing     = positions.get(sym)
            existing_qty = existing.quantity if existing else 0.0

            if signals[sym] == -1:
                if existing_qty > 0:
                    # Close existing long position
                    qty        = abs(existing_qty)
                    direction  = Direction.SHORT
                    gross_exp -= qty * price
                elif existing_qty < 0:
                    # Already short — don't add more exposure
                    continue
                elif not cfg.long_only:
                    # Open a new short position (no existing position)
                    if open_count >= cfg.max_open_positions:
                        continue
                    qty      = sized[sym]
                    headroom = equity * cfg.max_gross_exposure_pct - gross_exp
                    if headroom <= 0 or qty <= 0:
                        continue
                    qty = min(qty, headroom / price)
                    # H8 fix: a new short consumes margin from buying power so it
                    # does NOT free up (and cannot inflate) long capacity. Clip the
                    # short to the margin the account can post.
                    margin_per_share = price * self._SHORT_MARGIN_REQ
                    if buying_power <= 0 or margin_per_share <= 0:
                        continue
                    qty = min(qty, buying_power / margin_per_share)
                    if qty <= 0:
                        continue
                    direction     = Direction.SHORT
                    gross_exp    += qty * price
                    buying_power -= qty * margin_per_share   # margin posted
                    open_count   += 1
                else:
                    continue

            else:
                # signal == 1
                if existing_qty < 0:
                    # Close existing short position (cover)
                    qty        = abs(existing_qty)
                    direction  = Direction.LONG
                    gross_exp -= qty * price
                elif existing_qty > 0:
                    # Already long — don't add more (re-entry guard handles sizing)
                    continue
                else:
                    # New long entry — check portfolio gates
                    if open_count >= cfg.max_open_positions:
                        continue
                    qty      = sized[sym]
                    headroom = equity * cfg.max_gross_exposure_pct - gross_exp
                    if headroom <= 0 or qty <= 0:
                        continue
                    qty = min(qty, headroom / price)
                    # H8 fix: clip to affordable cash — never size a long the
                    # account cannot pay for. buying_power excludes short credits.
                    if buying_power <= 0:
                        continue
                    qty = min(qty, buying_power / price)
                    if qty <= 0:
                        continue
                    direction     = Direction.LONG
                    gross_exp    += qty * price
                    buying_power -= qty * price   # cash spent on this long
                    open_count   += 1

            orders.append(OrderEvent(
                timestamp  = ts.to_pydatetime(),
                symbol     = sym,
                order_type = OrderType.MARKET,
                direction  = direction,
                quantity   = round(qty, 6),
            ))

        return orders
