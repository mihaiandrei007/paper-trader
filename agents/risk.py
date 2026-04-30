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

    def reset(self) -> None:
        """Reset HWM and halt state. Call between independent backtest episodes."""
        self._peak_equity = self._initial_equity
        self._halt_bars   = 0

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
        if signals_df.empty:
            return []

        equity = portfolio_state.total_value

        # Drawdown cooldown recovery: after HALT_COOLDOWN consecutive bars in halt,
        # reset the HWM to current equity so trading can resume — but never below
        # the HWM floor, so catastrophic drawdowns still halt trading permanently.
        current_dd = (self._peak_equity - equity) / self._peak_equity if self._peak_equity > 0 else 0.0
        if current_dd > cfg.max_drawdown_pct:
            self._halt_bars += 1
            if self._halt_bars >= self._HALT_COOLDOWN:
                floor = self._initial_equity * self._HWM_FLOOR_PCT
                self._peak_equity = max(equity, floor)   # accept loss but never below floor
                self._halt_bars   = 0
        else:
            # Drawdown recovered — reset counter, update HWM if new high
            self._halt_bars   = 0
            self._peak_equity = max(self._peak_equity, equity)

        status   = self._compute_status(portfolio_state, cfg)
        prices   = market_state.prices
        features = market_state.features

        # Stage 1 — filter (all vectorized)
        candidates = self._filter_signals(signals_df, portfolio_state, market_state, cfg, status)
        if candidates.empty:
            return []

        # Stage 2 — size entries; exits get qty=0 here, filled from position in Stage 4
        sized = self._size_positions(candidates, prices, features, equity, cfg)

        # Stage 3 — per-symbol equity cap (entries only, vectorized).
        # Use sized > 0 rather than signal == 1: exits already have qty=0 from
        # _size_positions, so this correctly caps both new longs AND new shorts.
        close    = prices["close"].reindex(sized.index)
        cap_qty  = (equity * cfg.max_position_pct) / close.replace(0, np.nan)
        is_entry = sized > 0
        sized    = sized.where(~is_entry, other=sized.clip(upper=cap_qty))

        # Stage 4 — portfolio-level gates + emit OrderEvents (sequential)
        return self._build_orders(
            sized, candidates["signal"], portfolio_state,
            prices, equity, cfg, status, market_state.timestamp,
        )

    def check_portfolio_limits(self, portfolio_state: PortfolioState) -> RiskStatus:
        """Return current risk metrics without modifying any state."""
        return self._compute_status(portfolio_state, self._config)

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

        # Rule 1: drop flat and low-confidence
        keep  = signals_df["signal"] != 0
        keep &= signals_df["confidence"] >= cfg.min_confidence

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

        # Rule 3: drawdown halt — block new long entries, allow exits
        if status.drawdown_halt:
            is_new_long = (signals_df["signal"] == 1) & (existing_qty <= 0)
            keep       &= ~is_new_long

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

        if cfg.sizing_method == "atr":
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
                    if qty <= 0:
                        continue
                    direction  = Direction.SHORT
                    gross_exp += qty * price
                    open_count += 1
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
                    if qty <= 0:
                        continue
                    direction  = Direction.LONG
                    gross_exp += qty * price
                    open_count += 1

            orders.append(OrderEvent(
                timestamp  = ts.to_pydatetime(),
                symbol     = sym,
                order_type = OrderType.MARKET,
                direction  = direction,
                quantity   = round(qty, 6),
            ))

        return orders
