# STATUS: COMPLETE (Session 4)
#
# Responsibilities:
#   - Single source of truth for cash, positions, and P&L
#   - Update positions on every FillEvent (on_fill)
#   - Re-price all open positions on every bar (on_market) — vectorized
#   - Track realised P&L (closed), unrealised P&L (open), equity curve
#   - Record closed-trade log for win-rate and holding-time analysis
#
# Interface:
#   agent = PortfolioAgent(initial_cash=100_000.0)
#   agent.on_fill(fill_event)              # after every broker fill
#   agent.on_market(timestamp, prices_df)  # once per bar — re-prices & logs equity
#   agent.get_state() -> PortfolioState    # immutable snapshot for other agents
#   agent.get_metrics() -> dict            # delegates to MetricsAgent
#
# Position accounting:
#   Buying  — increases qty; weighted-average cost updated.
#   Selling — decreases qty; books realised P&L = qty × (price − avg_cost).
#   Shorts  — qty negative; avg_cost is the short-entry price.
#   Flip    — position changes sign: full old side closed, new side opened at fill price.
#   Partial close — avg_cost of remaining qty is UNCHANGED.

from __future__ import annotations

from datetime import datetime, timezone
import pandas as pd

from core.events import Direction, FillEvent, PortfolioState, Position


class PortfolioAgent:
    """
    Maintains cash, open positions, realised P&L, and an equity curve.

    Data exposed to MetricsAgent (read-only properties):
        .initial_equity  — float: starting cash
        .equity_curve    — pd.Series(index=timestamp, values=total_value)
        .closed_trades   — list[dict] with keys:
                           symbol, entry_time, exit_time, closed_qty, realized_pnl
    """

    def __init__(
        self,
        initial_cash:   float = 100_000.0,
        risk_free_rate: float = 0.03,       # annual; forwarded to MetricsAgent
    ) -> None:
        self._initial_cash    = initial_cash
        self._risk_free_rate  = risk_free_rate
        self._cash:           float               = initial_cash
        self._positions:      dict[str, Position] = {}
        self._realised_pnl:   float               = 0.0
        self._timestamp:      datetime            = datetime.now(timezone.utc)

        # ── history ──────────────────────────────────────────────────────────
        # Appended once per bar in on_market(); drives the equity curve.
        self._equity_history: list[tuple[datetime, float]] = []

        # One record per closing fill — used for win-rate / holding-time.
        self._closed_trades:  list[dict] = []

        # Tracks when each symbol's current position was first opened.
        self._entry_times:    dict[str, datetime] = {}

    # ── Public interface ──────────────────────────────────────────────────────

    def on_fill(self, fill: FillEvent) -> None:
        """Update cash and positions after a confirmed broker fill."""
        self._timestamp = fill.timestamp
        self._update_position(fill)

    def on_market(self, timestamp: pd.Timestamp, prices_df: pd.DataFrame) -> None:
        """
        Re-price every open position from the latest close prices, then
        snapshot total equity into the history log.
        Called once per bar by the Engine after all fills are processed.
        """
        self._timestamp = timestamp.to_pydatetime() if hasattr(timestamp, "to_pydatetime") else timestamp

        # Vectorized re-pricing: only symbols present in today's bar
        if "close" in prices_df.columns:
            close_prices = prices_df["close"]
            for sym, pos in self._positions.items():
                if sym in close_prices.index:
                    pos.current_price = float(close_prices.at[sym])

        self._equity_history.append((self._timestamp, self._total_value()))

    def get_state(self) -> PortfolioState:
        """
        Return an immutable snapshot of the portfolio.
        Positions are deep-copied so callers cannot mutate internal state.
        """
        positions_copy = {
            sym: Position(sym, p.quantity, p.avg_cost, p.current_price)
            for sym, p in self._positions.items()
        }
        return PortfolioState(
            timestamp    = self._timestamp,
            cash         = self._cash,
            positions    = positions_copy,
            realised_pnl = self._realised_pnl,
            total_value  = self._total_value(),
        )

    def get_metrics(self) -> dict:
        """
        Return the five headline metrics by delegating to MetricsAgent.
        Lazy import breaks the portfolio ↔ performance circular dependency.
        """
        from agents.performance import MetricsAgent   # lazy — avoids circular import
        report = MetricsAgent(self._risk_free_rate).compute_all(self)
        return {
            "total_return": report.total_return,
            "sharpe_ratio": report.sharpe_ratio,
            "max_drawdown": report.max_drawdown,
            "win_rate":     report.win_rate,
            "num_trades":   report.num_trades,
        }

    # ── Read-only data exposed to MetricsAgent ────────────────────────────────

    @property
    def initial_equity(self) -> float:
        return self._initial_cash

    @property
    def equity_curve(self) -> pd.Series:
        """Total portfolio value over time. Index = datetime, values = EUR."""
        if not self._equity_history:
            return pd.Series(dtype=float, name="equity")
        timestamps, values = zip(*self._equity_history)
        return pd.Series(list(values), index=list(timestamps), name="equity")

    @property
    def closed_trades(self) -> list[dict]:
        """Copy of the closed-trade log. Do not mutate."""
        return list(self._closed_trades)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _total_value(self) -> float:
        return self._cash + sum(p.market_value for p in self._positions.values())

    # Epsilon used consistently for flat-vs-open position detection.
    # Avoids both exact float equality and dust-accumulation issues.
    _QTY_EPS = 1e-9

    def _update_position(self, fill: FillEvent) -> None:
        """
        Core double-entry accounting.  Handles all eight position transitions:

          flat  → long        flat  → short
          long  → longer      short → shorter
          long  → flat        short → flat
          long  → short flip  short → long flip
        """
        sym      = fill.symbol
        qty      = fill.quantity       # always positive magnitude
        price    = fill.fill_price
        comm     = fill.commission
        is_buy   = (fill.direction == Direction.LONG)

        # ── Input validation — reject malformed fills explicitly ──────────────
        # Without these guards, zero-qty fills divide by zero in weighted-average
        # updates, and NaN prices poison the cash balance silently.
        if qty is None or not (qty > 0):
            return   # zero or negative quantity — skip
        if price is None or not (price > 0) or price != price:  # NaN-safe
            return
        if comm is None or comm != comm:   # NaN-safe
            comm = 0.0

        # Cash settlement (commission always deducted)
        if is_buy:
            self._cash -= qty * price + comm
        else:
            self._cash += qty * price - comm

        existing = self._positions.get(sym)
        old_qty  = existing.quantity if existing else 0.0
        old_avg  = existing.avg_cost if existing else 0.0

        if is_buy:
            self._handle_buy(sym, qty, price, comm, old_qty, old_avg, fill.timestamp)
        else:
            self._handle_sell(sym, qty, price, comm, old_qty, old_avg, fill.timestamp)

    def _handle_buy(
        self,
        sym:   str,
        qty:   float,
        price: float,
        comm:  float,
        old_qty: float,
        old_avg: float,
        ts:    datetime,
    ) -> None:
        if old_qty >= -self._QTY_EPS:
            # ── Adding to long (or opening a new long from flat) ──────────────
            # Entry commission is embedded into avg_cost (cost basis incl. the
            # buy-side friction) so a later close books friction-inclusive PnL,
            # consistent with the flip path (H9). comm_per_sh = comm / qty.
            new_qty     = old_qty + qty
            comm_per_sh = (comm / qty) if qty > self._QTY_EPS else 0.0
            entry_price = price + comm_per_sh
            if abs(old_qty) < self._QTY_EPS:
                new_avg = entry_price
                self._entry_times[sym] = ts
            else:
                # Guard against near-zero denominator (shouldn't happen for
                # same-sign buys, but defensive).
                if new_qty < self._QTY_EPS:
                    new_avg = entry_price
                else:
                    new_avg = (old_qty * old_avg + qty * entry_price) / new_qty
            self._set_position(sym, new_qty, new_avg, price)

        else:
            # ── Covering a short ──────────────────────────────────────────────
            close_qty = min(qty, abs(old_qty))
            # Pro-rata commission allocation: the portion of the fill that CLOSES
            # the short gets charged its share of commission; the opening portion
            # (on a flip) embeds its share into the new long's avg_cost so future
            # P&L correctly reflects entry friction.
            close_comm = comm * (close_qty / qty) if qty > 0 else 0.0
            open_comm  = comm - close_comm
            pnl        = close_qty * (old_avg - price) - close_comm
            self._book_trade(sym, pnl, close_qty, ts)

            new_qty = old_qty + qty   # approaches zero then goes positive on flip

            if abs(new_qty) < self._QTY_EPS:
                # Fully covered — position gone
                self._positions.pop(sym, None)
                self._entry_times.pop(sym, None)
            elif new_qty < 0:
                # Partially covered — still short, avg_cost unchanged
                self._set_position(sym, new_qty, old_avg, price)
            else:
                # Flipped to long — embed opening commission into new avg_cost
                remaining    = qty - close_qty
                comm_per_sh  = (open_comm / remaining) if remaining > self._QTY_EPS else 0.0
                self._entry_times[sym] = ts
                self._set_position(sym, remaining, price + comm_per_sh, price)

    def _handle_sell(
        self,
        sym:   str,
        qty:   float,
        price: float,
        comm:  float,
        old_qty: float,
        old_avg: float,
        ts:    datetime,
    ) -> None:
        if old_qty <= self._QTY_EPS:
            # ── Adding to short (or opening a new short from flat) ───────────
            # Entry commission is embedded into avg_cost: for a short, friction
            # LOWERS the effective entry price so a later cover books
            # friction-inclusive PnL = qty × (entry_after_cost − cover) − exit,
            # consistent with the flip path (H9). comm_per_sh = comm / qty.
            new_qty     = old_qty - qty
            comm_per_sh = (comm / qty) if qty > self._QTY_EPS else 0.0
            entry_price = price - comm_per_sh
            if abs(old_qty) < self._QTY_EPS:
                new_avg = entry_price
                self._entry_times[sym] = ts
            else:
                # Weighted average entry price for the growing short.
                denom = abs(new_qty)
                new_avg = (abs(old_qty) * old_avg + qty * entry_price) / denom \
                          if denom > self._QTY_EPS else entry_price
            self._set_position(sym, new_qty, new_avg, price)

        else:
            # ── Closing / reducing a long ─────────────────────────────────────
            close_qty = min(qty, old_qty)
            # Pro-rata commission on the closing portion (see buy path above).
            close_comm = comm * (close_qty / qty) if qty > 0 else 0.0
            open_comm  = comm - close_comm
            pnl        = close_qty * (price - old_avg) - close_comm
            self._book_trade(sym, pnl, close_qty, ts)

            new_qty = old_qty - qty

            if abs(new_qty) < self._QTY_EPS:
                # Fully closed — position gone
                self._positions.pop(sym, None)
                self._entry_times.pop(sym, None)
            elif new_qty > 0:
                # Partially closed — still long, avg_cost unchanged
                self._set_position(sym, new_qty, old_avg, price)
            else:
                # Flipped to short — subtract opening commission from avg_cost
                # so later cover PnL = (entry_price_after_cost - cover_price) × qty
                # correctly reflects commission friction at entry.
                remaining    = qty - close_qty
                comm_per_sh  = (open_comm / remaining) if remaining > self._QTY_EPS else 0.0
                self._entry_times[sym] = ts
                self._set_position(sym, -remaining, price - comm_per_sh, price)

    def _set_position(
        self, sym: str, qty: float, avg_cost: float, current_price: float
    ) -> None:
        self._positions[sym] = Position(sym, qty, avg_cost, current_price)

    def _book_trade(
        self, sym: str, pnl: float, closed_qty: float, exit_time: datetime
    ) -> None:
        """Accumulate realised P&L and append a trade record."""
        self._realised_pnl += pnl
        self._closed_trades.append({
            "symbol":       sym,
            "entry_time":   self._entry_times.get(sym, exit_time),
            "exit_time":    exit_time,
            "closed_qty":   closed_qty,
            "realized_pnl": pnl,
        })
