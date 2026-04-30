# STATUS: COMPLETE (Session 5)
#
# Responsibilities:
#   - Capture every event that flows through a simulation bar
#   - Buffer rows in-memory; flush to Parquet on save() or at end of run
#   - Reload historical runs by date range via load_logs()
#
# Interface:
#   logger = LoggingAgent(log_dir="logs/run_01")
#   logger.log_step(t, prices_df, signals_df, orders, fills, portfolio_state)
#   logger.save()                                   # flush buffers → Parquet
#   dfs = logger.load_logs(from_date="2022-01-01")  # dict[str, DataFrame]
#
# Files written (one Parquet per table):
#   market.parquet    — timestamp, symbol, open, high, low, close, volume
#   signals.parquet   — timestamp, symbol, signal, confidence
#   orders.parquet    — timestamp, symbol, direction, quantity
#   fills.parquet     — timestamp, symbol, direction, quantity, fill_price, commission
#   portfolio.parquet — timestamp, cash, total_value, realised_pnl,
#                       unrealised_pnl, n_positions

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from core.events import FillEvent, OrderEvent, PortfolioState


class LoggingAgent:
    """
    Append-only event logger. Every simulation bar is recorded across
    five normalised tables. Parquet gives fast columnar reads for analysis.
    """

    _TABLES = ("market", "signals", "orders", "fills", "portfolio")

    def __init__(self, log_dir: str = "logs") -> None:
        self._log_dir = Path(log_dir)
        self._bufs: dict[str, list[dict]] = {t: [] for t in self._TABLES}

    # ── Main interface ────────────────────────────────────────────────────────

    def log_step(
        self,
        t:               pd.Timestamp,
        prices_df:       pd.DataFrame,     # index=symbol, cols=[open,high,low,close,volume]
        signals_df:      pd.DataFrame,     # index=symbol, cols=[signal, confidence]
        orders:          list[OrderEvent],
        fills:           list[FillEvent],
        portfolio_state: PortfolioState,
    ) -> None:
        """Append one bar's worth of events to the in-memory buffers."""
        ts = t.to_pydatetime() if hasattr(t, "to_pydatetime") else t

        # ── market snapshot ───────────────────────────────────────────────────
        for sym in prices_df.index:
            row = {"timestamp": ts, "symbol": sym}
            row.update(prices_df.loc[sym].to_dict())
            self._bufs["market"].append(row)

        # ── signals ───────────────────────────────────────────────────────────
        for sym in signals_df.index:
            self._bufs["signals"].append({
                "timestamp":  ts,
                "symbol":     sym,
                "signal":     int(signals_df.at[sym, "signal"]),
                "confidence": float(signals_df.at[sym, "confidence"]),
            })

        # ── orders ────────────────────────────────────────────────────────────
        for o in orders:
            self._bufs["orders"].append({
                "timestamp": ts,
                "symbol":    o.symbol,
                "direction": o.direction.value,
                "quantity":  o.quantity,
            })

        # ── fills ─────────────────────────────────────────────────────────────
        for f in fills:
            self._bufs["fills"].append({
                "timestamp":  ts,
                "symbol":     f.symbol,
                "direction":  f.direction.value,
                "quantity":   f.quantity,
                "fill_price": f.fill_price,
                "commission": f.commission,
            })

        # ── portfolio snapshot (one row per bar) ──────────────────────────────
        positions = portfolio_state.positions
        unrealised = sum(p.unrealised_pnl for p in positions.values())
        self._bufs["portfolio"].append({
            "timestamp":     ts,
            "cash":          portfolio_state.cash,
            "total_value":   portfolio_state.total_value,
            "realised_pnl":  portfolio_state.realised_pnl,
            "unrealised_pnl": unrealised,
            "n_positions":   len(positions),
        })

    def save(self) -> None:
        """
        Flush all in-memory buffers to Parquet files.
        Creates log_dir if it does not exist.
        Appends to existing files when called mid-run (e.g. crash recovery).
        """
        self._log_dir.mkdir(parents=True, exist_ok=True)

        for table, rows in self._bufs.items():
            if not rows:
                continue
            new_df  = pd.DataFrame(rows)
            fpath   = self._log_dir / f"{table}.parquet"

            if fpath.exists():
                existing = pd.read_parquet(fpath)
                combined = pd.concat([existing, new_df], ignore_index=True)
            else:
                combined = new_df

            combined.to_parquet(fpath, index=False)

        # Clear buffers after a successful write
        self._bufs = {t: [] for t in self._TABLES}

    def load_logs(
        self,
        from_date: Optional[str] = None,
        to_date:   Optional[str] = None,
    ) -> dict[str, pd.DataFrame]:
        """
        Load all five tables, optionally filtered by date range.
        Falls back to in-memory buffers if Parquet files have not been
        written yet (e.g. mid-run inspection).

        Returns dict with keys: market, signals, orders, fills, portfolio.
        """
        result: dict[str, pd.DataFrame] = {}
        for table in self._TABLES:
            fpath = self._log_dir / f"{table}.parquet"
            if fpath.exists():
                df = pd.read_parquet(fpath)
            else:
                # Fall back to whatever is buffered in memory
                df = pd.DataFrame(self._bufs[table])

            if not df.empty and (from_date or to_date):
                df = self._filter_dates(df, from_date, to_date)

            result[table] = df

        return result

    # ── Internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _filter_dates(
        df:        pd.DataFrame,
        from_date: Optional[str],
        to_date:   Optional[str],
    ) -> pd.DataFrame:
        if "timestamp" not in df.columns:
            return df
        ts   = pd.to_datetime(df["timestamp"])
        mask = pd.Series(True, index=df.index)
        if from_date:
            mask &= ts >= pd.Timestamp(from_date)
        if to_date:
            mask &= ts <= pd.Timestamp(to_date)
        return df[mask].reset_index(drop=True)
