# STATUS: COMPLETE (Session 4)
#
# Responsibilities:
#   - Pull equity curve + trade log from PortfolioAgent
#   - Compute all performance metrics from scratch using numpy (no scipy)
#   - Produce a typed MetricsReport dataclass
#   - Serialise to JSON and human-readable summary string
#
# Data flow:
#   PortfolioAgent._equity_history  ──►  equity_curve (pd.Series)
#   PortfolioAgent._closed_trades   ──►  trade log (list[dict])
#   PortfolioAgent.initial_equity   ──►  denominator for total return
#                                         └─► MetricsAgent.compute_all()
#                                                   └─► MetricsReport
#
# Interface:
#   agent  = MetricsAgent(risk_free_rate=0.03)
#   report = agent.compute_all(portfolio_agent)
#   print(agent.to_summary(report))
#   json_str = agent.to_json(report)

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from agents.portfolio import PortfolioAgent


# ── Metrics Report ────────────────────────────────────────────────────────────

@dataclass
class MetricsReport:
    """All computed performance metrics in one typed container."""
    total_return:      float   # (final − initial) / initial
    annualised_return: float   # CAGR over the backtest period
    sharpe_ratio:      float   # annualised Sharpe (excess return / volatility)
    max_drawdown:      float   # largest peak-to-trough decline (negative number)
    win_rate:          float   # fraction of closing fills with positive P&L
    num_trades:        int     # total number of closing fills
    avg_holding_days:  float   # mean calendar days between entry and exit
    computed_at:       str     # ISO-8601 timestamp of computation


# ── Metrics Agent ─────────────────────────────────────────────────────────────

class MetricsAgent:
    """
    Stateless computation engine for portfolio performance metrics.

    All arithmetic uses numpy — no scipy, no external stats libraries.

    Formulas
    --------
    Daily return:      r_t = (E_t − E_{t-1}) / E_{t-1}
    Excess return:     e_t = r_t − rf_period,
                       where rf_period = (1 + rf_annual)^(1/periods_per_year) − 1
    Sharpe (annual):   mean(e) / std(e, ddof=1) × √periods_per_year
                       (explicit rf, ddof=1, explicit annualization — the single
                        canonical convention shared with backtest_compare; H5)
    Max drawdown:      min( (E_t − peak_t) / peak_t )   over all t
    CAGR:              (E_final / E_initial)^(252 / N) − 1
    Win rate:          #(realized_pnl > 0) / #closed_trades
    Avg hold (days):   mean(exit_date − entry_date) per closed trade
    """

    def __init__(self, risk_free_rate: float = 0.03) -> None:
        self._rf = risk_free_rate   # annual

    # ── Public interface ──────────────────────────────────────────────────────

    def compute_all(self, portfolio: "PortfolioAgent") -> MetricsReport:
        """
        Pull data from portfolio and compute every metric.
        Safe to call at any point during or after the simulation.
        """
        equity = np.asarray(portfolio.equity_curve.values, dtype=float)
        trades = portfolio.closed_trades

        total_ret      = self._total_return(equity, portfolio.initial_equity)
        ann_ret        = self._cagr(equity, portfolio.initial_equity)
        sharpe         = self._sharpe(equity)
        max_dd         = self._max_drawdown(equity)
        win_rate, n    = self._win_rate(trades)
        avg_hold       = self._avg_holding_days(trades)

        return MetricsReport(
            total_return      = total_ret,
            annualised_return = ann_ret,
            sharpe_ratio      = sharpe,
            max_drawdown      = max_dd,
            win_rate          = win_rate,
            num_trades        = n,
            avg_holding_days  = avg_hold,
            computed_at       = datetime.utcnow().isoformat(timespec="seconds"),
        )

    def to_json(self, report: MetricsReport) -> str:
        """Serialise MetricsReport to a formatted JSON string."""
        return json.dumps(asdict(report), indent=2)

    def to_summary(self, report: MetricsReport) -> str:
        """Human-readable single-page performance summary."""
        dd   = report.max_drawdown
        sign = lambda v: f"+{v:.2%}" if v >= 0 else f"{v:.2%}"
        lines = [
            "=" * 42,
            "  Performance Report",
            "=" * 42,
            f"  Total Return       {sign(report.total_return):>10}",
            f"  Ann. Return (CAGR) {sign(report.annualised_return):>10}",
            f"  Sharpe Ratio       {report.sharpe_ratio:>10.3f}",
            f"  Max Drawdown       {dd:>10.2%}",
            f"  Win Rate           {report.win_rate:>10.1%}  ({report.num_trades} trades)",
            f"  Avg Holding        {report.avg_holding_days:>9.1f}d",
            f"  Computed at        {report.computed_at}",
            "=" * 42,
        ]
        return "\n".join(lines)

    # ── Metric implementations (numpy only) ───────────────────────────────────

    @staticmethod
    def _total_return(equity: np.ndarray, initial: float) -> float:
        if len(equity) == 0 or initial <= 0:
            return 0.0
        return float(equity[-1] / initial) - 1.0

    @staticmethod
    def _cagr(equity: np.ndarray, initial: float) -> float:
        """
        CAGR = (E_final / E_initial)^(252 / N) − 1

        Uses the number of recorded bars as a proxy for trading days.
        """
        n = len(equity)
        if n < 2 or initial <= 0 or equity[-1] <= 0:
            return 0.0
        years = n / 252.0
        return float((equity[-1] / initial) ** (1.0 / years)) - 1.0

    # The ONE canonical Sharpe convention for the whole engine (H5, audit
    # 2026-06-15). Every reported/ranked Sharpe — MetricsReport, PortfolioAgent
    # metrics, and scripts/backtest_compare — must go through this method so the
    # numbers are self-consistent. The convention, stated explicitly so it can
    # never silently drift again:
    #   * EXCESS return  : daily_return − rf_daily, where
    #                      rf_daily = (1 + rf_annual)^(1/periods_per_year) − 1
    #   * dispersion     : SAMPLE std (ddof=1), not population std (ddof=0)
    #   * annualization  : × √periods_per_year (explicit, not hard-coded √252)
    # Daily backtests pass periods_per_year=252 (the default); intraday/hourly
    # runs pass the realized bars/year so annualization isn't biased by a guess.
    _SHARPE_DDOF = 1   # sample standard deviation — named so the convention is greppable

    def _sharpe(self, equity: np.ndarray,
                periods_per_year: float = 252.0) -> float:
        """
        Annualised Sharpe ratio from equity readings (one reading per bar).

        rf_period = (1 + rf_annual)^(1/periods_per_year) − 1
        excess    = period_return − rf_period
        sharpe    = mean(excess) / std(excess, ddof=1) × √periods_per_year

        `periods_per_year` defaults to 252 (daily) and MUST equal the actual
        sampling frequency of `equity` for the annualization to be correct.
        """
        if len(equity) < 2 or periods_per_year <= 0:
            return 0.0
        returns   = np.diff(equity) / equity[:-1]
        rf_period = (1.0 + self._rf) ** (1.0 / periods_per_year) - 1.0
        excess    = returns - rf_period
        std       = float(np.std(excess, ddof=self._SHARPE_DDOF))
        if std < 1e-12:
            return 0.0
        return float(np.mean(excess) / std * math.sqrt(periods_per_year))

    @staticmethod
    def _max_drawdown(equity: np.ndarray) -> float:
        """
        Max drawdown = min over all t of (E_t − peak_t) / peak_t

        Returns a negative number (e.g. −0.15 means −15% drawdown).
        Returns 0.0 if the equity never falls below its running peak.
        """
        if len(equity) < 2:
            return 0.0
        peak      = np.maximum.accumulate(equity)
        # Guard against zero peak at the very start
        safe_peak = np.where(peak > 0, peak, np.nan)
        drawdown  = (equity - safe_peak) / safe_peak
        finite    = drawdown[np.isfinite(drawdown)]
        return float(finite.min()) if len(finite) > 0 else 0.0

    @staticmethod
    def _win_rate(trades: list[dict]) -> tuple[float, int]:
        """
        Returns (win_rate, n_trades).
        A trade is a 'win' if realized_pnl > 0 (after fees).
        """
        if not trades:
            return 0.0, 0
        pnl_values = np.array([t["realized_pnl"] for t in trades], dtype=float)
        winners    = int(np.sum(pnl_values > 0))
        return float(winners / len(trades)), len(trades)

    @staticmethod
    def _avg_holding_days(trades: list[dict]) -> float:
        """Mean calendar days between entry_time and exit_time across all trades."""
        if not trades:
            return 0.0
        days = np.array(
            [(t["exit_time"] - t["entry_time"]).total_seconds() / 86_400.0
             for t in trades],
            dtype=float,
        )
        return float(np.mean(days))
