# STATUS: COMPLETE (Session 5)
#
# Responsibilities:
#   - Wire all agents together from a single RunConfig
#   - Drive the canonical 7-step bar loop for both Backtest and Live modes
#   - The step sequence is IDENTICAL in both modes — only the loop
#     termination condition differs (has_next() vs stop flag)
#
# Interface:
#   cfg   = RunConfig(symbols=[...], n_bars=504, log_dir="logs/run_01")
#   orch  = OrchestratorAgent()
#   report = orch.run_backtest(cfg)          # returns MetricsReport
#   orch.run_live_paper(cfg)                 # runs until orch.stop() called
#
# Mode switch (the only branching between Backtest and Live):
#
#   run_backtest:   while mda.has_next():  _step()
#   run_live_paper: while not _stop:
#                       if mda.has_next(): _step()
#                       else:              sleep(cfg.live_bar_interval)

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd

from agents.broker       import ExecutionAgent, FixedBpsSlippage, PercentageFeeModel
from agents.logging_agent import LoggingAgent
from agents.market_data  import (HistoricalBackend, MarketDataAgent,
                                  SimulatedLiveBackend)
from agents.performance  import MetricsAgent, MetricsReport
from agents.portfolio    import PortfolioAgent
from agents.risk         import RiskConfig, RiskManagementAgent, MarketState
from agents.signal_agent import SignalAgent, SMACrossoverStrategy
from config.settings     import Settings


# ── Run Configuration ─────────────────────────────────────────────────────────

@dataclass
class RunConfig:
    """
    Single object that fully describes a simulation run.
    Pass it to run_backtest() or run_live_paper().
    """

    # ── Universe & data ───────────────────────────────────────────────────────
    symbols:     list[str]              = field(default_factory=list)
    n_bars:      int                    = 504        # ~2 trading years
    start_date:  str                    = "2022-01-03"
    seed:        int                    = 42
    # Set data_path to load real CSV/Parquet files; None → GBM simulation
    data_path:   Optional[str]          = None
    data_mode:   str                    = "per_symbol"   # "per_symbol" | "wide"

    # ── Capital ───────────────────────────────────────────────────────────────
    initial_cash:     float             = 100_000.0
    risk_free_rate:   float             = 0.03

    # ── Risk ──────────────────────────────────────────────────────────────────
    # Set risk_config_path to load from YAML; None → RiskConfig defaults
    risk_config_path: Optional[str]     = None

    # ── Execution frictions ───────────────────────────────────────────────────
    slippage_bps:              float    = 5.0
    commission_bps:            float    = 10.0
    max_volume_participation:  float    = 0.10

    # ── Output ────────────────────────────────────────────────────────────────
    log_dir:  str   = "logs"
    verbose:  bool  = True

    # ── Live mode only ────────────────────────────────────────────────────────
    live_bar_interval: float            = 60.0   # seconds to sleep when no new bar


# ── Orchestrator Agent ────────────────────────────────────────────────────────

class OrchestratorAgent:
    """
    Wires every agent together and drives the simulation loop.

    Canonical step order (7 steps, identical for Backtest and Live):
      1. MarketDataAgent.next_step()          → ts, prices_df, features_df
      2. PortfolioAgent.get_state()           → portfolio_state
      3. SignalAgent.generate_signals()       → signals_df
      4. RiskManagementAgent.apply_risk()     → orders
      5. ExecutionAgent.simulate_execution()  → fills
      6. PortfolioAgent.on_fill() × fills
         PortfolioAgent.on_market()
      7. LoggingAgent.log_step()

    Mode switch lives ONLY in the loop condition — not inside _step().
    """

    def __init__(self) -> None:
        # Agent refs — populated by _build(); None until a run starts
        self._mda:       Optional[MarketDataAgent]       = None
        self._signals:   Optional[SignalAgent]            = None
        self._risk:      Optional[RiskManagementAgent]   = None
        self._exec:      Optional[ExecutionAgent]         = None
        self._portfolio: Optional[PortfolioAgent]         = None
        self._logger:    Optional[LoggingAgent]           = None
        self._stop:      bool                             = False
        self._bar_count: int                              = 0
        # Orders sized on bar T execute on bar T+1 (no same-bar lookahead).
        self._pending_orders: list                        = []

    # ── Public interface ──────────────────────────────────────────────────────

    def run_backtest(self, config: RunConfig) -> MetricsReport:
        """
        Run the simulation to completion over all available bars.
        Blocks until finished, then returns a MetricsReport.
        """
        self._build(config)
        self._print(config, "Starting backtest …")

        while self._mda.has_next():
            self._step()

        return self._finish(config)

    def run_live_paper(self, config: RunConfig) -> None:
        """
        Run indefinitely until stop() is called.
        Sleeps live_bar_interval seconds when no new bar is available.
        In simulation mode this happens once the GBM data is exhausted.
        """
        self._build(config)
        self._stop = False
        self._print(config, "Starting live paper trading … (call stop() to halt)")

        while not self._stop:
            if self._mda.has_next():
                self._step()
            else:
                time.sleep(config.live_bar_interval)

        self._finish(config)

    def stop(self) -> None:
        """Signal live_paper mode to exit after the current bar completes."""
        self._stop = True

    # ── Internal: setup / teardown ────────────────────────────────────────────

    def _build(self, config: RunConfig) -> None:
        """Instantiate every agent from RunConfig. Called once per run."""
        settings = Settings(
            initial_cash              = config.initial_cash,
            risk_free_rate            = config.risk_free_rate,
            slippage_bps              = config.slippage_bps,
            commission_pct            = config.commission_bps / 10_000,
            max_volume_participation  = config.max_volume_participation,
        )

        # ── Data backend ──────────────────────────────────────────────────────
        if config.data_path:
            backend = HistoricalBackend(
                path=config.data_path,
                mode=config.data_mode,
                symbols=config.symbols or None,
            )
        else:
            backend = SimulatedLiveBackend(
                symbols = config.symbols,
                n_bars  = config.n_bars,
                start   = config.start_date,
                seed    = config.seed,
            )

        self._mda = MarketDataAgent(backend, settings)
        self._mda.load()

        # ── Strategy & signals ────────────────────────────────────────────────
        self._signals = SignalAgent(
            SMACrossoverStrategy(
                rsi_overbought = settings.rsi_overbought,
                rsi_oversold   = settings.rsi_oversold,
                max_gap_pct    = settings.max_gap_pct,
            )
        )

        # ── Risk ──────────────────────────────────────────────────────────────
        if config.risk_config_path and Path(config.risk_config_path).exists():
            risk_cfg = RiskConfig.from_yaml(config.risk_config_path)
        else:
            risk_cfg = RiskConfig.from_settings(settings)

        self._risk = RiskManagementAgent(risk_cfg, initial_equity=config.initial_cash)

        # ── Execution ─────────────────────────────────────────────────────────
        self._exec = ExecutionAgent(
            slippage_model           = FixedBpsSlippage(config.slippage_bps),
            fee_model                = PercentageFeeModel(config.commission_bps),
            max_volume_participation = config.max_volume_participation,
        )

        # ── Portfolio & logging ───────────────────────────────────────────────
        self._portfolio = PortfolioAgent(
            initial_cash   = config.initial_cash,
            risk_free_rate = config.risk_free_rate,
        )
        self._logger    = LoggingAgent(log_dir=config.log_dir)
        self._bar_count = 0
        self._pending_orders = []   # reset the one-bar execution-delay buffer

    def _finish(self, config: RunConfig) -> MetricsReport:
        """Save logs, compute and (optionally) print the metrics report."""
        self._logger.save()
        report = MetricsAgent(config.risk_free_rate).compute_all(self._portfolio)
        if config.verbose:
            self._print(config, f"Completed {self._bar_count} bars.")
            print(MetricsAgent(config.risk_free_rate).to_summary(report))
        return report

    # ── Internal: canonical step (identical for both modes) ───────────────────

    def _step(self) -> None:
        """
        Execute one bar through the full agent pipeline.
        This method is called by both run_backtest and run_live_paper —
        the loop condition is the ONLY difference between the two modes.
        """
        # 1. Advance market data to THIS bar.
        ts, prices_df, features_df = self._mda.next_step()

        # 2. Execute orders pending from the PREVIOUS bar at THIS bar's open
        #    (no same-bar lookahead). Mirrors scripts/backtest_compare.py.
        fills = (self._exec.simulate_execution(self._pending_orders, prices_df)
                 if self._pending_orders else [])
        for fill in fills:
            self._portfolio.on_fill(fill)

        # 3. Mark the portfolio to THIS bar.
        self._portfolio.on_market(ts, prices_df)

        # 4. Current portfolio state, reflecting this bar's fills and marks.
        state = self._portfolio.get_state()

        # 5. Generate signals from THIS bar's features.
        signals_df = self._signals.generate_signals(ts, features_df, state)

        # 6. Risk layer: filter and size -> orders to execute on the NEXT bar.
        mstate = MarketState(timestamp=ts, prices=prices_df, features=features_df)
        orders = self._risk.apply_risk(signals_df, state, mstate)
        self._pending_orders = orders

        # 7. Log this bar: `fills` settled the previous bar's orders; `orders`
        #    are the fresh intents queued for the next bar.
        self._logger.log_step(ts, prices_df, signals_df, orders, fills,
                               self._portfolio.get_state())

        self._bar_count += 1
        if self._bar_count % 50 == 0:
            self._print_progress(ts)

    # ── Internal: console output ──────────────────────────────────────────────

    def _print(self, config: RunConfig, msg: str) -> None:
        if config.verbose:
            print(f"[Orchestrator] {msg}")

    def _print_progress(self, ts: pd.Timestamp) -> None:
        state = self._portfolio.get_state()
        pnl   = state.total_value - self._portfolio.initial_equity
        sign  = "+" if pnl >= 0 else ""
        print(
            f"  bar {self._bar_count:>4d}  {ts.date()}  "
            f"equity={state.total_value:>10.2f}  "
            f"pnl={sign}{pnl:>8.2f}  "
            f"positions={len(state.positions)}"
        )
