"""
Paper Trader — entry point.

Run a full backtest:
    python main.py

Run live paper trading (simulated, stops after Ctrl-C):
    python main.py --live

Architecture recap (read agents/ for each implementation):

    MarketDataAgent  ──► SignalAgent ──► RiskManagementAgent
                                                │
                                          [OrderEvents]
                                                │
                                        ExecutionAgent
                                                │
                                          [FillEvents]
                                                │
                                        PortfolioAgent ──► MetricsAgent
                                                │
                                         LoggingAgent
                                       (Parquet on disk)

All of the above is wired automatically by OrchestratorAgent.
The only thing this file does is configure and launch it.
"""

import argparse

from agents.orchestrator import OrchestratorAgent, RunConfig
from agents.logging_agent import LoggingAgent


# ── Shared configuration ──────────────────────────────────────────────────────

BASE_CONFIG = RunConfig(
    # Ten large-cap symbols simulated via GBM (swap data_path for real CSVs)
    symbols=[
        "AAPL", "MSFT", "GOOG", "TSLA", "AMZN",
        "NVDA", "META", "NFLX", "PYPL", "INTC",
    ],

    # Simulated data — ~2 trading years of daily bars
    n_bars      = 504,
    start_date  = "2022-01-03",
    seed        = 42,

    # Set to a directory of CSV/Parquet files to use real price history:
    # data_path = "data/",

    # Capital & costs
    initial_cash     = 100_000.0,   # EUR
    slippage_bps     = 5.0,         # 5 bps per trade
    commission_bps   = 10.0,        # 0.10% of notional

    # Risk — loaded from YAML if the file exists, otherwise uses defaults
    risk_config_path = "config/risk_config.yaml",

    # Logs written here as Parquet files (market, signals, orders, fills, portfolio)
    log_dir = "logs/backtest_01",

    verbose = True,
)


# ── Backtest ──────────────────────────────────────────────────────────────────

def run_backtest() -> None:
    orchestrator = OrchestratorAgent()
    orchestrator.run_backtest(BASE_CONFIG)

    # Inspect the Parquet logs after the run
    logger = LoggingAgent(log_dir=BASE_CONFIG.log_dir)
    logs   = logger.load_logs()

    print(f"\nLog table sizes:")
    for name, df in logs.items():
        print(f"  {name:<12} {len(df):>6} rows")


# ── Live paper trading ────────────────────────────────────────────────────────

def run_live() -> None:
    """
    Identical step logic to backtest — only the loop termination differs.
    In simulation mode the GBM backend will exhaust its bars; a real live
    backend would stream new bars indefinitely.
    """
    import threading

    live_cfg = RunConfig(
        **{k: v for k, v in BASE_CONFIG.__dict__.items()},
    )
    live_cfg.log_dir          = "logs/live_01"
    live_cfg.live_bar_interval = 1.0   # seconds between polls in live mode

    orchestrator = OrchestratorAgent()

    # Run in a background thread so Ctrl-C can stop it cleanly
    thread = threading.Thread(
        target=orchestrator.run_live_paper,
        args=(live_cfg,),
        daemon=True,
    )
    thread.start()

    try:
        thread.join()
    except KeyboardInterrupt:
        print("\n[main] Ctrl-C received — stopping live run …")
        orchestrator.stop()
        thread.join(timeout=5)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Paper Trader simulation")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run in live paper-trading mode instead of backtest",
    )
    args = parser.parse_args()

    if args.live:
        run_live()
    else:
        run_backtest()


if __name__ == "__main__":
    main()
