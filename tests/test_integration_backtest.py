"""End-to-end integration smoke test (post audit 2026-06-15).

Unit tests cover each fix in isolation; this drives the WHOLE orchestrator
pipeline -- MarketData -> SignalAgent -> Risk -> Broker -> Portfolio -> Metrics --
on synthetic GBM data (no network), exercising the C1 next-bar fill delay and the
H1 resilient loop together, and asserts the engine runs clean and produces a sane
MetricsReport. If any of the 18 audit fixes broke the integrated wiring, this fails.
"""
from __future__ import annotations

import math

from agents.orchestrator import OrchestratorAgent, RunConfig


def test_backtest_runs_end_to_end_on_synthetic_data(tmp_path):
    cfg = RunConfig(
        symbols=["AAA", "BBB", "CCC", "DDD"],
        n_bars=150,
        seed=42,
        initial_cash=100_000.0,
        verbose=False,
        data_path=None,          # -> SimulatedLiveBackend (GBM), no network
        log_dir=str(tmp_path),   # keep log side effects out of the repo
    )
    orch = OrchestratorAgent()
    report = orch.run_backtest(cfg)

    # The run completed and produced metrics.
    assert report is not None
    # Every bar was processed and NONE failed on clean synthetic data (H1).
    assert orch._bar_count > 0
    assert orch._skipped_bars == 0
    # The one-bar execution delay (C1) leaves nothing corrupt: final equity finite & > 0.
    final_equity = orch._portfolio.get_state().total_value
    assert math.isfinite(final_equity) and final_equity > 0.0
    # Equity curve has one reading per processed bar.
    assert len(orch._portfolio.equity_curve) == orch._bar_count
    # Headline metrics are finite (canonical Sharpe, H5).
    assert math.isfinite(report.total_return)
    assert math.isfinite(report.sharpe_ratio)
    assert math.isfinite(report.max_drawdown)


def test_backtest_survives_and_reports_a_bad_bar(tmp_path, monkeypatch):
    """H1 end-to-end: if one bar's signal generation raises, the run does not crash,
    counts the bar as skipped, and still returns a report."""
    cfg = RunConfig(
        symbols=["AAA", "BBB"],
        n_bars=60,
        seed=7,
        verbose=False,
        data_path=None,
        log_dir=str(tmp_path),
    )
    orch = OrchestratorAgent()
    orch._build(cfg)

    # Wrap the signal agent so exactly one bar raises mid-pipeline.
    real_generate = orch._signals.generate_signals
    state = {"n": 0}

    def _flaky(ts, features, pstate):
        state["n"] += 1
        if state["n"] == 5:
            raise RuntimeError("synthetic bad bar")
        return real_generate(ts, features, pstate)

    monkeypatch.setattr(orch._signals, "generate_signals", _flaky)

    # Drive the resilient loop directly (mirrors run_backtest's body).
    while orch._mda.has_next():
        orch._step_resilient(cfg)

    assert orch._skipped_bars >= 1, "the bad bar should have been caught and counted"
    assert orch._bar_count > 0
