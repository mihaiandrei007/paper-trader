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


def test_next_step_provides_prevclose_for_realistic_execution():
    """H2 integration: prices_df must carry prev_close (+ prev_volatility) -- the
    prior-bar inputs the realistic slippage models need. Without them, the H2-correct
    AsymmetricSlippage degrades to a no-op pass-through in the backtest_compare / RL
    execution paths (it returns 0.0 directional pressure when prev_close is absent)."""
    import numpy as np
    from agents.market_data import MarketDataAgent, SimulatedLiveBackend
    from config.settings import Settings

    backend = SimulatedLiveBackend(symbols=["AAA", "BBB"], n_bars=120,
                                   start="2022-01-03", seed=1)
    mda = MarketDataAgent(backend, Settings())
    mda.load()

    _ts1, p1, _f1 = mda.next_step()
    assert "prev_close" in p1.columns, "prices_df missing prev_close -> asymmetric slippage inert"
    assert "prev_volatility" in p1.columns

    _ts2, p2, _f2 = mda.next_step()
    # prev_close on bar 2 must equal bar 1's close (a prior-bar value, no lookahead).
    assert np.allclose(p2["prev_close"].reindex(p1.index).values, p1["close"].values), (
        "prev_close is not the previous bar's close -- lookahead or misalignment"
    )
