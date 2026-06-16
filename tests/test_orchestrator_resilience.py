"""Regression tests for H1 (audit 2026-06-15): OrchestratorAgent._step had NO
exception handling, so a single bad bar (one agent raising on malformed data)
killed the entire run AND lost every in-memory log accumulated so far —
_finish()/logger.save() never ran.

These tests inject fakes for every collaborator (same approach as
tests/test_orchestrator_lookahead.py) and make one specific bar raise. They
assert the resilient behaviour:

  (a) the run does NOT propagate the per-bar exception — remaining bars run;
  (b) the failing bar is COUNTED/recorded as skipped (never silently swallowed);
  (c) logs from the GOOD bars are preserved and saved even though a bar failed;
  (d) a run where every bar fails aborts LOUDLY via the consecutive-failure
      circuit breaker (TooManyBarFailuresError) instead of producing junk;
  (e) the C1 one-bar pending_orders delay is NOT corrupted by a failed bar:
      a failed bar drops its would-be orders and must not fill them later.

They must FAIL on the pre-H1 (no try/except) orchestrator and PASS after the fix.
"""
import pandas as pd
import pytest

from agents.orchestrator import (
    OrchestratorAgent,
    RunConfig,
    TooManyBarFailuresError,
)


# ── Fakes ─────────────────────────────────────────────────────────────────────

class _FakeMDA:
    def __init__(self, bars):
        self._bars = list(bars)
        self._i = 0

    def has_next(self):
        return self._i < len(self._bars)

    def next_step(self):
        bar = self._bars[self._i]
        self._i += 1
        return bar


class _FakeSignals:
    """Optionally raises on a specific (1-based) bar number."""

    def __init__(self, raise_on=()):
        self._raise_on = set(raise_on)
        self.calls = 0

    def generate_signals(self, ts, features, state):
        self.calls += 1
        if self.calls in self._raise_on:
            raise ValueError("malformed bar #%d (injected)" % self.calls)
        return pd.DataFrame({"signal": pd.Series(dtype=int),
                             "confidence": pd.Series(dtype=float)})


class _FakeRisk:
    """Returns a uniquely-tagged order list per bar so we can trace fills."""

    def __init__(self):
        self.calls = 0

    def apply_risk(self, signals_df, state, mstate):
        self.calls += 1
        return ["O%d" % self.calls]


class _FakeExec:
    def __init__(self):
        self.calls = []  # list of (orders, bar_id)

    def simulate_execution(self, orders, prices):
        bar_id = int(prices["bar_id"].iloc[0])
        self.calls.append((list(orders), bar_id))
        return []


class _FakePortfolioState:
    positions = {}
    cash = 100_000.0
    total_value = 100_000.0
    realised_pnl = 0.0


class _FakePortfolio:
    """Minimal portfolio satisfying both _step and MetricsAgent.compute_all."""

    initial_equity = 100_000.0
    closed_trades = []

    def __init__(self):
        self._marks = 0
        self.equity_curve = pd.Series([100_000.0, 100_000.0], dtype=float)

    def get_state(self):
        return _FakePortfolioState()

    def on_fill(self, fill):
        pass

    def on_market(self, ts, prices):
        self._marks += 1


class _RecordingLogger:
    """In-memory logger that records which bars were logged and whether save ran."""

    def __init__(self):
        self.logged_bar_ids = []
        self.saved = 0

    def log_step(self, ts, prices_df, signals_df, orders, fills, state):
        self.logged_bar_ids.append(int(prices_df["bar_id"].iloc[0]))

    def save(self):
        self.saved += 1


def _prices(bar_id):
    return pd.DataFrame(
        {"open": [100.0 + bar_id], "high": [101.0 + bar_id],
         "low": [99.0 + bar_id], "close": [100.5 + bar_id],
         "volume": [1_000_000], "bar_id": [bar_id]},
        index=["AAA"],
    )


def _bars(n):
    return [
        (pd.Timestamp("2022-01-03") + pd.Timedelta(days=i - 1), _prices(i),
         pd.DataFrame(index=["AAA"]))
        for i in range(1, n + 1)
    ]


def _wire(orch, n_bars, raise_on=()):
    """Replace orch._build with a fake-wiring builder.

    run_backtest/run_live_paper call self._build(config) first, which would
    otherwise overwrite our fakes with real agents. We monkeypatch _build on the
    instance so the production loop, try/finally, circuit breaker and
    log-flushing all run against fakes — exactly the code H1 must harden.
    """
    def _fake_build(config):
        orch._mda = _FakeMDA(_bars(n_bars))
        orch._signals = _FakeSignals(raise_on=raise_on)
        orch._risk = _FakeRisk()
        orch._exec = _FakeExec()
        orch._portfolio = _FakePortfolio()
        orch._logger = _RecordingLogger()
        orch._bar_count = 0
        orch._pending_orders = []
        orch._skipped_bars = 0
        orch._consecutive_failures = 0

    orch._build = _fake_build  # type: ignore[method-assign]
    # Also wire immediately so tests that call _step_resilient() directly
    # (without going through run_backtest) have collaborators in place.
    _fake_build(None)


def _cfg(n_bars, **kw):
    base = dict(
        symbols=["AAA"],
        n_bars=n_bars,
        log_dir="logs/_test_resilience",
        verbose=False,
    )
    base.update(kw)
    return RunConfig(**base)


# ── (a)+(b)+(c) one bad bar: run continues, bar counted, good logs saved ──────

def test_single_bad_bar_does_not_kill_run_and_is_counted():
    """A run of 5 bars where bar #3's signal step raises must complete the other
    4 bars, count exactly 1 skip, and never propagate the ValueError."""
    orch = OrchestratorAgent()
    _wire(orch, n_bars=5, raise_on=(3,))

    # Must NOT raise — pre-H1 code propagates ValueError out of the loop.
    report = orch.run_backtest(_cfg(5))

    assert report is not None
    # 4 good bars completed (bar 3 skipped).
    assert orch._bar_count == 4
    # Exactly one bar recorded as skipped — surfaced, not swallowed.
    assert orch._skipped_bars == 1


def test_good_bar_logs_preserved_when_a_bar_fails():
    """Logs from good bars survive a mid-run failure: the logger is saved and
    the good bars were logged. Pre-H1, the exception escapes before save()."""
    orch = OrchestratorAgent()
    _wire(orch, n_bars=5, raise_on=(3,))

    orch.run_backtest(_cfg(5))

    logger = orch._logger
    # save() ran at least once (finally-flush and/or _finish) — logs not lost.
    assert logger.saved >= 1
    # Good bars 1,2,4,5 were logged; failed bar 3 was not.
    assert logger.logged_bar_ids == [1, 2, 4, 5]


# ── (e) C1 integrity: a failed bar must not corrupt pending_orders ────────────

def test_failed_bar_does_not_corrupt_pending_orders_c1():
    """The C1 one-bar delay must hold across a failure. Bar 3 fails (its order
    O3 is never created and must never fill). Orders from good bars still fill
    exactly one bar later, and the failed bar leaves no stale order queued."""
    orch = OrchestratorAgent()
    _wire(orch, n_bars=5, raise_on=(3,))

    orch.run_backtest(_cfg(5))

    calls = orch._exec.calls
    # Map each order tag to the bar_id(s) it was executed against.
    def fills_for(tag):
        return [bar_id for orders, bar_id in calls if tag in orders]

    # _FakeRisk tags orders by its own call count, which is NOT advanced on the
    # failed bar (risk is never reached when the signal step raises). So:
    #   bar1 ok  -> O1            bar2 ok  -> O2
    #   bar3 RAISES (no order)    bar4 ok  -> O3 (3rd successful risk call)
    #   bar5 ok  -> O4
    # The C1 one-bar delay must still hold for every order that *was* created,
    # and the failed bar must inject no phantom fill.
    assert fills_for("O1") == [2]   # born bar1, fills bar2
    assert fills_for("O2") == [3]   # born bar2, fills bar3's EXECUTION step
                                    # (before bar3's signal step raised)
    assert fills_for("O3") == [5]   # born bar4, fills bar5 (one-bar delay intact)
    # Bar 3 (the failed bar) produced no order. Crucially, the bar AFTER the
    # failure (bar 4) must NOT fill a stale/duplicate order. _step only calls
    # simulate_execution when pending_orders is non-empty; since the failed bar
    # cleared pending_orders, bar 4 makes NO execution call at all (no phantom).
    bar4_exec_orders = [o for o, b in calls if b == 4]
    assert bar4_exec_orders == [], (
        "Failed bar must clear pending_orders so bar 4 fills nothing stale; "
        "got %r" % (bar4_exec_orders,)
    )
    # An order must never fill on the same bar that generated it (no lookahead).
    assert not any("O1" in o and b == 1 for o, b in calls)
    assert not any("O2" in o and b == 2 for o, b in calls)


def test_failed_bar_clears_pending_orders_state():
    """Directly assert pending_orders is emptied after a failed bar so a half-
    built / stale order set can never leak into the next bar."""
    orch = OrchestratorAgent()
    _wire(orch, n_bars=3, raise_on=(2,))
    cfg = _cfg(3)

    orch._step_resilient(cfg)   # bar 1 ok → O1 queued
    assert orch._pending_orders == ["O1"]

    orch._step_resilient(cfg)   # bar 2 raises after consuming O1
    # Failed bar must leave NO orders queued for bar 3.
    assert orch._pending_orders == []
    assert orch._skipped_bars == 1


# ── (d) every bar fails → loud abort via circuit breaker ──────────────────────

def test_all_bars_failing_aborts_loudly():
    """If every bar fails, the consecutive-failure circuit breaker must abort
    LOUDLY (TooManyBarFailuresError) rather than silently produce a meaningless
    run. Logs accumulated before the abort are still flushed."""
    n = 12
    threshold = 4
    orch = OrchestratorAgent()
    _wire(orch, n_bars=n, raise_on=tuple(range(1, n + 1)))
    cfg = _cfg(n, max_consecutive_bar_failures=threshold)

    with pytest.raises(TooManyBarFailuresError):
        orch.run_backtest(cfg)

    # Aborted exactly at the threshold of consecutive failures.
    assert orch._consecutive_failures == threshold
    assert orch._skipped_bars == threshold
    # Logs were flushed before the loud abort propagated (not lost).
    assert orch._logger.saved >= 1


def test_consecutive_failures_reset_by_a_good_bar():
    """A successful bar resets the consecutive-failure streak, so scattered
    failures below the threshold never trip the breaker."""
    # Pattern over 9 bars: fail,fail,GOOD,fail,fail,GOOD,fail,fail,GOOD
    raise_on = (1, 2, 4, 5, 7, 8)
    orch = OrchestratorAgent()
    _wire(orch, n_bars=9, raise_on=raise_on)
    cfg = _cfg(9, max_consecutive_bar_failures=3)

    # Never 3-in-a-row → must complete without aborting.
    report = orch.run_backtest(cfg)

    assert report is not None
    assert orch._skipped_bars == 6
    assert orch._bar_count == 3          # bars 3, 6, 9 succeeded
    assert orch._consecutive_failures == 0  # last bar (9) succeeded
