"""Regression test for C1 (audit 2026-06-15): the orchestrator must NOT fill an
order on the same bar that generated its signal.

ExecutionAgent.simulate_execution documents the contract explicitly: callers
MUST pass the NEXT bar's prices, so a fill lands at bar T+1's open. The proven
one-bar `pending_orders` delay already lives in scripts/backtest_compare.py.
OrchestratorAgent._step (the production path used by run_backtest AND
run_live_paper) violated this by executing this-bar orders against this-bar
prices.

This test injects fakes for every collaborator and asserts the execution
ordering directly, so it needs no market data, RL stack, or heavy deps.
"""
import pandas as pd

from agents.orchestrator import OrchestratorAgent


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
    def generate_signals(self, ts, features, state):
        return pd.DataFrame({"signal": pd.Series(dtype=int),
                             "confidence": pd.Series(dtype=float)})


class _FakeRisk:
    """Returns a uniquely-tagged order list per bar so we can trace where it fills."""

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


class _FakePortfolio:
    def get_state(self):
        return object()

    def on_fill(self, fill):
        pass

    def on_market(self, ts, prices):
        pass


class _FakeLogger:
    def log_step(self, *args, **kwargs):
        pass


def _prices(bar_id):
    return pd.DataFrame(
        {"open": [100.0 + bar_id], "high": [101.0 + bar_id],
         "low": [99.0 + bar_id], "close": [100.5 + bar_id],
         "volume": [1_000_000], "bar_id": [bar_id]},
        index=["AAA"],
    )


def _wire(orch):
    orch._mda = _FakeMDA([
        (pd.Timestamp("2022-01-03"), _prices(1), pd.DataFrame(index=["AAA"])),
        (pd.Timestamp("2022-01-04"), _prices(2), pd.DataFrame(index=["AAA"])),
        (pd.Timestamp("2022-01-05"), _prices(3), pd.DataFrame(index=["AAA"])),
    ])
    orch._signals = _FakeSignals()
    orch._risk = _FakeRisk()
    orch._exec = _FakeExec()
    orch._portfolio = _FakePortfolio()
    orch._logger = _FakeLogger()
    orch._bar_count = 0
    orch._pending_orders = []  # unused by the buggy code path; used by the fix


def test_orders_execute_on_next_bar_not_same_bar():
    orch = OrchestratorAgent()
    _wire(orch)

    orch._step()  # bar 1 -> generates O1
    orch._step()  # bar 2 -> O1 must fill here; generates O2
    orch._step()  # bar 3 -> O2 must fill here

    calls = orch._exec.calls

    # O1 (born on bar 1) must execute against bar 2's prices — never bar 1's.
    o1_bars = [bar_id for orders, bar_id in calls if "O1" in orders]
    assert o1_bars == [2], (
        "Same-bar lookahead: orders from bar 1 must fill on bar 2, got calls=%r" % (calls,)
    )
    # Explicitly: an order must never fill against the same bar that generated it.
    assert not any("O1" in orders and bar_id == 1 for orders, bar_id in calls), (
        "Order filled on the SAME bar it was generated — lookahead. calls=%r" % (calls,)
    )
    # O2 (born on bar 2) must execute on bar 3.
    o2_bars = [bar_id for orders, bar_id in calls if "O2" in orders]
    assert o2_bars == [3], "calls=%r" % (calls,)
