"""Regression test for C2 (audit 2026-06-15): the TeacherAgent RL training loops
must NOT fill an order on the SAME bar that generated its signal.

The engine fills with a one-bar delay: orders sized from bar T's features execute
at bar T+1's OPEN (the proven `pending_orders` buffer in
scripts/backtest_compare.py and the fixed agents/orchestrator.py). The teacher's
real-data / demo episode loops in agents/teacher_agent.py build the BC/PPO replay
buffer; if they execute this-bar orders against this-bar prices, every stored
(state, action, reward) transition is contaminated with same-bar lookahead.

Strategy (hermetic — no network, no real CSVs, no torch/sb3/sklearn/gym):
  * A deterministic in-memory backend whose every bar encodes its own index in the
    price level, so the OPEN a fill executes against uniquely identifies the bar.
  * RiskManagementAgent.apply_risk is monkeypatched to emit exactly one tagged
    order per bar, stamped with the bar index it was BORN on (read from that bar's
    prices, which apply_risk receives via MarketState).
  * ExecutionAgent.simulate_execution is monkeypatched to record, per order, the
    bar index it was born on vs the bar index whose OPEN it actually executes
    against (read from the `prices` frame passed in).

With the lookahead bug, born_bar == exec_bar (same-bar fill). After the fix,
exec_bar == born_bar + 1 (next-bar open). These tests fail on the buggy code and
pass once the one-bar delay is applied.
"""
from __future__ import annotations

import threading

import numpy as np
import pandas as pd
import pytest

from agents.broker import ExecutionAgent
from agents.market_data import MarketDataAgent, _DataBackend
from agents.risk import RiskManagementAgent
from agents.learning_agent import LearningAgent
from agents.teacher_agent import TeacherAgent
from core.events import Direction, OrderEvent, OrderType


# ── Deterministic backend: each bar's OPEN == BASE + bar_index ──────────────────
# A strictly increasing, integer-spaced OPEN price makes the bar index recoverable
# from any prices frame the broker is handed: born/exec bar = round(open) - BASE.

_BASE = 1000.0
_N_BARS = 80          # > warmup (default sma_long=50 → ~30 tradeable bars)


class _DeterministicBackend(_DataBackend):
    """Single-symbol OHLCV where open=high=low=close=_BASE+i for bar i.

    Volume is huge so the broker's volume-participation cap never truncates an
    order to zero (we need fills to actually occur to trace them).
    """

    def __init__(self, symbol: str = "AAA", n_bars: int = _N_BARS) -> None:
        self._symbol = symbol
        self._n = n_bars
        self._wide: dict[str, pd.DataFrame] = {}

    def load(self) -> None:
        idx = pd.bdate_range("2020-01-02", periods=self._n)
        level = _BASE + np.arange(self._n, dtype=float)   # bar i → _BASE + i
        col = self._symbol

        def _df(vals):
            return pd.DataFrame({col: vals}, index=idx)

        self._wide = {
            "open":   _df(level),
            "high":   _df(level),
            "low":    _df(level),
            "close":  _df(level),
            "volume": _df(np.full(self._n, 1e12)),
        }

    def get_ohlcv(self) -> dict[str, pd.DataFrame]:
        return self._wide

    def get_timestamps(self) -> pd.DatetimeIndex:
        return self._wide["close"].index

    def get_symbols(self) -> list[str]:
        return [self._symbol]


def _bar_id_from_prices(prices: pd.DataFrame) -> int:
    """Recover the bar index from a prices frame (open == _BASE + bar_index)."""
    return int(round(float(prices["open"].iloc[0]) - _BASE))


# ── Fakes for TeacherAgent collaborators we don't want to exercise ──────────────

class _FakeAnalyst:
    class _AR:
        grade = "C"
        score = 50.0
        summary = ""
        suggestions: list = []
        learning_insight = ""

    def analyze(self, *a, **k):
        return self._AR()


def _make_teacher(monkeypatch) -> tuple[TeacherAgent, list]:
    """Build a TeacherAgent wired to the deterministic backend, with apply_risk and
    simulate_execution instrumented. Returns (teacher, traces) where each trace is
    a dict {"born": int, "exec": int}.
    """
    symbols = ["AAA"]
    learner = LearningAgent(symbols)

    teacher = TeacherAgent(
        symbols=symbols,
        learner=learner,
        analyst=_FakeAnalyst(),
        broadcast_fn=lambda msg: None,
        n_bars_per_episode=_N_BARS,
    )
    # Keep optional research/heavy side-agents inert and deterministic.
    teacher._research.reset()

    # Force the real-data backend to be our deterministic in-memory one regardless
    # of what's on disk. _run_real_episode constructs _RealDataBackend(...); patch
    # the symbol it references inside the teacher module.
    import agents.teacher_agent as ta_mod
    monkeypatch.setattr(ta_mod, "_RealDataBackend",
                        lambda requested, n_bars, seed: _DeterministicBackend("AAA", _N_BARS))
    # _run_episode / _run_demo_episode build a _ScenarioBackend(symbols, scenario,
    # seed); route them through the same deterministic backend so all four loops can
    # be traced by the same harness.
    monkeypatch.setattr(ta_mod, "_ScenarioBackend",
                        lambda symbols, scenario, seed: _DeterministicBackend("AAA", _N_BARS))

    traces: list[dict] = []

    # apply_risk → emit exactly one order per bar, stamped with the BORN bar id.
    def _fake_apply_risk(self, signals_df, state, mstate):
        born = _bar_id_from_prices(mstate.prices)
        return [OrderEvent(symbol="AAA", order_type=OrderType.MARKET,
                           direction=Direction.LONG, quantity=1.0,
                           limit_price=float(born))]   # stash born id in limit_price

    monkeypatch.setattr(RiskManagementAgent, "apply_risk", _fake_apply_risk)

    # simulate_execution → record (born, exec) for each order, then fill at the
    # exec bar's open so the portfolio still advances like the real broker.
    real_sim = ExecutionAgent.simulate_execution

    def _spy_sim(self, orders, prices):
        exec_bar = _bar_id_from_prices(prices)
        for o in orders:
            born = int(round(o.limit_price)) if o.limit_price is not None else -1
            traces.append({"born": born, "exec": exec_bar})
        # Reset limit_price so the real broker treats them as MARKET orders.
        clean = [OrderEvent(symbol=o.symbol, order_type=OrderType.MARKET,
                            direction=o.direction, quantity=o.quantity)
                 for o in orders]
        return real_sim(self, clean, prices)

    monkeypatch.setattr(ExecutionAgent, "simulate_execution", _spy_sim)

    return teacher, traces


# ── Tests ───────────────────────────────────────────────────────────────────────

def test_real_episode_fills_on_next_bar_not_same_bar(monkeypatch):
    """An order born on bar T must execute against bar T+1's OPEN, never bar T's."""
    teacher, traces = _make_teacher(monkeypatch)

    teacher._run_real_episode(seed=123)

    assert traces, "no orders were executed — test wiring is broken"

    same_bar = [t for t in traces if t["born"] == t["exec"]]
    assert not same_bar, (
        "Same-bar lookahead in TeacherAgent._run_real_episode: an order born on "
        "bar T filled against bar T's own open. Offending (born, exec) pairs: "
        f"{[(t['born'], t['exec']) for t in same_bar[:5]]}"
    )

    # Every traced order must fill exactly one bar after it was born.
    off_by_one = [t for t in traces if t["exec"] == t["born"] + 1]
    assert len(off_by_one) == len(traces), (
        "Orders must fill at exactly born+1 (next bar open). "
        f"Got pairs: {[(t['born'], t['exec']) for t in traces[:5]]}"
    )


def test_real_episode_buffer_has_no_lookahead_and_is_tagged(monkeypatch):
    """End-to-end: the loop records transitions tagged with a non-demo source, and
    no order in the run was filled same-bar."""
    teacher, traces = _make_teacher(monkeypatch)

    teacher._run_real_episode(seed=7)

    # Buffer must have been populated and tagged as real (non-omniscient) data.
    buf = teacher._learner._buffer.all()
    assert buf, "replay buffer is empty after a real-data episode"
    sources = {t.params.get("source") for t in buf}
    assert sources == {"real_data"}, f"unexpected transition sources: {sources}"
    assert "demo" not in sources, "real-data loop must not tag transitions as demo"

    # And the execution ordering was delay-correct for the whole episode.
    assert all(t["exec"] == t["born"] + 1 for t in traces), (
        "lookahead detected in the buffer-generation loop"
    )


def test_synthetic_episode_fills_on_next_bar_not_same_bar(monkeypatch):
    """The synthetic _run_episode loop feeds the SAME shared replay buffer (tagged
    source='teacher'); it must also fill an order born on bar T at bar T+1's open."""
    from agents.teacher_agent import Scenario, ScenarioType

    teacher, traces = _make_teacher(monkeypatch)
    scenario = Scenario(ScenarioType.BULL, mu=0.25, sigma=0.18, n_bars=_N_BARS,
                        description="test BULL")

    teacher._run_episode(scenario, seed=99)

    assert traces, "no orders were executed in the synthetic loop"
    same_bar = [t for t in traces if t["born"] == t["exec"]]
    assert not same_bar, (
        "Same-bar lookahead in TeacherAgent._run_episode. Offending pairs: "
        f"{[(t['born'], t['exec']) for t in same_bar[:5]]}"
    )
    assert all(t["exec"] == t["born"] + 1 for t in traces), (
        f"synthetic loop must fill at born+1; got {[(t['born'], t['exec']) for t in traces[:5]]}"
    )

    # Shared buffer is populated and tagged as teacher (non-demo) experience.
    sources = {t.params.get("source") for t in teacher._learner._buffer.all()}
    assert sources == {"teacher"}, f"unexpected sources: {sources}"


def test_omniscient_demo_transitions_are_tagged_and_excludable():
    """The oracle (future-peeking) demo generator is the only legitimate source of
    lookahead, and it must be quarantined: transitions tagged source='demo' so the
    learner can exclude/down-weight them and never mistake them for real signal.

    Locks in the structural separation:
      * ReplayBuffer.push caps demo fraction via the source=='demo' tag.
      * LearningAgent._buffer_gradient_nudge drops source=='demo' transitions.
    A future refactor that drops the tag (silently mixing oracle lookahead into the
    learner's signal) breaks this test.
    """
    symbols = ["AAA"]
    learner = LearningAgent(symbols)

    dummy_state = np.zeros(len(symbols) * len(LearningAgent.DEFAULT_FEATURES) + 7)
    dummy_action = np.zeros(len(symbols))

    # A demo transition must be retained as demo and counted against the demo cap.
    learner.record_step(dummy_state, dummy_action, 0.5, dummy_state,
                        params={"source": "demo", "scenario": "BULL"})
    buf = learner._buffer.all()
    assert len(buf) == 1
    assert buf[0].params.get("source") == "demo"
    assert learner._buffer._demo_count == 1, (
        "demo transitions must be counted so DEMO_CAP_FRAC can quarantine them"
    )

    # A real transition shares the buffer but is distinguishable by source.
    learner.record_step(dummy_state, dummy_action, 0.5, dummy_state,
                        params={"source": "real_data"})
    sources = [t.params.get("source") for t in learner._buffer.all()]
    assert sources == ["demo", "real_data"]
    # The two are separable for exclusion / down-weighting.
    non_demo = [t for t in learner._buffer.all() if t.params.get("source") != "demo"]
    assert len(non_demo) == 1
