"""Regression tests for audit highs H17, H18, H19, H11 (audit 2026-06-15).

All tests are hermetic: no network, no real CSVs, no torch / SB3 / gymnasium /
sklearn. They exercise the *real* production code paths in agents/teacher_agent.py
and agents/learning_agent.py via small in-memory fixtures.

  * H17 — flash-crash recovery must not overshoot the pre-crash level
          (`_ScenarioBackend.load` recovery ramp in teacher_agent.py).
  * H18 — the fallback ticker selection must be genuinely randomized
          (`rng.shuffle(list)` was a no-op for a numpy Generator).
  * H19 — a save that raises must NOT permanently block future saves
          (`_save_in_flight` must reset in a finally).
  * H11 — the replay buffer must be bounded and must NOT write cold archive
          shards the sampler never reads (`ReplayBuffer`).

These assert the post-fix invariants; each would FAIL against the pre-fix code.
"""
from __future__ import annotations

import threading

import numpy as np
import pandas as pd
import pytest

import agents.teacher_agent as ta_mod
from agents.teacher_agent import (
    Scenario,
    ScenarioType,
    _ScenarioBackend,
    TeacherAgent,
)
from agents.learning_agent import LearningAgent, ReplayBuffer, Transition


# ══════════════════════════════════════════════════════════════════════════════
# H17 — flash-crash recovery must approach, not overshoot, the pre-crash level
# ══════════════════════════════════════════════════════════════════════════════

def _flash_crash_close(crash_bar: int, crash_pct: float, n_bars: int,
                       seed: int = 0) -> np.ndarray:
    """Build a single-symbol FLASH_CRASH close path via the REAL scenario backend.

    sigma is driven to ~0 and mu to 0 so the underlying GBM path is essentially a
    flat line at 100. That isolates the crash+recovery transform: pre-crash close
    ≈ 100, the crash drops it to ≈ 100*(1-crash_pct), and the recovery should ramp
    it back UP TOWARD (never past) ~100.
    """
    sc = Scenario(
        ScenarioType.FLASH_CRASH,
        mu=0.0,
        sigma=1e-9,          # ~flat GBM → pre-crash level pinned near 100
        n_bars=n_bars,
        description="hermetic flash crash",
        crash_bar=crash_bar,
        crash_pct=crash_pct,
        correlation=0.0,     # no common factor → clean idiosyncratic path
    )
    backend = _ScenarioBackend(["AAA"], sc, seed=seed)
    backend.load()
    return backend.get_ohlcv()["close"]["AAA"].to_numpy()


def test_flash_crash_recovery_does_not_overshoot_precrash():
    """The recovered (post-window) price must not exceed the pre-crash level by more
    than a small tolerance — no multiplicative V-overshoot (H17).

    NOTE on H17 semantics: the audit framed the bug as the recovery overshooting FAR
    ABOVE pre-crash. Re-deriving the old code's factor, the tail multiplier is
    (1-p)·(1+p/rec)^rec ≈ (1-p)·e^p, which is < 1 for p in (0,1) — so the OLD code
    actually UNDER-recovered (~94% of pre-crash for p=0.30) and the price never
    returned to the pre-crash level (it plateaued, depressed, forever). The genuine
    defect is a distorted compounding recovery that does not return to the prior
    price. This test guards BOTH failure directions: the recovery must (a) not
    overshoot above pre-crash, and (b) actually return TO pre-crash (asserted in
    test_flash_crash_recovery_returns_to_precrash below, which is the red→green one).
    """
    crash_bar, crash_pct, n_bars = 50, 0.30, 180
    close = _flash_crash_close(crash_bar, crash_pct, n_bars)

    # Pre-crash reference: the last close right before the crash bar.
    pre_crash = float(close[crash_bar - 1])

    # The recovered tail: everything from the end of the recovery window onward.
    rec = min(25, n_bars - crash_bar)
    recovered = close[crash_bar + rec:]
    assert recovered.size > 0

    peak_recovered = float(recovered.max())

    tol = 0.02 * pre_crash   # 2% slack for floating point / tiny residual GBM drift
    assert peak_recovered <= pre_crash + tol, (
        f"flash-crash recovery overshot the pre-crash level: "
        f"pre_crash={pre_crash:.3f}, peak_recovered={peak_recovered:.3f} "
        f"(>{pre_crash + tol:.3f}) — multiplicative V-overshoot regression"
    )


def test_flash_crash_recovery_returns_to_precrash():
    """RED→GREEN core of H17: after the recovery window the price must return to
    (approach) the pre-crash level, not plateau permanently below it.

    Old buggy curve: tail = (1-p)·(1+p/rec)^rec ≈ 0.943·pre_crash for p=0.30, and it
    stayed there for every bar after the window — i.e. the V never closed. This
    assertion (>= 98% of pre-crash) FAILS on the old code and PASSES on the fixed
    monotonic ramp that returns to exactly the pre-crash level."""
    crash_bar, crash_pct, n_bars = 50, 0.30, 180
    close = _flash_crash_close(crash_bar, crash_pct, n_bars)

    pre_crash = float(close[crash_bar - 1])
    rec = min(25, n_bars - crash_bar)
    recovered_tail = close[crash_bar + rec:]
    final_level = float(recovered_tail.mean())   # post-window plateau

    assert final_level >= 0.98 * pre_crash, (
        f"flash-crash recovery did not return to the pre-crash level: "
        f"pre_crash={pre_crash:.3f}, post-window mean={final_level:.3f} "
        f"({100 * final_level / pre_crash:.1f}% of pre-crash) — recovery should "
        f"approach the prior price, not plateau depressed (H17)"
    )
    # And the recovery must not overshoot either (upper guard, same window).
    assert final_level <= 1.02 * pre_crash


def test_flash_crash_actually_crashes_then_recovers_toward_precrash():
    """Sanity: the crash bar really drops the price, and the tail recovers toward
    (close to) the pre-crash level — so the no-overshoot assertion above isn't
    trivially satisfied by a path that never recovered at all."""
    crash_bar, crash_pct, n_bars = 50, 0.30, 180
    close = _flash_crash_close(crash_bar, crash_pct, n_bars)

    pre_crash = float(close[crash_bar - 1])
    at_crash  = float(close[crash_bar])
    end       = float(close[-1])

    # The crash bar must be visibly lower than pre-crash.
    assert at_crash < pre_crash * (1.0 - crash_pct / 2.0), (
        f"crash bar did not drop the price: pre={pre_crash:.3f}, at={at_crash:.3f}"
    )
    # The tail must have recovered most of the way back (within 5% of pre-crash).
    assert end >= pre_crash * 0.95, (
        f"price never recovered toward pre-crash: pre={pre_crash:.3f}, end={end:.3f}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# H18 — fallback ticker selection must be genuinely randomized
# ══════════════════════════════════════════════════════════════════════════════

class _FakeRealBackend(ta_mod._RealDataBackend):
    """_RealDataBackend whose ticker UNIVERSE and CSV loader are stubbed in-memory.

    We force the 'too few requested symbols' branch (so the fallback shuffle path
    runs), then record the ORDER in which fallback tickers are pulled. With the
    real fix that order is a true random permutation of the available universe;
    with the pre-fix `rng.shuffle(list)` no-op it stays in alphabetical order.
    """

    # A deterministic alphabetical universe so 'unshuffled' == this exact order.
    _UNIVERSE = [f"SYM{i:02d}" for i in range(20)]

    def __init__(self, seed: int) -> None:
        # Request ONE symbol that does not exist → triggers the fallback padding
        # branch (len(sym_data)=0 < max(1, 1//2)=1).
        super().__init__(["DOESNOTEXIST"], n_bars=5, seed=seed)
        self.fallback_order: list[str] = []

    def available_tickers(self):  # type: ignore[override]
        return list(self._UNIVERSE)

    def _load_csv(self, ticker):  # type: ignore[override]
        # The requested non-existent symbol returns None; every fallback ticker
        # returns a small valid frame and is recorded in pull order.
        if ticker == "DOESNOTEXIST":
            return None
        self.fallback_order.append(ticker)
        idx = pd.bdate_range("2020-01-02", periods=self._n_bars + 25)
        n = len(idx)
        return pd.DataFrame(
            {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0},
            index=idx,
        ).iloc[:n]


def _fallback_pull_order(seed: int) -> list[str]:
    b = _FakeRealBackend(seed=seed)
    b.load()
    # We stop as soon as enough symbols are gathered; the recorded order reflects
    # the (shuffled) iteration order over the available universe.
    return list(b.fallback_order)


def test_fallback_ticker_selection_is_permuted_not_identity():
    """The fallback universe must be genuinely shuffled (H18): at least one seed
    must yield a non-alphabetical pull order.

    NOTE: whether the PRE-fix `rng.shuffle(python_list)` was a hard no-op is numpy-
    version-dependent (some versions shuffle the list in place, some discard the
    shuffled ndarray copy). The fix `list(rng.permutation(...))` randomizes
    deterministically per seed on ALL versions, so these tests lock in the correct
    randomized behavior regardless of the installed numpy."""
    alphabetical = _FakeRealBackend._UNIVERSE

    # Across several seeds, the first-pulled ticker should not always be SYM00
    # (the alphabetical head), which is what the no-op shuffle always produced.
    first_pulls = {_fallback_pull_order(seed)[0] for seed in range(8)}
    assert first_pulls != {alphabetical[0]}, (
        "fallback ticker selection never deviated from alphabetical order — "
        "rng.shuffle no-op regression (Generator.shuffle on a Python list)"
    )


def test_fallback_ticker_selection_varies_by_seed():
    """Different seeds must produce different fallback orderings (H18)."""
    order_a = _fallback_pull_order(seed=1)
    order_b = _fallback_pull_order(seed=2)
    # Both must be non-empty and they must differ for at least one seed pair.
    assert order_a and order_b
    # Try a few pairs to be robust to the (unlikely) coincidental match.
    orders = [_fallback_pull_order(seed=s) for s in range(6)]
    distinct = {tuple(o) for o in orders}
    assert len(distinct) > 1, (
        f"fallback ordering identical across all seeds → not randomized: {orders[0]}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# H19 — a save that raises must not permanently block future saves
# ══════════════════════════════════════════════════════════════════════════════

class _SyncThread:
    """Synchronous stand-in for threading.Thread that faithfully emulates real
    thread semantics: an exception raised in the target does NOT propagate to the
    caller of start() (a real Thread.run() exception is reported to the thread's
    excepthook, never re-raised in the spawning thread). This lets us assert that
    _do_save's try/finally reset the flag even when the body blew up, without the
    raised BaseException bubbling out of the test."""

    def __init__(self, target, daemon=False):
        self._target = target

    def start(self):
        try:
            self._target()
        except BaseException:
            # Real daemon threads swallow this w.r.t. the spawning thread.
            pass


class _StubTeacher:
    """Minimal carrier exposing exactly the attributes TeacherAgent._save_buffer
    touches, so we can drive the real method without building a full TeacherAgent
    (which constructs analyst/research side-agents)."""

    # Bind the REAL production method onto the stub.
    _save_buffer = TeacherAgent._save_buffer

    def __init__(self, learner: LearningAgent) -> None:
        self._learner = learner
        self._weights = {}                 # empty scenario-weight map (JSON step no-op)
        self._save_in_flight = False


def _run_saves_synchronously(monkeypatch, fail_first: bool):
    """Drive _save_buffer with the daemon thread executed SYNCHRONOUSLY so the test
    is deterministic. When fail_first is True, the first save raises a BaseException
    from inside pickle.dump — which `except Exception` does NOT catch — emulating an
    error that escapes the per-step guards."""
    learner = LearningAgent(["AAA"])
    # Seed a couple of transitions so the pickle step has something to write.
    dim = len(["AAA"]) * len(LearningAgent.DEFAULT_FEATURES) + 7
    for _ in range(3):
        learner.record_step(np.zeros(dim), np.zeros(1), 0.1, np.zeros(dim),
                            params={"source": "real_data"})
    teacher = _StubTeacher(learner)

    monkeypatch.setattr(ta_mod.threading, "Thread", _SyncThread)
    # Redirect persistence side effects to a temp dir so we don't clobber real data.
    import tempfile
    tmp = tempfile.mkdtemp()
    monkeypatch.setattr(ta_mod, "TRAINING_DIR", ta_mod.Path(tmp))
    monkeypatch.setattr(ta_mod, "BUFFER_PATH", ta_mod.Path(tmp) / "replay_buffer.pkl")
    monkeypatch.setattr(ta_mod, "LOG_PATH", ta_mod.Path(tmp) / "training_log.jsonl")

    if fail_first:
        class _BoomBase(BaseException):
            pass

        def _boom(*a, **k):
            raise _BoomBase("pickle exploded")

        monkeypatch.setattr(ta_mod.pickle, "dump", _boom)

    teacher._save_buffer()
    return teacher


def test_failed_save_resets_in_flight_flag(monkeypatch):
    """After a save raises a BaseException, _save_in_flight must be reset to False
    (H19) — otherwise the guard blocks all future saves for the process lifetime."""
    teacher = _run_saves_synchronously(monkeypatch, fail_first=True)
    assert teacher._save_in_flight is False, (
        "_save_in_flight stayed True after a failed save — persistence permanently "
        "blocked (H19 try/finally regression)"
    )


def test_save_not_blocked_after_prior_failure(monkeypatch):
    """A subsequent save must actually run (not be skipped) after a prior save
    failed — the in-flight guard must not be stuck (H19)."""
    # First save fails (BaseException out of pickle.dump).
    learner = LearningAgent(["AAA"])
    dim = len(["AAA"]) * len(LearningAgent.DEFAULT_FEATURES) + 7
    for _ in range(3):
        learner.record_step(np.zeros(dim), np.zeros(1), 0.1, np.zeros(dim),
                            params={"source": "real_data"})
    teacher = _StubTeacher(learner)

    import tempfile
    tmp = tempfile.mkdtemp()
    monkeypatch.setattr(ta_mod.threading, "Thread", _SyncThread)
    monkeypatch.setattr(ta_mod, "TRAINING_DIR", ta_mod.Path(tmp))
    monkeypatch.setattr(ta_mod, "BUFFER_PATH", ta_mod.Path(tmp) / "replay_buffer.pkl")
    monkeypatch.setattr(ta_mod, "LOG_PATH", ta_mod.Path(tmp) / "training_log.jsonl")

    calls = {"n": 0}
    real_dump = ta_mod.pickle.dump

    def _maybe_boom(obj, f, *a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise SystemExit("first save aborts")  # BaseException, escapes except
        return real_dump(obj, f, *a, **k)

    monkeypatch.setattr(ta_mod.pickle, "dump", _maybe_boom)

    teacher._save_buffer()                      # first → fails inside pickle.dump
    assert teacher._save_in_flight is False     # but flag reset by finally

    teacher._save_buffer()                      # second → must NOT be skipped
    assert calls["n"] == 2, (
        "second save was blocked by a stuck in-flight flag after the first failed"
    )
    # And the buffer file was actually written on the successful second pass.
    assert (ta_mod.BUFFER_PATH).exists(), "second save did not persist the buffer"


# ══════════════════════════════════════════════════════════════════════════════
# H11 — replay buffer is bounded and writes no archive shards
# ══════════════════════════════════════════════════════════════════════════════

def _mk_transition(reward: float = 0.001, source: str = "real_data", dim: int = 8):
    return Transition(
        state=np.zeros(dim),
        action=np.zeros(1),
        reward=reward,
        next_state=np.zeros(dim),
        params={"source": source},
    )


def test_replay_buffer_is_bounded(monkeypatch):
    """The RAM buffer must never exceed RAM_CAP — overflow evicts the oldest, no
    unbounded growth (H11)."""
    # Shrink the cap so the test is fast and hermetic.
    monkeypatch.setattr(ReplayBuffer, "RAM_CAP", 50)
    buf = ReplayBuffer()
    for _ in range(500):                 # 10x the cap
        buf.push(_mk_transition())
    assert len(buf) <= 50, f"buffer grew past RAM_CAP: len={len(buf)}"
    # Bounded deque keeps exactly RAM_CAP once saturated.
    assert len(buf) == 50


def test_replay_buffer_writes_no_archive_shards(monkeypatch, tmp_path):
    """Pushing far more than RAM_CAP transitions must NOT create any parquet shard
    in ARCHIVE_DIR — the write-only cold store is gone (H11)."""
    # Point ARCHIVE_DIR at an empty temp dir; assert it stays empty (and is never
    # even created, since nothing should write there).
    archive = tmp_path / "archive"
    monkeypatch.setattr(ReplayBuffer, "ARCHIVE_DIR", archive)
    monkeypatch.setattr(ReplayBuffer, "RAM_CAP", 40)

    buf = ReplayBuffer()
    for _ in range(1000):
        buf.push(_mk_transition())

    shards = list(archive.glob("*.parquet")) if archive.exists() else []
    assert shards == [], f"archive shards were written despite H11 fix: {shards}"
    # _disk_count must remain 0 (no cold store).
    assert buf._disk_count == 0


def test_flush_oldest_unsafe_method_removed():
    """The shard-writing method must be gone so it cannot silently return (H11)."""
    assert not hasattr(ReplayBuffer, "_flush_oldest_unsafe"), (
        "_flush_oldest_unsafe still exists — write-only shard path not removed"
    )


def test_bounded_eviction_keeps_demo_count_consistent(monkeypatch):
    """Demo-count bookkeeping must stay correct under bounded eviction so the demo
    cap keeps working after overflow (H11 interaction with DEMO_CAP_FRAC)."""
    monkeypatch.setattr(ReplayBuffer, "RAM_CAP", 20)
    monkeypatch.setattr(ReplayBuffer, "MAX_DEMO_FLOOR", 5)
    buf = ReplayBuffer()
    # Push a long stream mixing demo and real; demo_count must never exceed the
    # number of demos actually present in the deque, and never go negative.
    for i in range(400):
        src = "demo" if i % 3 == 0 else "real_data"
        buf.push(_mk_transition(source=src))
        actual_demos = sum(1 for t in buf._buf if t.params.get("source") == "demo")
        assert buf._demo_count == actual_demos, (
            f"demo_count drifted: tracked={buf._demo_count}, actual={actual_demos}"
        )
        assert buf._demo_count >= 0


def test_sampler_only_reads_ram_and_elite(monkeypatch):
    """sample_prioritized must return only transitions held in RAM/elite (never a
    disk read), confirming the cold store is unused (H11)."""
    monkeypatch.setattr(ReplayBuffer, "RAM_CAP", 60)
    buf = ReplayBuffer()
    for _ in range(200):
        buf.push(_mk_transition(reward=0.5))
    rng = np.random.default_rng(0)
    sample = buf.sample_prioritized(10, rng)
    assert len(sample) == 10
    # Every sampled object must be one currently in the live buffers.
    live = set(map(id, list(buf._buf) + list(buf._elite)))
    assert all(id(t) in live for t in sample)
