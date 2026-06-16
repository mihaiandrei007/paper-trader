"""Regression test for H12 (audit 2026-06-15): AgreementGatingEnsemble must NOT
pass ONE-SIDED signals through unfiltered.

The ensemble's whole purpose (see its module docstring) is to emit a non-flat
position ONLY when its two members agree on a non-flat direction — the GA acts
as a safety floor under the PPO. The buggy "Case 3: ONE-SIDED" branch
(ensemble_agent.py:144-153) took whichever single policy fired, regardless of
whether the other agreed, silently bypassing the agreement guarantee. Because
PPO has no dead-zone (action>=0 -> +1) while the GA frequently returns 0, the
one-sided case is common, so the safety net was routinely voided.

These tests construct member outputs exactly the way the ensemble consumes them
(each member's `generate_signals(ts, features_df, portfolio_state)` returns a
DataFrame indexed by symbol with int `signal` in {-1,0,+1} and float
`confidence` in [0,1]) and assert genuine agreement gating:

  (a) both members LONG  -> ensemble LONG;   both SHORT -> ensemble SHORT
  (b) one member non-flat, the other FLAT    -> ensemble FLAT (the bug)
  (c) members DISAGREE (LONG vs SHORT)        -> ensemble FLAT
  (d) the agreeing case has a sensible blended confidence in [0,1]

They need no market data, RL stack, or heavy deps — only pandas + numpy.
"""
import numpy as np
import pandas as pd

from agents.ensemble_agent import AgreementGatingEnsemble


class _StubPolicy:
    """Minimal stand-in for SB3PolicyAgent / SignalAgent.

    Returns a fixed signals DataFrame, ignoring its inputs — matching the real
    `generate_signals(ts, features_df, portfolio_state) -> DataFrame` contract.
    """

    def __init__(self, signals_df: pd.DataFrame) -> None:
        self._df = signals_df

    def generate_signals(self, ts, features_df, portfolio_state):
        return self._df.copy()


def _sig(mapping: dict) -> pd.DataFrame:
    """Build a signals DataFrame from {symbol: (signal, confidence)}."""
    syms = list(mapping.keys())
    return pd.DataFrame(
        {
            "signal":     pd.Series([mapping[s][0] for s in syms], index=syms, dtype=int),
            "confidence": pd.Series([mapping[s][1] for s in syms], index=syms, dtype=float),
        }
    )


def _make_ensemble(ppo_df, ga_df, **kwargs):
    return AgreementGatingEnsemble(
        ppo_policy=_StubPolicy(ppo_df),
        ga_signal_agent=_StubPolicy(ga_df),
        **kwargs,
    )


# Shared dummy call args — the stubs ignore them.
_TS = pd.Timestamp("2022-01-03")
_FEATURES = pd.DataFrame(index=["AAA"])
_STATE = object()


# ── (a) Both members agree on a non-flat direction -> ensemble takes it ───────

def test_both_long_yields_long():
    ppo = _sig({"AAA": (1, 0.8)})
    ga  = _sig({"AAA": (1, 0.6)})
    ens = _make_ensemble(ppo, ga)

    out = ens.generate_signals(_TS, _FEATURES, _STATE)

    assert int(out.loc["AAA", "signal"]) == 1


def test_both_short_yields_short():
    ppo = _sig({"AAA": (-1, 0.7)})
    ga  = _sig({"AAA": (-1, 0.5)})
    ens = _make_ensemble(ppo, ga)

    out = ens.generate_signals(_TS, _FEATURES, _STATE)

    assert int(out.loc["AAA", "signal"]) == -1


# ── (b) One-sided (the other member flat/neutral) -> FLAT (this is the bug) ───

def test_ppo_long_ga_flat_yields_flat():
    # PPO fires LONG, GA has no opinion. Pre-fix this leaked the LONG through.
    ppo = _sig({"AAA": (1, 0.9)})
    ga  = _sig({"AAA": (0, 0.0)})
    ens = _make_ensemble(ppo, ga)

    out = ens.generate_signals(_TS, _FEATURES, _STATE)

    assert int(out.loc["AAA", "signal"]) == 0, "one-sided PPO long must gate to FLAT"
    assert float(out.loc["AAA", "confidence"]) == 0.0


def test_ga_short_ppo_flat_yields_flat():
    # GA fires SHORT, PPO has no opinion -> still no agreement -> FLAT.
    ppo = _sig({"AAA": (0, 0.0)})
    ga  = _sig({"AAA": (-1, 0.85)})
    ens = _make_ensemble(ppo, ga)

    out = ens.generate_signals(_TS, _FEATURES, _STATE)

    assert int(out.loc["AAA", "signal"]) == 0, "one-sided GA short must gate to FLAT"
    assert float(out.loc["AAA", "confidence"]) == 0.0


# ── (c) Members disagree (LONG vs SHORT) -> FLAT (default on_disagreement) ────

def test_disagreement_yields_flat():
    ppo = _sig({"AAA": (1, 0.9)})
    ga  = _sig({"AAA": (-1, 0.9)})
    ens = _make_ensemble(ppo, ga)  # default on_disagreement="flat"

    out = ens.generate_signals(_TS, _FEATURES, _STATE)

    assert int(out.loc["AAA", "signal"]) == 0, "opposite directions must gate to FLAT"
    assert float(out.loc["AAA", "confidence"]) == 0.0


# ── (d) Agreeing-case confidence is a sensible blend in [0, 1] ────────────────

def test_agreement_confidence_blended_in_range():
    ppo = _sig({"AAA": (1, 0.8)})
    ga  = _sig({"AAA": (1, 0.6)})

    # "min" (the recommended conservative default) -> min(0.8, 0.6) == 0.6
    ens_min = _make_ensemble(ppo, ga, size_aggregation="min")
    out_min = ens_min.generate_signals(_TS, _FEATURES, _STATE)
    conf_min = float(out_min.loc["AAA", "confidence"])
    assert 0.0 <= conf_min <= 1.0
    assert conf_min == 0.6

    # "mean" -> (0.8 + 0.6) / 2 == 0.7, and bounded by the two inputs.
    ens_mean = _make_ensemble(ppo, ga, size_aggregation="mean")
    out_mean = ens_mean.generate_signals(_TS, _FEATURES, _STATE)
    conf_mean = float(out_mean.loc["AAA", "confidence"])
    assert 0.0 <= conf_mean <= 1.0
    assert np.isclose(conf_mean, 0.7)
    assert 0.6 <= conf_mean <= 0.8


# ── Combined cross-section: agreement gating across many symbols at once ──────

def test_mixed_cross_section_only_agreement_survives():
    # AAA: both long -> long. BBB: ppo long / ga flat -> flat (one-sided).
    # CCC: disagree -> flat. DDD: both short -> short. EEE: both flat -> flat.
    ppo = _sig({
        "AAA": (1, 0.7), "BBB": (1, 0.7), "CCC": (1, 0.7),
        "DDD": (-1, 0.7), "EEE": (0, 0.0),
    })
    ga = _sig({
        "AAA": (1, 0.7), "BBB": (0, 0.0), "CCC": (-1, 0.7),
        "DDD": (-1, 0.7), "EEE": (0, 0.0),
    })
    ens = _make_ensemble(ppo, ga)

    out = ens.generate_signals(_TS, _FEATURES, _STATE)

    assert int(out.loc["AAA", "signal"]) == 1
    assert int(out.loc["BBB", "signal"]) == 0   # one-sided -> gated
    assert int(out.loc["CCC", "signal"]) == 0   # disagreement -> gated
    assert int(out.loc["DDD", "signal"]) == -1
    assert int(out.loc["EEE", "signal"]) == 0

    # No leaked non-flat position should carry confidence.
    for sym in ("BBB", "CCC", "EEE"):
        assert float(out.loc[sym, "confidence"]) == 0.0


# ── Opt-in escape hatch: callers can restore pass-through if they truly want it ─

def test_one_sided_passthrough_is_opt_in():
    # With on_one_sided="pass", the legacy behaviour is available explicitly.
    ppo = _sig({"AAA": (1, 0.9)})
    ga  = _sig({"AAA": (0, 0.0)})
    ens = _make_ensemble(ppo, ga, on_one_sided="pass")

    out = ens.generate_signals(_TS, _FEATURES, _STATE)

    assert int(out.loc["AAA", "signal"]) == 1
    assert float(out.loc["AAA", "confidence"]) == 0.9
