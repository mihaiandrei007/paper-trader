"""Regression tests for audit highs H6 and H7 (audit 2026-06-15).

H6 (scripts/walk_forward_ga.py): the walk-forward GATE used to
  (a) certify build_ga_signal_agent / build_lean_xs_agent built from hardcoded
      DEFAULT Settings — never the evolved config it exists to validate; and
  (b) PASS on `avg_shows_lift AND beats_bh_some`, while the documented
      kill-criterion — "OOS Sharpe > 0 on >= 2/3 of windows" — was only consulted
      in a dead `elif`. A strategy negative on most windows could still PASS, and
      "2 of 3" had silently become "4 of 6" via `len*2//3` integer math.

  FIX: `evaluate_gate()` is the single source of truth for PASS/FAIL and encodes
  the documented fraction with named constants; `main()` loads `best_config()`
  into the builders + RiskConfig so it certifies the EVOLVED product; B&H / lift
  are demoted to diagnostics.

H7 (agents/config_evolution.py): record_score stores a zero-centred
  `normalised_score = score - baseline` (frequently negative), yet fresh
  individuals were seeded `score=0.0` (== scenario-average), so a never-evaluated
  child outranked a genuinely-tested-but-below-average individual in
  _tournament_select / best_config / the cull. With REPLACE_EVERY(10) <
  POPULATION_SIZE(20) the first _evolve_step also culled untested individuals.

  FIX: fresh individuals are seeded to -inf (UNEVALUATED_FITNESS);
  best_config/_tournament_select restrict to evals>0 (falling back only when
  nothing is evaluated); _evolve_step defers until min(evals) >= 1.

All tests are hermetic: synthetic per-window Sharpes / stubbed run_window and a
temp-dir population file. No training, no CSVs, no network.
"""
from __future__ import annotations

import math

import pytest

import scripts.walk_forward_ga as wf
import agents.config_evolution as ce


# ════════════════════════════════════════════════════════════════════════════
# H6 — the gate enforces the documented kill-criterion (>= 2/3 OOS Sharpe > 0)
# ════════════════════════════════════════════════════════════════════════════

class TestH6GateCriterion:
    """The PASS rule is EXACTLY 'OOS Sharpe > 0 on >= 2/3 of the windows'."""

    def test_constants_match_documented_criterion(self):
        assert wf.GATE_MIN_POSITIVE_SHARPE_FRACTION == pytest.approx(2.0 / 3.0)
        assert wf.GATE_OOS_SHARPE_THRESHOLD == 0.0

    def test_three_windows_two_positive_passes(self):
        # 2 of 3 windows positive == exactly 2/3 -> PASS.
        res = wf.evaluate_gate([0.5, 0.2, -0.3])
        assert res.passed is True
        assert res.n_positive == 2
        assert res.required_windows == 2

    def test_three_windows_one_positive_fails(self):
        # 1 of 3 < 2/3 -> FAIL, even if that one window is spectacular.
        res = wf.evaluate_gate([9.9, -0.2, -0.3])
        assert res.passed is False
        assert res.n_positive == 1

    def test_six_windows_need_four_positive(self):
        # ceil(2/3 * 6) == 4, never the buggy 4//... or len*2//3 weirdness.
        assert wf.evaluate_gate([1, 1, 1, 1, -1, -1]).passed is True   # 4/6 -> PASS
        assert wf.evaluate_gate([1, 1, 1, -1, -1, -1]).passed is False  # 3/6 -> FAIL
        assert wf.evaluate_gate([1, 1, 1, 1, -1, -1]).required_windows == 4

    def test_zero_sharpe_is_not_positive(self):
        # "> 0" is strict: a flat (0.0) window does not count toward the criterion.
        res = wf.evaluate_gate([0.0, 0.0, 0.5])
        assert res.n_positive == 1
        assert res.passed is False

    def test_nan_window_counts_as_not_positive(self):
        res = wf.evaluate_gate([float("nan"), 0.5, 0.5])
        assert res.n_positive == 2          # the NaN window is not counted
        assert res.passed is True

    def test_lift_and_bh_do_not_decide_the_gate(self):
        """A product that beats neither GA-lift nor B&H but clears the
        positive-Sharpe fraction must still PASS — the OLD bug PASSed only on
        `avg_shows_lift AND beats_bh_some`, so this is the discriminating case."""
        # All windows positive but tiny — no 'lift', might not beat B&H — yet PASS.
        res = wf.evaluate_gate([0.05, 0.04, 0.06])
        assert res.passed is True

    def test_majority_negative_cannot_pass(self):
        """The OLD dead-elif bug let a mostly-negative strategy PASS via the
        lift/BH branch. The documented criterion forbids it."""
        res = wf.evaluate_gate([-0.4, -0.2, 0.3])
        assert res.passed is False


# ════════════════════════════════════════════════════════════════════════════
# H6 — the gate certifies the EVOLVED params, not hardcoded defaults
# ════════════════════════════════════════════════════════════════════════════

class TestH6CertifiesEvolvedParams:

    def test_build_evolved_ga_agent_uses_evolved_settings(self):
        """The certified GA agent must read the EVOLVED rsi/gap fields, not the
        default Settings — so the SMA head differs when evolved params differ."""
        default_agent = wf.build_evolved_ga_agent(None)
        evolved = {
            "sma_short": 8, "sma_long": 60,
            "rsi_overbought": 80.0, "rsi_oversold": 22.0, "max_gap_pct": 0.05,
            "min_confidence": 0.33,
        }
        evolved_agent = wf.build_evolved_ga_agent(evolved)

        # The SMA-crossover head is strategy[0]; its thresholds must reflect evolved.
        head = evolved_agent._strategies[0]
        assert head.rsi_overbought == pytest.approx(80.0)
        assert head.rsi_oversold == pytest.approx(22.0)
        # And it must actually DIFFER from the default-built head.
        dft_head = default_agent._strategies[0]
        assert (head.rsi_overbought, head.rsi_oversold) != \
               (dft_head.rsi_overbought, dft_head.rsi_oversold)

    def test_settings_and_risk_config_carry_evolved_values(self):
        evolved = {
            "sma_short": 7, "sma_long": 55,
            "rsi_overbought": 78.0, "rsi_oversold": 25.0, "max_gap_pct": 0.04,
            "min_confidence": 0.37,
        }
        settings = wf.settings_from_evolved(evolved)
        risk_cfg = wf.risk_config_from_evolved(evolved)
        assert settings.sma_short == 7
        assert settings.sma_long == 55
        assert settings.rsi_overbought == pytest.approx(78.0)
        # min_confidence is a RiskConfig field, not a Settings field.
        assert risk_cfg.min_confidence == pytest.approx(0.37)

    def test_main_runs_gate_on_evolved_ga_and_passes_only_on_fraction(
        self, monkeypatch
    ):
        """End-to-end on main(): with a synthetic per-window Sharpe set,
        the verdict PASSES iff > 2/3 of GA windows are positive, AND main()
        evaluated the EVOLVED config (best_config), not the defaults."""
        sentinel_evolved = {
            "sma_short": 9, "sma_long": 58,
            "rsi_overbought": 79.0, "rsi_oversold": 21.0, "max_gap_pct": 0.045,
            "min_confidence": 0.31,
        }
        # main() must consult the EVOLVED config.
        monkeypatch.setattr(wf, "load_evolved_config", lambda: sentinel_evolved)

        # Record what settings/risk_config the gate actually certifies, and feed
        # synthetic per-window Sharpes so we never touch a backtest / CSV.
        seen = {"settings": None, "risk_config": None, "ga_factory_ids": set()}

        # GA: 2 of 3 windows positive -> kill-criterion satisfied.
        ga_sharpe_by_window = {"W1": 0.4, "W2": 0.3, "W3": -0.5}
        # Make a small 3-window WINDOWS so the math is transparent.
        monkeypatch.setattr(wf, "WINDOWS", [
            ("W1", "2020-01-01", "2020-12-31"),
            ("W2", "2021-01-01", "2021-12-31"),
            ("W3", "2022-01-01", "2022-12-31"),
        ])

        def fake_run_window(factory, start, end, label="", settings=None,
                            risk_config=None):
            seen["settings"] = settings
            seen["risk_config"] = risk_config
            win = label.rsplit("_", 1)[0]      # "W1_GA" -> "W1"
            tag = label.rsplit("_", 1)[1]      # -> "GA"
            if tag == "GA":
                # Build the agent so we can assert it is the EVOLVED one.
                agent = factory()
                seen["ga_factory_ids"].add(
                    (agent._strategies[0].rsi_overbought,
                     agent._strategies[0].rsi_oversold))
                sharpe = ga_sharpe_by_window[win]
            elif tag == "XS":
                sharpe = 0.1
            else:  # BH baseline — deliberately huge so the OLD 'beats_bh' logic
                   # would have flipped the verdict; under the fix it's ignored.
                sharpe = 5.0
            return {
                "label": label, "start": start, "end": end, "bars": 100,
                "n_symbols": 5, "total_return": 0.1, "sharpe": sharpe,
                "max_drawdown": 0.1, "n_fills": 1, "n_trades": 1,
                "win_rate": 0.5, "final_equity": 110000.0,
            }

        monkeypatch.setattr(wf, "run_window", fake_run_window)

        gate = wf.main()

        # (a) The gate evaluated the EVOLVED config: settings + risk_config carry
        #     evolved values, and the GA agent built reflected evolved thresholds.
        assert seen["settings"].rsi_overbought == pytest.approx(79.0)
        assert seen["risk_config"].min_confidence == pytest.approx(0.31)
        assert (79.0, 21.0) in seen["ga_factory_ids"]

        # (b) PASS because 2/3 GA windows are positive — NOT because B&H Sharpe
        #     was huge (that path is now a diagnostic).
        assert gate.passed is True
        assert gate.n_positive == 2
        assert gate.n_windows == 3

    def test_main_fails_when_ga_below_fraction(self, monkeypatch):
        """Same harness, but only 1/3 GA windows positive -> FAIL, regardless of
        a sky-high B&H Sharpe (proves B&H no longer rescues the verdict)."""
        monkeypatch.setattr(wf, "load_evolved_config", lambda: None)
        monkeypatch.setattr(wf, "WINDOWS", [
            ("W1", "2020-01-01", "2020-12-31"),
            ("W2", "2021-01-01", "2021-12-31"),
            ("W3", "2022-01-01", "2022-12-31"),
        ])
        ga_sharpe_by_window = {"W1": 0.4, "W2": -0.3, "W3": -0.5}  # 1/3 positive

        def fake_run_window(factory, start, end, label="", settings=None,
                            risk_config=None):
            win = label.rsplit("_", 1)[0]
            tag = label.rsplit("_", 1)[1]
            if tag == "GA":
                sharpe = ga_sharpe_by_window[win]
            elif tag == "XS":
                sharpe = 2.0          # XS great, GA bad — must still FAIL on GA
            else:
                sharpe = 9.0          # B&H enormous — must be ignored
            return {
                "label": label, "start": start, "end": end, "bars": 100,
                "n_symbols": 5, "total_return": 0.1, "sharpe": sharpe,
                "max_drawdown": 0.1, "n_fills": 1, "n_trades": 1,
                "win_rate": 0.5, "final_equity": 110000.0,
            }

        monkeypatch.setattr(wf, "run_window", fake_run_window)
        gate = wf.main()
        assert gate.passed is False
        assert gate.n_positive == 1


# ════════════════════════════════════════════════════════════════════════════
# H7 — untested individuals must NOT outrank evaluated ones via the 0.0 seed
# ════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def evo(tmp_path, monkeypatch):
    """A ConfigEvolutionAgent whose population file lives in a temp dir, so the
    test never reads or writes the real evo_population.json."""
    monkeypatch.setattr(ce, "EVO_PATH", tmp_path / "evo_population.json")
    return ce.ConfigEvolutionAgent(rng_seed=7)


class TestH7UntestedNotPreferred:

    def test_fresh_individuals_seeded_to_neg_inf_not_zero(self, evo):
        # The whole bug: fresh individuals USED to be 0.0. They must now be -inf.
        assert ce.UNEVALUATED_FITNESS == float("-inf")
        assert all(ind.score == float("-inf") for ind in evo._pop)
        assert all(ind.evals == 0 for ind in evo._pop)

    def test_tested_negative_beats_fresh_in_best_config(self, evo):
        """A tested-but-below-average individual (negative normalised score) must
        be reported as best over never-evaluated 0.0-seeded ones."""
        target = dict(evo._pop[0].params)
        # Zero-centred normalised score will be negative for a below-baseline run.
        evo.record_score(target, -3.0, scenario_type="")
        assert evo._pop[0].evals == 1
        assert evo._pop[0].score == pytest.approx(-3.0)
        # best_config must pick the only evaluated one, NOT a fresh 0.0/-inf peer.
        assert evo.best_config() == target

    def test_tournament_never_picks_untested_over_tested(self, evo):
        """Across many draws, a tournament must never return an unevaluated
        individual when at least one evaluated individual exists."""
        evo.record_score(dict(evo._pop[3].params), -2.5, scenario_type="")
        for _ in range(200):
            winner = evo._tournament_select()
            assert winner.evals > 0, "tournament picked an UNTESTED individual"

    def test_evolve_step_deferred_until_all_evaluated(self, evo):
        """With REPLACE_EVERY(10) < POPULATION_SIZE(20), the cull must NOT fire
        while untested individuals remain — otherwise it ranks them by seed."""
        original_params = [dict(ind.params) for ind in evo._pop]
        # Trigger record_score REPLACE_EVERY times, but evaluate only ONE distinct
        # individual repeatedly so the population is never fully evaluated.
        p = dict(evo._pop[0].params)
        for _ in range(ce.REPLACE_EVERY):
            evo.record_score(p, -1.0, scenario_type="")
        # No individual should have been replaced (params unchanged), because
        # the population still contains evals==0 members.
        current_params = [ind.params for ind in evo._pop]
        assert current_params == original_params, (
            "_evolve_step culled before every individual had a trial"
        )

    def test_evolve_step_runs_once_population_fully_evaluated(self, evo):
        """Sanity: once every individual is evaluated, evolution DOES proceed
        (the gate is a deferral, not a permanent block) — and the best evaluated
        individual is never culled.

        We drive _evolve_step() directly (rather than via record_score's
        REPLACE_EVERY auto-trigger) so the assertions observe a single, known
        evolution event with the whole population evaluated first.
        """
        # Give every individual a distinct, unique score so 'best' is unambiguous
        # and survives the hall-of-fame top-3 preservation.
        for i, ind in enumerate(evo._pop):
            # Assign the score directly to avoid record_score's REPLACE_EVERY
            # auto-trigger firing mid-loop and mutating the population.
            ind.score = 100.0 - i      # ind[0] best (100), strictly decreasing
            ind.evals = 1
        assert all(ind.evals >= 1 for ind in evo._pop)
        best_before = evo.best_config()

        # All evaluated -> the H7 deferral gate lets evolution run.
        evo._evolve_step()

        # The previous best (an EVALUATED individual) survives the cull.
        assert any(ind.params == best_before for ind in evo._pop), (
            "evolution culled the best evaluated individual"
        )
        # And evolution actually did something: at least one fresh (-inf) child exists.
        assert any(ind.score == float("-inf") and ind.evals == 0
                   for ind in evo._pop)

    def test_record_score_auto_trigger_defers_then_evolves(self, evo):
        """Through the real record_score path: the cull does NOT fire while
        untested individuals remain, and DOES once all are evaluated.

        REPLACE_EVERY(10) < POPULATION_SIZE(20): the first auto-trigger (10th
        score) lands while individuals 10..19 are still untested -> deferred /
        no replacement. Evaluating all 20 then triggers a real evolution."""
        # Phase 1: evaluate only individual 0, ten times -> 10th call triggers
        # _evolve_step, but population still has evals==0 members -> deferred.
        snapshot = [dict(ind.params) for ind in evo._pop]
        p0 = dict(evo._pop[0].params)
        for _ in range(ce.REPLACE_EVERY):
            evo.record_score(p0, -1.0, scenario_type="")
        assert [ind.params for ind in evo._pop] == snapshot, (
            "deferred evolve still culled untested individuals"
        )
        # Phase 2: evaluate the remaining 19 so the whole population has a trial.
        # (Auto-triggers at total=20 still find untested members 11..19 -> deferred.)
        for ind in evo._pop[1:]:
            evo.record_score(dict(ind.params), -2.0, scenario_type="")
        assert all(ind.evals >= 1 for ind in evo._pop)
        # Phase 3: drive scores up to the next REPLACE_EVERY boundary; now that
        # min(evals) >= 1 the gate lets evolution actually fire.
        while evo._evals % ce.REPLACE_EVERY != 0:
            evo.record_score(p0, -1.0, scenario_type="")
        assert any(ind.score == float("-inf") and ind.evals == 0
                   for ind in evo._pop), "evolution never fired once fully evaluated"
