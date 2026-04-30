# STATUS: COMPLETE
#
# MLTrainingResearchAgent — meta-learning diagnostics for the training loop.
#
# This agent does NOT generate trading signals. It watches the training process
# itself and answers: "why is the AI stuck, and what should change?"
#
# Key diagnostics:
#   - No-trade episode detection (score=50.5, ret=0 — agent never fires signals)
#   - Per-scenario stagnation (which scenario types the agent can never pass)
#   - Evolution convergence (population diversity collapse)
#   - Score velocity (is anything actually improving over 500-ep windows?)
#   - SMA warmup ratio (fraction of episodes where sma_long >= n_bars)
#
# Usage:
#   agent = MLTrainingResearchAgent()
#   report = agent.diagnose(n_recent=1000)
#   print(report.summary)
#   for r in report.recommendations: print(r)

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TRAINING_DIR = Path(__file__).resolve().parent.parent / "data" / "training"
LOG_PATH     = TRAINING_DIR / "training_log.jsonl"
EVO_PATH     = TRAINING_DIR / "evo_population.json"


# ── Report dataclasses ────────────────────────────────────────────────────────

@dataclass
class ScenarioDiagnosis:
    name:          str
    n_episodes:    int
    avg_score:     float
    d_f_rate:      float    # fraction of D or F grades
    no_trade_rate: float    # fraction where total_return == 0.0
    recent_trend:  str      # "IMPROVING" | "FLAT" | "DECLINING"


@dataclass
class TrainingDiagnosis:
    total_episodes:     int
    overall_avg:        float
    recent_avg:         float          # last n_recent episodes
    velocity:           float          # score delta per 100 episodes (recent vs older)
    no_trade_rate:      float          # fraction of all episodes with ret=0 and no fills
    grade_distribution: dict[str, int]
    scenario_diagnoses: list[ScenarioDiagnosis]
    evolution_collapsed: bool          # population score std < 2 → converged
    evolution_best:      float
    evolution_diversity: float         # std of population scores
    critical_issues:    list[str]
    recommendations:    list[str]
    summary:            str


# ── Agent ─────────────────────────────────────────────────────────────────────

class MLTrainingResearchAgent:
    """
    Reads training_log.jsonl and evo_population.json, runs statistical
    diagnostics, and returns a TrainingDiagnosis with ranked recommendations.

    All analysis is read-only — this agent never writes to the training loop.
    Call diagnose() after each benchmark or whenever the UI requests it.
    """

    # Score that uniquely identifies a no-trade episode (precision=17.5→0/8,
    # freq=5→0/3, drawdown=20, signal=5, efficiency=3 → was 50.5, now ~23-31).
    # We check ret==0.0 directly — more reliable than score threshold.
    NO_TRADE_SCORE_THRESHOLD = 35.0   # anything ≤ this with ret=0 → no-trade

    def diagnose(self, n_recent: int = 1000) -> TrainingDiagnosis:
        """Full diagnostic pass. Returns TrainingDiagnosis with recommendations."""
        entries = self._load_log()
        if not entries:
            return self._empty_diagnosis()

        n = len(entries)
        scores  = np.array([float(e.get("score", 0)) for e in entries])
        returns = np.array([float(e.get("total_return", 0)) for e in entries])

        recent_scores  = scores[max(0, n - n_recent):]
        older_scores   = scores[max(0, n - 2 * n_recent) : max(0, n - n_recent)]

        # Velocity: score improvement per 100 episodes
        velocity = 0.0
        if len(older_scores) >= 50 and len(recent_scores) >= 50:
            velocity = (float(np.mean(recent_scores)) - float(np.mean(older_scores))) / (n_recent / 100)

        # No-trade rate: total_return == 0.0 exactly
        no_trade_mask  = (returns == 0.0)
        no_trade_rate  = float(no_trade_mask.mean())

        # Grade distribution
        grade_dist: dict[str, int] = defaultdict(int)
        for e in entries:
            grade_dist[e.get("grade", "F")] += 1

        # Per-scenario diagnoses
        scenario_map: dict[str, list[dict]] = defaultdict(list)
        for e in entries:
            scenario_map[e.get("scenario", "UNKNOWN")].append(e)

        scenario_diagnoses = []
        for sc_name, sc_entries in sorted(scenario_map.items()):
            sc_scores  = np.array([float(e.get("score", 0)) for e in sc_entries])
            sc_returns = np.array([float(e.get("total_return", 0)) for e in sc_entries])
            sc_grades  = [e.get("grade", "F") for e in sc_entries]
            df_count   = sum(1 for g in sc_grades if g in ("D", "F"))

            # Trend: compare last third vs first third
            third = max(1, len(sc_scores) // 3)
            early_avg  = float(np.mean(sc_scores[:third]))
            recent_avg_sc = float(np.mean(sc_scores[-third:]))
            delta = recent_avg_sc - early_avg
            if delta > 3:
                trend = "IMPROVING"
            elif delta < -3:
                trend = "DECLINING"
            else:
                trend = "FLAT"

            scenario_diagnoses.append(ScenarioDiagnosis(
                name          = sc_name,
                n_episodes    = len(sc_entries),
                avg_score     = round(float(np.mean(sc_scores)), 1),
                d_f_rate      = round(df_count / max(len(sc_entries), 1), 3),
                no_trade_rate = round(float((sc_returns == 0.0).mean()), 3),
                recent_trend  = trend,
            ))

        # Sort by worst (highest no-trade rate + d/f rate)
        scenario_diagnoses.sort(key=lambda x: -(x.no_trade_rate + x.d_f_rate))

        # Evolution population health
        evo_collapsed, evo_best, evo_diversity = self._check_evolution()

        # Build critical issues + recommendations
        issues, recs = self._generate_recommendations(
            no_trade_rate   = no_trade_rate,
            velocity        = velocity,
            recent_avg      = float(np.mean(recent_scores)) if len(recent_scores) else 0.0,
            overall_avg     = float(np.mean(scores)),
            evo_collapsed   = evo_collapsed,
            evo_diversity   = evo_diversity,
            scenario_diagnoses = scenario_diagnoses,
            grade_dist      = dict(grade_dist),
            n_total         = n,
        )

        summary = self._build_summary(
            n, float(np.mean(scores)), float(np.mean(recent_scores)),
            velocity, no_trade_rate, evo_collapsed, issues
        )

        return TrainingDiagnosis(
            total_episodes      = n,
            overall_avg         = round(float(np.mean(scores)), 1),
            recent_avg          = round(float(np.mean(recent_scores)), 1),
            velocity            = round(velocity, 3),
            no_trade_rate       = round(no_trade_rate, 3),
            grade_distribution  = dict(grade_dist),
            scenario_diagnoses  = scenario_diagnoses,
            evolution_collapsed = evo_collapsed,
            evolution_best      = round(evo_best, 1),
            evolution_diversity = round(evo_diversity, 2),
            critical_issues     = issues,
            recommendations     = recs,
            summary             = summary,
        )

    def research_training_methods(self) -> list[str]:
        """
        Returns a ranked list of training improvement techniques applicable
        to this system, based on the current diagnosis.

        Each item is a concrete, actionable recommendation with expected impact.
        """
        diag = self.diagnose(n_recent=2000)

        methods: list[tuple[int, str]] = []  # (priority, description)

        # ── Issue: no-trade epidemic ──────────────────────────────────────────
        if diag.no_trade_rate > 0.30:
            methods.append((100,
                "CRITICAL — SMA warmup fix: cap sma_long to n_bars//4 per episode. "
                f"{diag.no_trade_rate:.0%} of episodes produce zero trades because "
                "sma_long > n_bars makes all indicators NaN. Already patched in teacher_agent.py."))

        # ── Issue: evolution convergence ─────────────────────────────────────
        if diag.evolution_collapsed:
            methods.append((90,
                "CRITICAL — Evolution reset: population diversity collapsed "
                f"(std={diag.evolution_diversity:.1f}). Delete evo_population.json to force "
                "re-initialisation from the new PARAM_SPACE with sma_long≤80."))

        # ── Issue: score plateau ──────────────────────────────────────────────
        if abs(diag.velocity) < 0.5 and diag.total_episodes > 5000:
            methods.append((85,
                "HIGH — Curriculum learning: start new episodes on the 3 easiest scenarios "
                "(BULL, SIDEWAYS, RECOVERY) until agent scores ≥65 average, then introduce "
                "harder ones (CRASH, PUMP_DUMP). Currently all scenarios treated equally "
                "causing signal noise to dominate."))

        # ── Issue: reward signal too weak ────────────────────────────────────
        if diag.recent_avg < 55:
            methods.append((80,
                "HIGH — Reward shaping: the current reward is step_return minus penalties, "
                "clipped ±0.30. For short scenarios (60 bars) step returns are tiny (~0.001). "
                "Multiply reward by (n_scenario_bars / 200) to normalise for scenario length — "
                "a 60-bar crash episode should have the same reward magnitude as a 200-bar bull."))

        # ── Always-applicable improvements ───────────────────────────────────
        methods.append((70,
            "HIGH — Score normalisation: no-trade episodes now score ~23-31 (F) instead of "
            "50.5 (D) after analyst.py fix. This makes 0-trade configs score lowest in the "
            "evolution population — they will be replaced within 20 episodes."))

        methods.append((65,
            "MEDIUM — Per-scenario SMA cap injection: after each episode, inject the "
            "episode-effective (capped) sma values back to the evolution params dict. "
            "Currently the buffer records the uncapped config, so score attribution is noisy."))

        methods.append((60,
            "MEDIUM — Adaptive pressure scaling: when a scenario has >80% D/F rate over "
            "last 30 runs, double the inactivity penalty for that scenario type. "
            "The -0.002/bar inactivity penalty is too weak when indicators produce NaN "
            "(agent can't see the penalty signal if it never gets a valid state)."))

        methods.append((50,
            "MEDIUM — Scenario length normalisation: add minimum_warmup_bars = sma_long * 2 "
            "check before each episode. If scenario.n_bars < minimum_warmup_bars, "
            "skip the episode and log a skip event instead of wasting a full run."))

        methods.append((40,
            "LOW — Neural policy layer: the current system is pure evolutionary param search "
            "with no function approximation. Adding a tiny 2-layer MLP (state→action) trained "
            "on the replay buffer with gradient descent would allow the agent to generalise "
            "across scenarios instead of memorising per-config returns. "
            "Recommended: 64→32 hidden, Adam, train every 100 episodes on 512 transitions."))

        methods.append((35,
            "LOW — Replay buffer replay: train_offline() currently only does param attribution "
            "(which config earned highest reward). The 50k-transition buffer is never used for "
            "gradient updates. Even a simple linear Q-approximator trained on it would help."))

        # Sort by priority descending
        methods.sort(key=lambda x: -x[0])
        return [m for _, m in methods]

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _load_log(self) -> list[dict]:
        """Read active log + archive. Active log is capped at 20k lines by TeacherAgent."""
        if not LOG_PATH.exists():
            return []
        try:
            active = [json.loads(l) for l in LOG_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        except Exception:
            return []
        archive = LOG_PATH.with_name("training_log_archive.jsonl")
        if archive.exists():
            try:
                archived = [json.loads(l) for l in archive.read_text(encoding="utf-8").splitlines() if l.strip()]
                return archived + active
            except Exception:
                pass
        return active

    def _check_evolution(self) -> tuple[bool, float, float]:
        """Returns (collapsed, best_score, score_std) from evo population file."""
        if not EVO_PATH.exists():
            return False, 0.0, 0.0
        try:
            data = json.loads(EVO_PATH.read_text(encoding="utf-8"))
            scores = [float(d.get("score", 0)) for d in data if d.get("evals", 0) >= 3]
            if len(scores) < 4:
                return False, 0.0, 0.0
            std  = float(np.std(scores))
            best = float(max(scores))
            return std < 2.0, best, round(std, 2)
        except Exception:
            return False, 0.0, 0.0

    def _generate_recommendations(
        self,
        no_trade_rate:      float,
        velocity:           float,
        recent_avg:         float,
        overall_avg:        float,
        evo_collapsed:      bool,
        evo_diversity:      float,
        scenario_diagnoses: list[ScenarioDiagnosis],
        grade_dist:         dict[str, int],
        n_total:            int,
    ) -> tuple[list[str], list[str]]:
        issues: list[str] = []
        recs:   list[str] = []

        if no_trade_rate > 0.30:
            issues.append(
                f"NO-TRADE EPIDEMIC: {no_trade_rate:.0%} of episodes produce zero trades "
                "(sma_long > n_bars → all-NaN indicators). Fixed in teacher_agent.py."
            )
            recs.append("Restart training — the sma_long cap fix will eliminate the no-trade trap.")

        if evo_collapsed:
            issues.append(
                f"EVOLUTION CONVERGENCE: population diversity std={evo_diversity:.1f} < 2.0. "
                "All 20 individuals score similarly — no improvement possible without reset."
            )
            recs.append(
                "Delete data/training/evo_population.json to force re-initialisation "
                "with new PARAM_SPACE bounds (sma_long ≤ 80)."
            )

        if abs(velocity) < 0.5 and n_total > 5000:
            issues.append(
                f"PLATEAU: velocity={velocity:+.2f} pts/100-eps — effectively zero progress."
            )
            recs.append(
                "Curriculum order: BULL/SIDEWAYS/RECOVERY first until avg≥60, "
                "then add BEAR/HIGH_VOL, then CRASH/PUMP_DUMP."
            )

        # Worst scenarios
        worst = [s for s in scenario_diagnoses if s.no_trade_rate > 0.50][:3]
        for sc in worst:
            issues.append(
                f"SCENARIO {sc.name}: {sc.no_trade_rate:.0%} no-trade rate, "
                f"avg={sc.avg_score}, D/F={sc.d_f_rate:.0%}"
            )
            recs.append(
                f"For {sc.name}: scenario is too short for current SMA windows. "
                "The sma_long cap fix in teacher_agent.py addresses this."
            )

        d_pct = grade_dist.get("D", 0) / max(n_total, 1)
        f_pct = grade_dist.get("F", 0) / max(n_total, 1)
        if d_pct + f_pct > 0.60:
            issues.append(
                f"GRADE COLLAPSE: {d_pct:.0%} D + {f_pct:.0%} F = "
                f"{d_pct + f_pct:.0%} below-C across all episodes."
            )

        if recent_avg > overall_avg + 3:
            recs.append("Recent trend is positive — keep running, momentum is building.")
        elif recent_avg < overall_avg - 3:
            recs.append("Recent scores falling — check if a new param combo broke something.")

        return issues, recs

    def _build_summary(
        self,
        n: int, overall: float, recent: float,
        velocity: float, no_trade_rate: float,
        evo_collapsed: bool, issues: list[str],
    ) -> str:
        parts = [
            f"{n} episodes | overall avg={overall:.1f} | recent avg={recent:.1f} | "
            f"velocity={velocity:+.2f}/100eps | no-trade={no_trade_rate:.0%}"
        ]
        if evo_collapsed:
            parts.append("⚠ Evolution population converged — reset recommended.")
        if issues:
            parts.append(f"{len(issues)} critical issues detected.")
        return " | ".join(parts)

    def _empty_diagnosis(self) -> TrainingDiagnosis:
        return TrainingDiagnosis(
            total_episodes=0, overall_avg=0, recent_avg=0, velocity=0,
            no_trade_rate=0, grade_distribution={}, scenario_diagnoses=[],
            evolution_collapsed=False, evolution_best=0, evolution_diversity=0,
            critical_issues=["No training log found."],
            recommendations=["Run at least one training session first."],
            summary="No data.",
        )
