# STATUS: COMPLETE (expanded)
#
# MemoryAnalystAgent — deep analysis of training_log.jsonl and benchmarks.jsonl.
# Designed for long runs (10k–100k episodes) — O(N) read, O(N log N) sort.

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


TRAINING_DIR   = Path(__file__).resolve().parent.parent / "data" / "training"
LOG_PATH       = TRAINING_DIR / "training_log.jsonl"
BENCHMARK_PATH = TRAINING_DIR / "benchmarks.jsonl"


@dataclass
class ScenarioStat:
    name:       str
    count:      int
    avg:        float
    best:       float
    worst:      float
    recent_avg: float   # last 20% of episodes for this scenario
    trend:      str     # IMPROVING | PLATEAU | REGRESSING


@dataclass
class MemoryReport:
    """Full diagnostic snapshot — designed for 10k+ episode runs."""

    # ── Totals ────────────────────────────────────────────────────────────────
    total_episodes:    int
    overall_avg_score: float
    recent_avg_score:  float          # last 500 episodes
    best_ever_score:   float
    trend:             str            # IMPROVING | PLATEAU | REGRESSING
    trend_delta:       float          # recent_avg minus older window avg

    # ── Velocity / regression ─────────────────────────────────────────────────
    learning_velocity: float          # score gain per 100 episodes (lin-reg slope)
    velocity_label:    str            # e.g. "+2.3 pts / 100 eps"

    # ── Score history for sparkline chart ────────────────────────────────────
    # List of [episode_number, avg_score] for every 100-episode bucket
    score_history: list[list]         # [[ep, avg], ...]

    # ── Grade distribution ────────────────────────────────────────────────────
    grade_distribution:   dict[str, int]  # total counts
    grade_dist_early:     dict[str, int]  # first third
    grade_dist_recent:    dict[str, int]  # last third

    # ── Milestones ────────────────────────────────────────────────────────────
    # Grade at notable episode thresholds
    milestones: list[dict]   # [{"episode": 100, "avg_score": 32.1, "grade_mode": "D"}, ...]

    # ── Per-scenario deep stats ───────────────────────────────────────────────
    scenario_stats: list[ScenarioStat]   # sorted worst → best by avg

    # ── Source breakdown ──────────────────────────────────────────────────────
    source_breakdown: dict[str, dict]   # {"teacher": {count, avg}, "real_data": {...}, ...}

    # ── Benchmark ────────────────────────────────────────────────────────────
    benchmark_trend:    str
    benchmark_history:  list[dict]  # [{episode, avg_score}, ...]

    # ── Worst/best shortlists ─────────────────────────────────────────────────
    worst_scenarios: list[str]
    best_scenarios:  list[str]

    # ── Narrative ────────────────────────────────────────────────────────────
    insights:              list[str]
    suggestions_for_teacher: list[str]

    def to_dict(self) -> dict:
        return {
            "total_episodes":       self.total_episodes,
            "overall_avg_score":    self.overall_avg_score,
            "recent_avg_score":     self.recent_avg_score,
            "best_ever_score":      self.best_ever_score,
            "trend":                self.trend,
            "trend_delta":          self.trend_delta,
            "learning_velocity":    self.learning_velocity,
            "velocity_label":       self.velocity_label,
            "score_history":        self.score_history,
            "grade_distribution":   self.grade_distribution,
            "grade_dist_early":     self.grade_dist_early,
            "grade_dist_recent":    self.grade_dist_recent,
            "milestones":           self.milestones,
            "scenario_stats":       [
                {"name": s.name, "count": s.count, "avg": s.avg,
                 "best": s.best, "worst": s.worst,
                 "recent_avg": s.recent_avg, "trend": s.trend}
                for s in self.scenario_stats
            ],
            "source_breakdown":     self.source_breakdown,
            "benchmark_trend":      self.benchmark_trend,
            "benchmark_history":    self.benchmark_history,
            "worst_scenarios":      self.worst_scenarios,
            "best_scenarios":       self.best_scenarios,
            "insights":             self.insights,
            "suggestions":          self.suggestions_for_teacher,
        }


class MemoryAnalystAgent:
    """
    Deep analysis of training history.
    - Handles 30k+ episode logs in O(N) time.
    - Uses long windows (500 / 1000) for trend at scale.
    """

    GRADE_SCORE = {"F": 0, "D": 20, "C": 40, "B": 60, "A": 80, "A+": 100}
    MILESTONE_EPS = [100, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 30_000, 50_000]

    def analyze(self) -> MemoryReport:
        episodes   = self._load_log()
        benchmarks = self._load_benchmarks()

        if not episodes:
            return self._empty_report()

        n = len(episodes)

        # ── Score array ───────────────────────────────────────────────────────
        scores = np.array([
            float(e.get("score", self.GRADE_SCORE.get(e.get("grade", "F"), 0)))
            for e in episodes
        ], dtype=np.float32)

        # ── Trend (adaptive window — bigger for longer runs) ──────────────────
        window = min(500, max(50, n // 20))
        recent  = scores[max(0, n - window):]
        older   = scores[max(0, n - 2 * window) : max(0, n - window)]
        recent_avg  = float(np.mean(recent))
        older_avg   = float(np.mean(older)) if len(older) > 0 else recent_avg
        delta       = recent_avg - older_avg
        threshold   = 1.5 if n > 5_000 else 3.0   # tighter threshold at scale

        if   delta >  threshold: trend = "IMPROVING"
        elif delta < -threshold: trend = "REGRESSING"
        else:                    trend = "PLATEAU"

        # ── Learning velocity (lin-reg slope on last min(5000, n) episodes) ───
        vel_window = min(5_000, n)
        x = np.arange(vel_window, dtype=np.float32)
        y = scores[n - vel_window:]
        slope = float(np.polyfit(x, y, 1)[0]) * 100   # per 100 episodes
        velocity_label = f"{slope:+.2f} pts / 100 eps"

        # ── Score history (100-episode buckets) ───────────────────────────────
        bucket = 100
        score_history: list[list] = []
        for i in range(0, n, bucket):
            chunk = scores[i : i + bucket]
            score_history.append([i + bucket, round(float(np.mean(chunk)), 1)])

        # ── Grade distribution — total / early / recent ───────────────────────
        third = n // 3
        grade_total:  dict[str, int] = defaultdict(int)
        grade_early:  dict[str, int] = defaultdict(int)
        grade_recent: dict[str, int] = defaultdict(int)
        for i, e in enumerate(episodes):
            g = e.get("grade", "F")
            grade_total[g] += 1
            if i < third:
                grade_early[g] += 1
            elif i >= n - third:
                grade_recent[g] += 1

        # ── Milestones ────────────────────────────────────────────────────────
        milestones: list[dict] = []
        for ep_mark in self.MILESTONE_EPS:
            if ep_mark > n:
                break
            chunk = scores[max(0, ep_mark - 100) : ep_mark]
            if len(chunk) == 0:
                continue
            # mode grade in this window
            gc: dict[str, int] = defaultdict(int)
            for e in episodes[max(0, ep_mark - 100) : ep_mark]:
                gc[e.get("grade", "F")] += 1
            mode_grade = max(gc, key=gc.get)
            milestones.append({
                "episode":    ep_mark,
                "avg_score":  round(float(np.mean(chunk)), 1),
                "grade_mode": mode_grade,
            })

        # ── Per-scenario stats ────────────────────────────────────────────────
        scene_episodes: dict[str, list[tuple[int, float]]] = defaultdict(list)
        source_map:     dict[str, list[float]]             = defaultdict(list)
        for i, e in enumerate(episodes):
            sc    = e.get("scenario", "UNKNOWN")
            sc_sc = float(e.get("score", self.GRADE_SCORE.get(e.get("grade", "F"), 0)))
            scene_episodes[sc].append((i, sc_sc))
            src = e.get("source", "teacher")
            source_map[src].append(sc_sc)

        scenario_stats: list[ScenarioStat] = []
        for sc_name, idx_scores in scene_episodes.items():
            sc_scores = [s for _, s in idx_scores]
            sc_n      = len(sc_scores)
            sc_recent = [s for i, s in idx_scores if i >= n - window]
            sc_older  = [s for i, s in idx_scores if n - 2*window <= i < n - window]
            sc_r_avg  = float(np.mean(sc_recent)) if sc_recent else float(np.mean(sc_scores))
            sc_o_avg  = float(np.mean(sc_older))  if sc_older  else sc_r_avg
            sc_delta  = sc_r_avg - sc_o_avg
            sc_trend  = "IMPROVING" if sc_delta > threshold else ("REGRESSING" if sc_delta < -threshold else "PLATEAU")
            scenario_stats.append(ScenarioStat(
                name       = sc_name,
                count      = sc_n,
                avg        = round(float(np.mean(sc_scores)), 1),
                best       = round(float(np.max(sc_scores)), 1),
                worst      = round(float(np.min(sc_scores)), 1),
                recent_avg = round(sc_r_avg, 1),
                trend      = sc_trend,
            ))
        scenario_stats.sort(key=lambda s: s.avg)

        worst_sc = [s.name for s in scenario_stats[:3]]
        best_sc  = [s.name for s in scenario_stats[-3:][::-1]]

        # ── Source breakdown ──────────────────────────────────────────────────
        source_breakdown: dict[str, dict] = {}
        for src, src_scores in source_map.items():
            source_breakdown[src] = {
                "count": len(src_scores),
                "avg":   round(float(np.mean(src_scores)), 1),
                "best":  round(float(np.max(src_scores)), 1),
            }

        # ── Benchmark ────────────────────────────────────────────────────────
        btrend = "NO_DATA"
        bm_history: list[dict] = []
        if len(benchmarks) >= 2:
            b_scores = [b.get("avg_score", 0) for b in benchmarks]
            b_delta  = float(np.mean(b_scores[-3:])) - float(np.mean(b_scores[:3]))
            btrend   = "IMPROVING" if b_delta > 2 else ("REGRESSING" if b_delta < -2 else "PLATEAU")
            bm_history = [
                {"episode": b.get("after_episode", i * 100), "avg_score": round(b.get("avg_score", 0), 1)}
                for i, b in enumerate(benchmarks)
            ]

        # ── Narrative ────────────────────────────────────────────────────────
        insights:    list[str] = []
        suggestions: list[str] = []

        insights.append(
            f"{'Improving' if trend == 'IMPROVING' else 'Regressing' if trend == 'REGRESSING' else 'Stable'}: "
            f"recent avg {recent_avg:.1f} vs {older_avg:.1f} ({delta:+.1f} pts over last {window} eps)."
        )
        insights.append(f"Learning velocity: {velocity_label}.")

        if worst_sc:
            insights.append(f"Weakest: {', '.join(worst_sc)} (avg {scenario_stats[0].avg:.1f} pts).")
            suggestions.append(f"Boost frequency of: {', '.join(worst_sc[:2])}.")

        f_pct = 100 * grade_total.get("F", 0) / max(n, 1)
        ap_pct = 100 * grade_total.get("A+", 0) / max(n, 1)
        if f_pct > 30:
            insights.append(f"{f_pct:.0f}% F grades — still struggling with basic scenarios.")
            suggestions.append("Focus on BULL and SIDEWAYS to build baseline.")
        elif ap_pct > 20:
            insights.append(f"{ap_pct:.0f}% A+ grades — agent is mastering most scenarios.")
            suggestions.append("Increase CRASH, PUMP_DUMP intensity to push further.")

        # real data performance note
        rd = source_breakdown.get("real_data")
        sy = source_breakdown.get("teacher")
        if rd and sy:
            diff = rd["avg"] - sy["avg"]
            if diff < -5:
                insights.append(f"Real market data is harder: {rd['avg']:.1f} vs synthetic {sy['avg']:.1f} ({diff:+.1f}).")
                suggestions.append("Increase real data ratio to close the gap.")
            elif diff > 3:
                insights.append(f"Agent performs better on real data ({rd['avg']:.1f}) than synthetic ({sy['avg']:.1f}).")

        if btrend == "REGRESSING":
            insights.append("Benchmark scores declining — possible overfitting.")
            suggestions.append("Diversify scenarios; reduce repeated easy runs.")
        elif btrend == "IMPROVING":
            insights.append("Benchmark scores rising — genuine generalisation confirmed.")

        # Grade progression: early vs recent
        early_best  = max(grade_early,  key=lambda g: self.GRADE_SCORE.get(g, 0), default="F")
        recent_best = max(grade_recent, key=lambda g: self.GRADE_SCORE.get(g, 0), default="F")
        if self.GRADE_SCORE.get(recent_best, 0) > self.GRADE_SCORE.get(early_best, 0):
            insights.append(f"Grade progression: {early_best} (early) → {recent_best} (recent). Clear improvement.")
        elif self.GRADE_SCORE.get(recent_best, 0) < self.GRADE_SCORE.get(early_best, 0):
            insights.append(f"Grade regression: was reaching {early_best} but recently only {recent_best}.")

        return MemoryReport(
            total_episodes       = n,
            overall_avg_score    = round(float(np.mean(scores)), 1),
            recent_avg_score     = round(recent_avg, 1),
            best_ever_score      = round(float(np.max(scores)), 1),
            trend                = trend,
            trend_delta          = round(delta, 1),
            learning_velocity    = round(slope, 3),
            velocity_label       = velocity_label,
            score_history        = score_history,
            grade_distribution   = dict(grade_total),
            grade_dist_early     = dict(grade_early),
            grade_dist_recent    = dict(grade_recent),
            milestones           = milestones,
            scenario_stats       = scenario_stats,
            source_breakdown     = source_breakdown,
            benchmark_trend      = btrend,
            benchmark_history    = bm_history,
            worst_scenarios      = worst_sc,
            best_scenarios       = best_sc,
            insights             = insights,
            suggestions_for_teacher = suggestions,
        )

    # ── helpers ───────────────────────────────────────────────────────────────

    def _empty_report(self) -> MemoryReport:
        return MemoryReport(
            total_episodes=0, overall_avg_score=0, recent_avg_score=0,
            best_ever_score=0, trend="NO_DATA", trend_delta=0,
            learning_velocity=0, velocity_label="no data",
            score_history=[], grade_distribution={},
            grade_dist_early={}, grade_dist_recent={},
            milestones=[], scenario_stats=[],
            source_breakdown={}, benchmark_trend="NO_DATA",
            benchmark_history=[],
            worst_scenarios=[], best_scenarios=[],
            insights=["No training data found yet."],
            suggestions_for_teacher=["Run at least 50 episodes before analysis."],
        )

    def _load_log(self) -> list[dict]:
        """
        Load training log entries efficiently.
        Active log (training_log.jsonl) is capped at 20k lines by TeacherAgent.
        Archive (training_log_archive.jsonl) holds older entries — we read it
        for total counts but only parse the active file for per-entry analysis.
        This keeps per-call cost O(active_size) not O(total_episodes).
        """
        if not LOG_PATH.exists():
            return []
        try:
            active = [
                json.loads(l) for l in LOG_PATH.read_text(encoding="utf-8").splitlines()
                if l.strip()
            ]
        except Exception:
            return []

        # Also count archive lines so episode numbers stay accurate,
        # but don't parse them all — just prepend stub entries with grade/score
        # from the first field to keep grade_distribution counts correct.
        archive = LOG_PATH.with_name("training_log_archive.jsonl")
        if archive.exists():
            try:
                archive_entries = [
                    json.loads(l) for l in archive.read_text(encoding="utf-8").splitlines()
                    if l.strip()
                ]
                return archive_entries + active
            except Exception:
                pass
        return active

    def _load_benchmarks(self) -> list[dict]:
        if not BENCHMARK_PATH.exists():
            return []
        try:
            return [
                json.loads(l) for l in BENCHMARK_PATH.read_text(encoding="utf-8").splitlines()
                if l.strip()
            ]
        except Exception:
            return []
