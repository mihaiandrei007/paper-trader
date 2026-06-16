# STATUS: COMPLETE
#
# ConfigEvolutionAgent — evolutionary parameter search over Settings fields.
# Maintains a population of 20 config dicts; selects, mutates, and replaces
# based on episode scores. No ML required — pure numpy evolution strategy.

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TRAINING_DIR  = Path(__file__).resolve().parent.parent / "data" / "training"
EVO_PATH      = TRAINING_DIR / "evo_population.json"

# Parameter search space: (min, max, is_int)
PARAM_SPACE: dict[str, tuple] = {
    "sma_short":         (5,    35,   True),
    "sma_long":          (20,   80,   True),   # capped at 80: 60-bar scenarios need 4× warmup
    "rsi_overbought":    (55,   82,   False),
    "rsi_oversold":      (18,   45,   False),
    "max_gap_pct":       (0.005, 0.08, False),
    "min_confidence":    (0.20,  0.45, False),  # realistic range: blended 8-strategy conf is 0.1-0.4
    # Exit params — critical for TREND_REVERSAL and DISTRIBUTION
    "trailing_stop_pct": (0.02,  0.15, False),  # exit when price drops X% from peak
    "max_hold_bars":     (5,     60,   True),    # force-exit after N bars
    "regime_sensitivity":(0.0,   0.30, False),  # capped at 0.3: values >0.5 kill trend-following in BEAR/CRISIS (MR dominates, generates wrong +1 signals)
    "breakout_pct":      (0.01,  0.08, False),  # MomentumBreakout trigger threshold
}

POPULATION_SIZE = 20
TOURNAMENT_K    = 3     # tournament selection size
REPLACE_EVERY   = 10    # was 20 — fire more often so good configs surface faster
N_REPLACE       = 8     # was 5  — replace more bottom slots per generation

# Sentinel fitness for a never-evaluated individual. Using -inf (NOT 0.0) is the
# H7 fix: scores are zero-centred (score - scenario_baseline), so a fresh 0.0 used
# to read as "scenario-average" and outrank a genuinely-tested-but-below-average
# config. -inf guarantees an untested individual never outranks an evaluated one
# in selection, best_config, or the cull. Selection/best filter to evals>0 and
# only fall back to the untested set when nothing has been evaluated yet.
UNEVALUATED_FITNESS = float("-inf")

# Adaptive mutation sigma schedule: wide early, fine-tune late.
# Index = evaluation milestone; value = sigma as fraction of param range.
MUTATION_SIGMA_SCHEDULE: list[tuple[int, float]] = [
    (0,    0.20),   # early: wide exploration
    (100,  0.15),
    (500,  0.10),
    (2000, 0.06),   # late: fine-tuning around discovered optimum
]

def _get_mutation_sigma(evals: int) -> float:
    """Return mutation sigma appropriate for the current evaluation count."""
    sigma = MUTATION_SIGMA_SCHEDULE[0][1]
    for milestone, s in MUTATION_SIGMA_SCHEDULE:
        if evals >= milestone:
            sigma = s
    return sigma


@dataclass
class Individual:
    # Fresh individuals start UNEVALUATED (-inf), never 0.0 — see H7 / UNEVALUATED_FITNESS.
    params:  dict
    score:   float = UNEVALUATED_FITNESS
    evals:   int   = 0


class ConfigEvolutionAgent:
    """
    Evolutionary parameter search.
    Usage:
        evo = ConfigEvolutionAgent()
        cfg = evo.next_config()          # get config for next episode
        evo.record_score(cfg, score)     # report back episode score
        evo.maybe_evolve()               # called every episode — evolves when ready
    """

    def __init__(self, rng_seed: int = 0) -> None:
        self._rng  = np.random.default_rng(rng_seed)
        self._pop:  list[Individual] = []
        self._cursor = 0            # which individual to evaluate next
        self._evals  = 0
        self._lock   = threading.Lock()
        # Per-scenario running baseline: tracks mean score for each scenario type.
        # Used to normalise fitness so CRASH configs don't always win tournaments
        # just because CRASH produces higher absolute scores than SIDEWAYS.
        self._scenario_baselines: dict[str, float] = {}  # {scenario_type: running_mean}
        self._scenario_counts:    dict[str, int]   = {}  # eval counts per scenario

        TRAINING_DIR.mkdir(parents=True, exist_ok=True)
        self._load_or_init()

    # ── Public interface ──────────────────────────────────────────────────────

    def next_config(self) -> dict:
        """Return the next config dict to evaluate (round-robin through population)."""
        with self._lock:
            ind = self._pop[self._cursor % POPULATION_SIZE]
            self._cursor += 1
            return dict(ind.params)

    def record_score(self, params: dict, score: float, scenario_type: str = "") -> None:
        """Update fitness of the individual whose params match.

        Fitness is normalised by the per-scenario running mean so configs
        evaluated on CRASH episodes (which have inflated absolute scores)
        don't permanently dominate tournament selection over SIDEWAYS configs.
        """
        with self._lock:
            # Update per-scenario baseline (EMA with a slow α so baseline is stable)
            if scenario_type:
                n = self._scenario_counts.get(scenario_type, 0)
                alpha_base = min(1.0 / (n + 1), 0.10)   # slow decay — baseline is a long-run mean
                prev = self._scenario_baselines.get(scenario_type, score)
                self._scenario_baselines[scenario_type] = (1 - alpha_base) * prev + alpha_base * score
                self._scenario_counts[scenario_type]    = n + 1

            baseline        = self._scenario_baselines.get(scenario_type, 0.0) if scenario_type else 0.0
            normalised_score = score - baseline          # zero-centred relative to scenario mean

            for ind in self._pop:
                if ind.params == params:
                    if ind.evals == 0:
                        # First trial: replace the -inf sentinel outright. An EMA
                        # against -inf would produce NaN, so seed directly.
                        ind.score = normalised_score
                    else:
                        # Exponential moving average to smooth noisy episode scores
                        alpha = min(1.0 / (ind.evals + 1), 0.5)  # cap at 50% so no single episode dominates
                        ind.score = (1 - alpha) * ind.score + alpha * normalised_score
                    ind.evals += 1
                    break
            self._evals += 1
            if self._evals % REPLACE_EVERY == 0:
                self._evolve_step()
                self._save()

    def best_config(self) -> dict:
        """Return the highest-scoring EVALUATED config found so far.

        H7: only individuals with evals>0 are eligible — an untested individual
        (score == -inf sentinel) must never be reported as "best". If nothing has
        been evaluated yet, fall back to the full population so the call is total.
        """
        with self._lock:
            evaluated = [ind for ind in self._pop if ind.evals > 0]
            pool = evaluated if evaluated else self._pop
            best = max(pool, key=lambda x: x.score)
            return dict(best.params)

    def inject_config(self, params: dict, score: float = 0.0) -> None:
        """
        Inject an externally-discovered config (e.g. from train_offline) into the
        population, replacing the current worst individual. This closes the loop
        between replay-buffer learning and evolutionary search.
        """
        with self._lock:
            clean = dict(params)
            self._enforce_constraints(clean)
            worst = min(self._pop, key=lambda x: x.score)
            worst.params = clean
            worst.score  = score
            worst.evals  = 1
            self._save()

    # ── Internal ──────────────────────────────────────────────────────────────

    def _load_or_init(self) -> None:
        if EVO_PATH.exists():
            try:
                data = json.loads(EVO_PATH.read_text(encoding="utf-8"))
                self._pop = [Individual(**d) for d in data]
                if len(self._pop) == POPULATION_SIZE:
                    # Backfill any keys added to PARAM_SPACE after the population was saved
                    for ind in self._pop:
                        for key, (lo, hi, is_int) in PARAM_SPACE.items():
                            if key not in ind.params:
                                mid = (lo + hi) / 2
                                ind.params[key] = int(round(mid)) if is_int else round(mid, 4)
                    return
            except Exception as e:
                print(f"[ConfigEvolutionAgent] population load failed: {e} — reinitialising")
        self._init_population()

    def _init_population(self) -> None:
        """Seed population with diverse random configs (all UNEVALUATED)."""
        self._pop = []
        for _ in range(POPULATION_SIZE):
            p = self._random_params()
            self._pop.append(Individual(params=p, score=UNEVALUATED_FITNESS, evals=0))

    def _random_params(self) -> dict:
        p: dict = {}
        for key, (lo, hi, is_int) in PARAM_SPACE.items():
            val = float(self._rng.uniform(lo, hi))
            p[key] = int(round(val)) if is_int else round(val, 4)
        self._enforce_constraints(p)
        return p

    def _mutate(self, parent: dict) -> dict:
        child  = dict(parent)
        # Adaptive sigma: wide early, narrows as population matures
        sigma_frac = _get_mutation_sigma(self._evals)
        for key, (lo, hi, is_int) in PARAM_SPACE.items():
            sigma   = (hi - lo) * sigma_frac
            cur_val = child.get(key, (lo + hi) / 2)
            val     = cur_val + float(self._rng.normal(0, sigma))
            val     = float(np.clip(val, lo, hi))
            child[key] = int(round(val)) if is_int else round(val, 4)
        self._enforce_constraints(child)
        return child

    def _crossover(self, parent1: dict, parent2: dict) -> dict:
        """
        Uniform crossover: for each parameter, take from parent1 or parent2
        with equal probability. Combines independent good discoveries from
        different lineages — mutation alone converges too slowly without this.
        """
        child = {}
        use_p1 = self._rng.random(len(PARAM_SPACE)) > 0.5
        for i, (key, (lo, hi, is_int)) in enumerate(PARAM_SPACE.items()):
            src   = parent1 if use_p1[i] else parent2
            val   = src.get(key, (lo + hi) / 2)
            child[key] = val
        self._enforce_constraints(child)
        return child

    def _enforce_constraints(self, p: dict) -> None:
        # sma_short must be at least 5 less than sma_long
        if p.get("sma_short", 20) >= p.get("sma_long", 50) - 4:
            p["sma_short"] = max(5, p.get("sma_long", 50) - 10)
        # RSI bands must not overlap
        if p.get("rsi_overbought", 70) <= p.get("rsi_oversold", 30) + 10:
            p["rsi_overbought"] = p.get("rsi_oversold", 30) + 15
        # Clip all values back into PARAM_SPACE bounds after adjustments
        for key, (lo, hi, is_int) in PARAM_SPACE.items():
            if key in p:
                val = float(np.clip(p[key], lo, hi))
                p[key] = int(round(val)) if is_int else round(val, 4)

    def _tournament_select(self) -> Individual:
        """Tournament selection restricted to EVALUATED individuals (H7).

        We draw the tournament from individuals with evals>0 so an untested
        config (score == -inf) can never win a parent slot purely on its seed.
        If fewer than TOURNAMENT_K have been evaluated, we top up from the rest
        so the draw is always well-defined; the -inf sentinel still guarantees an
        evaluated contestant beats any unevaluated one that gets pulled in.
        """
        evaluated = [i for i, ind in enumerate(self._pop) if ind.evals > 0]
        if len(evaluated) >= TOURNAMENT_K:
            pool = evaluated
        else:
            others = [i for i in range(len(self._pop)) if i not in evaluated]
            self._rng.shuffle(others)
            pool = evaluated + others[: TOURNAMENT_K - len(evaluated)]
        k = min(TOURNAMENT_K, len(pool))
        candidates = self._rng.choice(pool, size=k, replace=False)
        return max((self._pop[int(i)] for i in candidates), key=lambda x: x.score)

    def _evolve_step(self) -> None:
        """
        Replace bottom 5 with mutated tournament winners.
        If population has converged (scores clustered), do a diversity shakeup:
        replace bottom 8 with completely random configs to escape the local minimum.

        H7 gate: do NOT promote or cull anyone until EVERY individual has had at
        least one trial. With REPLACE_EVERY (10) < POPULATION_SIZE (20) the first
        trigger would otherwise sort/cull individuals (indices ~10..19) that have
        never been tested — ranking them purely by the -inf seed. We wait until
        min(evals) >= 1 so the cull is based on real fitness, not seeds.
        """
        if any(ind.evals == 0 for ind in self._pop):
            return   # population not fully evaluated yet — defer evolution

        sorted_pop = sorted(self._pop, key=lambda x: x.score)
        evaluated  = [ind for ind in sorted_pop if ind.evals >= 3]

        # Detect convergence: all evaluated members scoring in a tight band
        if len(evaluated) >= 8:
            scores = [ind.score for ind in evaluated]
            score_range = max(scores) - min(scores)
            score_std   = float(np.std(scores))
            converged   = score_std < 3.0 or score_range < 8.0
        else:
            converged = False

        # Always preserve the top 3 — they never get replaced
        hall_of_fame = sorted_pop[-3:]

        if converged:
            # Shakeup: inject 3 random configs to inject diversity without destroying good work.
            # Remaining bottom slots get mutated tournament winners as normal.
            for i in range(3):
                sorted_pop[i] = Individual(params=self._random_params(),
                                           score=UNEVALUATED_FITNESS, evals=0)
            for i in range(3, N_REPLACE):
                parent = self._tournament_select()
                sorted_pop[i] = Individual(params=self._mutate(parent.params),
                                           score=UNEVALUATED_FITNESS, evals=0)
        else:
            # Replace bottom N_REPLACE slots.
            # 40% of slots use crossover + light mutation (combines good features from two parents);
            # 60% use mutation-only (explores around a single parent).
            # Crossover helps escape local optima that pure mutation cycles through.
            for i in range(N_REPLACE):
                p1 = self._tournament_select()
                if self._rng.random() < 0.40:
                    p2           = self._tournament_select()
                    child_params = self._crossover(p1.params, p2.params)
                    child_params = self._mutate(child_params)   # light perturbation after crossover
                else:
                    child_params = self._mutate(p1.params)
                sorted_pop[i] = Individual(params=child_params,
                                           score=UNEVALUATED_FITNESS, evals=0)

        # Restore hall of fame in top 3 slots (overwrite whatever ended up there)
        sorted_pop[-3:] = hall_of_fame

        self._pop = sorted_pop

    def _save(self) -> None:
        try:
            data = [{"params": ind.params, "score": ind.score, "evals": ind.evals}
                    for ind in self._pop]
            EVO_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass
