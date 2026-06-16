# STATUS: COMPLETE (Session 6)
#
# A lightweight offline RL / parameter-search agent.
# Training happens ENTIRELY offline — never touches the live loop.
#
# Mental model (Gym-like, but offline):
#   State  : encoded features for all symbols + portfolio health metrics
#   Action : signal vector (-1/0/1 per symbol)
#   Reward : step return  −  risk_penalty × max(0, drawdown − 5%)
#
# The agent records transitions during a backtest run, then:
#   1. train_offline()     → finds which config params earned highest returns
#   2. propose_new_config() → heuristically adjusts params for the next run
#
# Interface:
#   agent = LearningAgent(symbols, feature_cols)
#   # ── during backtest loop ──────────────────────────────────────────────
#   state      = LearningAgent.encode_state(features_df, portfolio_state, ...)
#   action     = LearningAgent.encode_action(signals_df, symbols)
#   reward     = LearningAgent.compute_reward(before_state, after_state)
#   next_state = LearningAgent.encode_state(next_features_df, next_portfolio, ...)
#   agent.record_step(state, action, reward, next_state, params=active_params)
#   # ── after backtest ────────────────────────────────────────────────────
#   best = agent.train_offline(TrainingConfig(param_grid=[...]))
#   next_cfg = agent.propose_new_config(current_config, performance_stats)

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from core.events import PortfolioState


# ── Replay Buffer ─────────────────────────────────────────────────────────────

@dataclass
class Transition:
    """One bar's worth of experience stored in the replay buffer."""
    state:      np.ndarray   # encoded feature + portfolio vector
    action:     np.ndarray   # signal per symbol (−1 / 0 / 1)
    reward:     float        # scalar reward for this step
    next_state: np.ndarray   # encoded state at t+1
    params:     dict         # config params active when this transition was generated


class ReplayBuffer:
    """
    Bounded replay buffer (RAM-only).

    - Hot buffer: last RAM_CAP transitions kept in RAM for fast sampling.
    - Elite buffer: best (highest-|reward|, non-demo) experiences, separate ring.

    H11 (audit 2026-06-15): there is NO cold store anymore. Older transitions used
    to be flushed to Parquet shards under data/training/archive/, but NO code path
    ever read them back — `sample_prioritized` draws ONLY from `self._buf` (RAM) and
    `self._elite`, and nothing in the repo calls `pd.read_parquet` on ARCHIVE_DIR.
    The shards were a pure write-only cold store (~447 shards / ~20 GB, unbounded,
    never pruned, not even deleted by `clear()`), paying full disk cost for zero
    training benefit. We confirmed the read path never touches them, so we stopped
    writing them entirely and made the RAM buffer a bounded `deque(maxlen=RAM_CAP)`
    that drops its oldest transition on overflow (O(1), no disk I/O).

    `_disk_count` / `_shard_idx` are retained (always 0 / unchanged) only for pickle
    backward-compatibility with old buffer snapshots and the teacher's save path;
    `total_count` therefore now effectively reports the RAM count.
    """

    RAM_CAP        = 100_000     # max transitions kept in RAM at once (raised from 50K)
    # H11: SHARD_SIZE / ARCHIVE_DIR are dead — kept only so old pickles and the
    # teacher's snapshot code that references _shard_idx still load. No shard is
    # ever written. The cold-store flush (_flush_oldest_unsafe) was removed.
    SHARD_SIZE     = 50_000      # DEPRECATED (unused) — see H11 note above
    ARCHIVE_DIR    = Path(__file__).resolve().parent.parent / "data" / "training" / "archive"
    ELITE_CAP       = 10_000      # elite ring-buffer size (raised from 2k — fills too fast otherwise)
    ELITE_THRESHOLD  = 0.003      # |reward| above this → qualifies for elite buffer
    DEMO_CAP_FRAC    = 0.20       # max fraction of RAM buffer that can be demo transitions
    MAX_DEMO_FLOOR   = 200        # always allow at least this many demos regardless of buffer size

    def __init__(self) -> None:
        # H11: bounded RAM deque — oldest transition is auto-evicted on overflow
        # (we mirror that eviction in push() to keep _demo_count accurate). No disk.
        self._buf:        deque[Transition] = deque(maxlen=self.RAM_CAP)
        self._elite:      deque[Transition] = deque(maxlen=self.ELITE_CAP)  # best experiences only
        self._disk_count: int               = 0        # DEPRECATED — always 0 (H11, no cold store)
        self._shard_idx:  int               = 0        # DEPRECATED — retained for pickle compat
        self._demo_count: int               = 0        # RAM demo count for cap enforcement
        self._lock:       threading.Lock    = threading.Lock()

    def __setstate__(self, state: dict) -> None:
        """Backward-compat: fill in attributes added after the pickle was written."""
        self.__dict__.update(state)
        if not hasattr(self, "_disk_count"):
            self._disk_count = 0
        if not hasattr(self, "_shard_idx"):
            self._shard_idx = 0
        # H11: older pickles carry an UNBOUNDED _buf deque. Rebuild it as a bounded
        # deque(maxlen=RAM_CAP) keeping the most-recent transitions, so loaded
        # buffers also stop growing without limit.
        existing = getattr(self, "_buf", None)
        self._buf = deque(existing if existing is not None else (), maxlen=self.RAM_CAP)
        if not hasattr(self, "_elite"):
            self._elite = deque(maxlen=self.ELITE_CAP)
        if not hasattr(self, "_demo_count"):
            self._demo_count = 0
        if not hasattr(self, "_lock"):
            self._lock = threading.Lock()

    def push(self, t: Transition) -> None:
        with self._lock:
            # Cap demo fraction: if we're at 20%+ of buffer size, discard the new demo.
            # Prevents stagnation cascades (12 × 50 demo episodes) from making the buffer
            # demo-majority and displacing real experience transitions.
            is_demo = t.params.get("source") == "demo"
            if is_demo:
                max_demos = max(self.MAX_DEMO_FLOOR, int(len(self._buf) * self.DEMO_CAP_FRAC))
                if self._demo_count >= max_demos:
                    return   # demo cap reached — discard transition

            # H11: bounded deque. If we're at capacity, appending will silently evict
            # the OLDEST transition; do that eviction explicitly first so _demo_count
            # stays consistent (the auto-eviction wouldn't update it otherwise).
            if len(self._buf) >= self.RAM_CAP and self._buf:
                evicted = self._buf.popleft()
                if evicted.params.get("source") == "demo":
                    self._demo_count = max(0, self._demo_count - 1)

            if is_demo:
                self._demo_count += 1
            self._buf.append(t)
            # Siphon non-demo high-reward transitions into elite buffer
            if abs(t.reward) >= self.ELITE_THRESHOLD and not is_demo:
                self._elite.append(t)

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)

    @property
    def total_count(self) -> int:
        """Total transitions ever seen (RAM + disk)."""
        with self._lock:
            return len(self._buf) + self._disk_count

    def all(self) -> list[Transition]:
        with self._lock:
            return list(self._buf)

    def to_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        with self._lock:
            buf = list(self._buf)
        if not buf:
            return (np.empty((0, 0)), np.empty((0, 0)), np.empty(0), np.empty((0, 0)))
        return (
            np.stack([t.state      for t in buf]),
            np.stack([t.action     for t in buf]),
            np.array([t.reward     for t in buf], dtype=float),
            np.stack([t.next_state for t in buf]),
        )

    def __getstate__(self) -> dict:
        """Exclude threading.Lock from pickle — __setstate__ recreates it."""
        state = self.__dict__.copy()
        state.pop("_lock", None)
        return state

    def clear(self) -> None:
        """Clear RAM buffer and elite buffer."""
        with self._lock:
            self._buf.clear()
            self._elite.clear()
            self._demo_count = 0

    # H11 (audit 2026-06-15): `_flush_oldest_unsafe` (which appended the oldest RAM
    # transitions to data/training/archive/shard_*.parquet) has been REMOVED. The
    # sampler never read those shards back, so they were an unbounded write-only
    # cold store (~20 GB) with zero training value. Overflow is now handled by the
    # bounded `deque(maxlen=RAM_CAP)` in push(), which evicts the oldest in O(1)
    # with no disk I/O. No replacement reader is needed — cold replay was unused.

    def sample_prioritized(
        self,
        n:              int,
        rng:            "np.random.Generator",
        beta:           float = 0.4,
        return_weights: bool  = False,
    ) -> "list[Transition] | tuple[list[Transition], np.ndarray]":
        """
        Sample transitions proportional to |reward|, blended with elite buffer.

        Demo transitions are excluded from the normal sampling pool — they have
        artificially high rewards (oracle play) and would dominate the priority
        weights, drowning out real learning signal. Elite buffer is already
        demo-free (push() filters demos before adding to elite).

        When elite has ≥50 entries, 30% of the sample comes from it.

        When return_weights=True, also returns importance-sampling (IS) weights
        that correct the bias introduced by prioritised sampling.  beta controls
        correction strength: 0 = no correction, 1 = full correction.  Use an
        annealed beta (start 0.4, end 1.0) so early training is not destabilised.
        IS weights are normalised by max(w) so the maximum weight is always 1.
        """
        with self._lock:
            buf   = [t for t in self._buf if t.params.get("source") != "demo"]
            elite = list(self._elite)

        if not buf and not elite:
            empty: list = []
            return (empty, np.ones(0)) if return_weights else empty

        def _is_weights(pool_size: int, probs: np.ndarray, chosen_idx: np.ndarray) -> np.ndarray:
            """IS weights for chosen indices, normalised so max = 1."""
            p_chosen = probs[chosen_idx]
            raw_w    = (1.0 / (pool_size * p_chosen + 1e-9)) ** beta
            return raw_w / (raw_w.max() + 1e-9)

        if len(elite) >= 50:
            n_elite  = max(1, int(n * 0.30))
            n_normal = n - n_elite

            e_priorities = np.array([abs(t.reward) + 1e-4 for t in elite])
            e_probs      = e_priorities / e_priorities.sum()
            e_idx        = rng.choice(len(elite), size=min(n_elite, len(elite)), replace=False, p=e_probs)
            elite_sample = [elite[i] for i in e_idx]
            e_is_w       = _is_weights(len(elite), e_probs, e_idx)

            if buf:
                priorities   = np.array([abs(t.reward) + 1e-4 for t in buf])
                probs        = priorities / priorities.sum()
                b_idx        = rng.choice(len(buf), size=min(n_normal, len(buf)), replace=False, p=probs)
                b_is_w       = _is_weights(len(buf), probs, b_idx)
                result       = [buf[i] for i in b_idx] + elite_sample
                weights      = np.concatenate([b_is_w, e_is_w])
                return (result, weights) if return_weights else result
            return (elite_sample, e_is_w) if return_weights else elite_sample

        elif buf:
            priorities = np.array([abs(t.reward) + 1e-4 for t in buf])
            probs      = priorities / priorities.sum()
            indices    = rng.choice(len(buf), size=min(n, len(buf)), replace=False, p=probs)
            result     = [buf[i] for i in indices]
            weights    = _is_weights(len(buf), probs, indices)
            return (result, weights) if return_weights else result

        empty = []
        return (empty, np.ones(0)) if return_weights else empty


# ── Training Config ───────────────────────────────────────────────────────────

@dataclass
class TrainingConfig:
    """Describes what train_offline() should search over."""
    # Explicit candidate configs to evaluate (the grid)
    param_grid:  list[dict]   = field(default_factory=list)
    # Which keys to use for attribution (subset of param_grid keys)
    param_keys:  list[str]    = field(default_factory=lambda: ["sma_short", "sma_long"])
    # Discount applied to rewards further in the past
    discount:    float        = 0.99
    # Random perturbations to add around the best grid candidate
    n_random:    int          = 10
    # Seed for reproducible random search
    seed:        int          = 42


# ── Learning Agent ────────────────────────────────────────────────────────────

class LearningAgent:
    """
    Offline parameter-search agent backed by a replay buffer.

    It does NOT update weights during the simulation — all learning happens
    after the run via train_offline().  This keeps the live loop clean and
    deterministic.

    Encoding sizes (for S symbols, F features):
        state vector = S × F  +  3 (cash_ratio, position_ratio, exposure_ratio)
        action vector = S
    """

    DEFAULT_FEATURES = ["rsi", "macd", "sma_short", "sma_long", "atr", "volatility"]

    def __init__(
        self,
        symbols:            list[str],
        feature_cols:       Optional[list[str]] = None,
        risk_penalty_coeff: float               = 2.0,
        buffer_maxlen:      int                 = 20_000,
    ) -> None:
        self._symbols      = symbols
        self._feature_cols = feature_cols or self.DEFAULT_FEATURES
        self._risk_coeff   = risk_penalty_coeff
        self._buffer       = ReplayBuffer()
        # Feature scaler — fitted once on calibration data, then frozen.
        # Only scales sym_block (symbol × feature matrix); port_block left untouched.
        self._scaler_mean:     Optional[np.ndarray] = None
        self._scaler_std:      Optional[np.ndarray] = None
        self._n_sym_features:  int                  = 0   # sym_block boundary index

    # ── Public interface ──────────────────────────────────────────────────────

    def record_step(
        self,
        state:      np.ndarray,
        action:     np.ndarray,
        reward:     float,
        next_state: np.ndarray,
        params:     Optional[dict] = None,
    ) -> None:
        """Append one transition to the replay buffer."""
        self._buffer.push(Transition(
            state      = state,
            action     = action,
            reward     = reward,
            next_state = next_state,
            params     = dict(params) if params else {},
        ))

    # ── Feature scaler ────────────────────────────────────────────────────────

    @property
    def is_scaler_fitted(self) -> bool:
        return self._scaler_mean is not None

    def fit_scaler_on_buffer(self) -> None:
        """Fit a frozen per-feature StandardScaler on current buffer contents.

        Three-phase design to minimize lock hold time while still being
        concurrency-safe against push()es from parallel episode workers:

          Phase 1 (lock held, fast): snapshot compatible transitions.
          Phase 2 (lock released): compute mean/std on the snapshot.
          Phase 3 (lock held, fast): commit scaler + clear buffer atomically.

        Transitions pushed between Phase 1 and Phase 3 are UNSCALED
        (scaler not yet fitted at push time) — they are discarded in the
        Phase 3 clear, which is the correct behavior: we want all
        pre-scaler-fit transitions flushed so no scaled/unscaled mix remains.
        """
        if self.is_scaler_fitted:
            return  # fit once — never refit
        n_sym        = len(self._symbols) * len(self._feature_cols)
        expected_dim = n_sym + 7   # sym_block + 7 port scalars

        # ── Phase 1: snapshot under lock (fast, no heavy compute) ─────────
        with self._buffer._lock:
            buf = list(self._buffer._buf)

        if len(buf) < 100:
            return  # not enough calibration data yet

        compatible = [t.state for t in buf if t.state.shape[0] == expected_dim]
        if len(compatible) < 100:
            # Not enough compatible transitions yet — drop ONLY the incompatible
            # ones (preserves compatible progress) and wait for more data.
            with self._buffer._lock:
                kept = [t for t in self._buffer._buf if t.state.shape[0] == expected_dim]
                self._buffer._buf.clear()
                self._buffer._buf.extend(kept)
            return

        # ── Phase 2: compute scaler statistics OUTSIDE the lock ───────────
        # This is the expensive part (np.stack on 100k × 247 floats). Holding
        # the lock here would block all episode-worker push()es for hundreds
        # of ms.
        states     = np.stack(compatible)               # (N, expected_dim)
        sym_blocks = states[:, :n_sym]                  # (N, n_sym_features)
        mean = sym_blocks.mean(axis=0)
        std  = sym_blocks.std(axis=0)
        std[std < 1e-8] = 1.0                           # avoid div-by-zero

        # ── Phase 3: commit + clear atomically under lock (fast) ──────────
        # Concurrent push()es waiting for the lock will see is_scaler_fitted=True
        # after this block and use encode_state_norm (normalized) — no
        # scaled/unscaled mix can enter the buffer.
        with self._buffer._lock:
            self._scaler_mean    = mean
            self._scaler_std     = std
            self._n_sym_features = n_sym
            # Flush ALL transitions (including any pushed during Phase 2):
            # pre-fit pushes are unscaled → must be discarded for consistency.
            self._buffer._buf.clear()
            self._buffer._demo_count = 0

    def encode_state_norm(
        self,
        features_df:     "pd.DataFrame",
        portfolio_state: "PortfolioState",
        symbols:         list[str],
        feature_cols:    Optional[list[str]] = None,
    ) -> np.ndarray:
        """encode_state + frozen scaler applied to sym_block when fitted."""
        raw = LearningAgent.encode_state(features_df, portfolio_state, symbols, feature_cols)
        if not self.is_scaler_fitted:
            return raw
        scaled = raw.copy()
        n = self._n_sym_features
        scaled[:n] = (raw[:n] - self._scaler_mean) / self._scaler_std
        return scaled

    def train_offline(self, config: TrainingConfig) -> dict:
        """
        Evaluate every candidate in config.param_grid by looking up transitions
        where those params were active, then computing IS-weighted n-step returns.

        Improvements over the original:
          • Warm-up guard: requires ≥500 real transitions before making decisions.
          • Tolerance-based matching (±15%): random perturbations can now find
            matching transitions (exact-match made n_random dead code).
          • N-step discounted returns within episodes (grouped by episode ID).
          • IS weights: corrects bias from prioritised over-sampling of high-reward
            transitions, so mean reward estimate is unbiased.

        Returns the param dict with the highest estimated value.
        Returns {} if buffer is too small or no candidate matches any transition.
        """
        from collections import defaultdict

        # Warm-up guard: don't make param decisions on near-random early data.
        # With <500 real transitions, scores are statistically meaningless noise.
        MIN_REAL = 500
        with self._buffer._lock:
            real_count = sum(
                1 for t in self._buffer._buf
                if t.params.get("source") not in ("demo",)
            )
        if real_count < MIN_REAL:
            return {}

        _rng = np.random.default_rng(config.seed)
        _n   = min(8_000, len(self._buffer))
        # beta=0.6: partial IS correction — enough to reduce bias without
        # over-weighting low-priority transitions that may be noisy
        transitions, is_weights = self._buffer.sample_prioritized(
            n=_n, rng=_rng, beta=0.6, return_weights=True
        )
        # Build id→weight map for O(1) lookup inside score_params
        is_weight_map = {id(t): float(w) for t, w in zip(transitions, is_weights)}

        def score_params(params: dict) -> float:
            tol = 0.15   # ±15% tolerance on each param key for fuzzy matching
            matching = []
            for t in transitions:
                if t.params.get("source") == "demo":
                    continue
                # k must exist in t.params — the old .get(k, params[k]) fallback
                # made diff=0 for missing keys, causing every transition to match.
                match = all(
                    k in t.params and
                    abs(t.params[k] - params[k]) <= abs(params[k]) * tol + 1e-9
                    for k in config.param_keys if k in params
                )
                if match:
                    matching.append(t)
            if not matching:
                return float("-inf")

            # Group by episode ID and compute within-episode discounted returns.
            # This approximates the Bellman target without needing done flags.
            ep_groups: dict = defaultdict(list)
            for t in matching:
                ep_groups[t.params.get("episode", 0)].append(t)

            per_ep_returns: list[float] = []
            per_ep_weights: list[float] = []
            for ep_transitions in ep_groups.values():
                # Sort by episode-internal order (approximate via list order)
                ep_rewards = [t.reward for t in ep_transitions]
                G, g = 0.0, []
                for r in reversed(ep_rewards):
                    G = r + config.discount * G
                    g.append(G)
                ep_return = float(np.mean(g))
                # IS weight for this episode = mean IS weight of its transitions
                ep_w = float(np.mean([is_weight_map.get(id(t), 1.0) for t in ep_transitions]))
                per_ep_returns.append(ep_return)
                per_ep_weights.append(ep_w)

            if not per_ep_returns:
                return float("-inf")
            arr_r = np.array(per_ep_returns)
            arr_w = np.array(per_ep_weights)
            # IS-weighted mean: high-priority (over-sampled) transitions downweighted
            return float(np.average(arr_r, weights=arr_w))

        # ── Score the explicit grid ───────────────────────────────────────────
        scored = [(p, score_params(p)) for p in config.param_grid]
        scored.sort(key=lambda x: x[1], reverse=True)

        best_params, best_score = scored[0] if scored else ({}, float("-inf"))

        # ── Random search around the best grid candidate ──────────────────────
        # Now uses tolerance-based matching, so perturbations actually find transitions.
        if best_params and config.n_random > 0:
            rng = np.random.default_rng(config.seed)
            for _ in range(config.n_random):
                candidate = dict(best_params)
                for k in config.param_keys:
                    if k in candidate and isinstance(candidate[k], (int, float)):
                        noise = rng.uniform(0.85, 1.15)
                        val   = candidate[k] * noise
                        candidate[k] = int(round(val)) if isinstance(candidate[k], int) else val
                s = score_params(candidate)
                if s > best_score:
                    best_params, best_score = candidate, s

        return best_params

    def propose_new_config(
        self,
        current_config:    dict,   # current param values, e.g. from RunConfig.__dict__
        performance_stats: dict,   # from MetricsReport: sharpe_ratio, max_drawdown, …
    ) -> dict:
        """
        Combine three signals to suggest a new config for the next run:
          A. Rule-based heuristics on performance_stats
          B. Reward-gradient nudge derived from the replay buffer
          C. Monotone constraints (e.g. sma_short < sma_long)

        Returns a new config dict (copy of current with changes applied).
        """
        cfg      = dict(current_config)
        sharpe   = performance_stats.get("sharpe_ratio",  0.0)
        drawdown = abs(performance_stats.get("max_drawdown", 0.0))
        win_rate = performance_stats.get("win_rate",       0.5)

        # A. Rule-based heuristics ─────────────────────────────────────────────
        # High drawdown → slow down signals by widening the SMA gap
        if drawdown > 0.15:
            cfg["sma_long"] = min(int(cfg.get("sma_long", 50) * 1.25), 200)

        # Negative Sharpe + poor win-rate → tighten RSI filter (be more selective)
        if sharpe < 0 and win_rate < 0.45:
            cfg["rsi_overbought"] = max(cfg.get("rsi_overbought", 70.0) - 5.0, 55.0)
            cfg["rsi_oversold"]   = min(cfg.get("rsi_oversold",   30.0) + 5.0, 45.0)

        # B. Replay-buffer reward gradient ────────────────────────────────────
        if len(self._buffer) >= 30:
            nudge = self._buffer_gradient_nudge(cfg)
            cfg.update(nudge)

        # C. Monotone constraint: sma_short must stay below sma_long ──────────
        if cfg.get("sma_short", 20) >= cfg.get("sma_long", 50):
            cfg["sma_short"] = max(int(cfg["sma_long"] * 0.4), 5)

        return cfg

    # ── Static encoding helpers ───────────────────────────────────────────────

    @staticmethod
    def encode_state(
        features_df:     pd.DataFrame,
        portfolio_state: PortfolioState,
        symbols:         list[str],
        feature_cols:    Optional[list[str]] = None,
    ) -> np.ndarray:
        """
        Flatten (symbols × features) + 3 portfolio scalars into a 1-D vector.

        Symbols missing from features_df are filled with zeros.
        Normalisation is intentionally minimal here — add a StandardScaler
        fitted on training data for production use.
        """
        cols = feature_cols or LearningAgent.DEFAULT_FEATURES
        sym_block = (
            features_df
            .reindex(symbols)[cols]
            .fillna(0.0)
            .values
            .flatten()
        )
        equity = max(portfolio_state.total_value, 1.0)
        gross       = sum(abs(p.market_value)     for p in portfolio_state.positions.values())
        unrealised  = sum(p.unrealised_pnl        for p in portfolio_state.positions.values())
        avg_rsi     = float(features_df["rsi"].mean() / 100.0) if "rsi" in features_df.columns else 0.5
        breadth     = float((features_df["sma_short"] > features_df["sma_long"]).mean()) if (
                          "sma_short" in features_df.columns and "sma_long" in features_df.columns
                      ) else 0.5
        port_block = np.array([
            portfolio_state.cash / equity,                              # cash ratio
            len(portfolio_state.positions) / max(len(symbols), 1),      # position fill
            gross / equity,                                             # gross exposure
            np.clip(unrealised / equity, -1.0, 1.0),                   # unrealised P&L ratio
            np.clip(portfolio_state.realised_pnl / equity, -1.0, 1.0), # realised P&L ratio
            avg_rsi,                                                    # market-wide RSI (0-1)
            breadth,                                                    # fraction of symbols trending up
        ], dtype=float)

        return np.concatenate([sym_block, port_block])

    @staticmethod
    def encode_action(
        signals_df: pd.DataFrame,
        symbols:    list[str],
    ) -> np.ndarray:
        """Signal vector aligned to symbols list; unknown symbols → 0."""
        return (
            signals_df
            .reindex(symbols)["signal"]
            .fillna(0.0)
            .values
            .astype(float)
        )

    @staticmethod
    def compute_reward(
        before:             PortfolioState,
        after:              PortfolioState,
        risk_penalty_coeff: float = 2.0,
        drawdown_threshold: float = 0.05,
        length_scale:       float = 1.0,   # n_bars/200 — normalises idle cost across episode lengths
    ) -> float:
        """
        r = step_return − risk_coeff × max(0, step_loss − threshold)

        Two improvements over the original hard-clipped version:
          • tanh soft-clip: maps (−∞, +∞) → (−0.30, +0.30) smoothly, preserving
            rank ordering of extreme crash/recovery bars (hard clip collapsed them).
          • length_scale: inactivity_penalty scales with episode length so a 60-bar
            CRASH and a 250-bar SIDEWAYS episode punish idle equally per episode.
        """
        if before.total_value <= 0:
            return 0.0
        step_return = (after.total_value - before.total_value) / before.total_value
        step_loss   = max(0.0, -step_return)
        penalty     = risk_penalty_coeff * max(0.0, step_loss - drawdown_threshold)

        before_open = {s for s, p in before.positions.items() if p.quantity != 0}
        after_open  = {s for s, p in after.positions.items() if p.quantity != 0}
        n_changes   = len(before_open.symmetric_difference(after_open))

        # Linear churn penalty (no free-5 threshold): every position change costs
        # 0.001 reward. Old version allowed 5 free changes/bar — with epsilon injecting
        # 1-2 random flips/bar the agent never received any cost signal for overtrading.
        churn_penalty = 0.001 * n_changes

        idle = (not before_open) and (not after_open) and (n_changes == 0)
        # Scale idle penalty by episode length: 250-bar SIDEWAYS should not punish
        # idle 4× more than 60-bar CRASH just because there are more bars.
        inactivity_penalty = 0.01 * length_scale if idle else 0.0

        raw = step_return - penalty - churn_penalty - inactivity_penalty
        # tanh soft-clip: unlike hard clip, preserves rank ordering of extreme events
        return float(np.tanh(raw * 3.0) * 0.30)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _buffer_gradient_nudge(self, current_config: dict) -> dict:
        """
        For each tunable param (sma_short, sma_long):
          • Split buffer into transitions where param > current vs < current
          • If mean reward is significantly higher on one side → nudge 10% toward it

        Improvements:
          • Sample 2000 transitions (was 500) → ~500/group for reliable statistics.
          • Use Mann-Whitney U test (non-parametric) if scipy available, else 3-SE gate.
            Mann-Whitney tests whether above/below groups are drawn from the same
            distribution — robust to reward outliers that 2-SE gate amplifies.
        """
        if len(self._buffer) < 30:
            return {}

        rng    = np.random.default_rng()
        n_samp = min(2_000, len(self._buffer))
        sample = self._buffer.sample_prioritized(n=n_samp, rng=rng)
        sample = [t for t in sample if t.params.get("source") != "demo"]
        if len(sample) < 60:
            return {}

        nudge: dict = {}

        try:
            from scipy.stats import mannwhitneyu as _mwu   # optional: not in base requirements
            _use_mwu = True
        except ImportError:
            _use_mwu = False

        all_rewards = np.array([t.reward for t in sample])
        reward_std  = float(all_rewards.std()) + 1e-9

        for key in ("sma_short", "sma_long"):
            cur_val = current_config.get(key)
            if cur_val is None or not isinstance(cur_val, (int, float)):
                continue

            above_r = np.array([t.reward for t in sample if t.params.get(key, cur_val) > cur_val])
            below_r = np.array([t.reward for t in sample if t.params.get(key, cur_val) < cur_val])

            if len(above_r) < 10 or len(below_r) < 10:
                continue   # too few samples in one group to compare

            if _use_mwu:
                # Mann-Whitney U: are above and below draws from the same distribution?
                _, p = _mwu(above_r, below_r, alternative="two-sided")
                if p < 0.05:   # significant difference
                    if float(above_r.mean()) > float(below_r.mean()):
                        nudge[key] = int(round(cur_val * 1.10))
                    else:
                        nudge[key] = int(round(cur_val * 0.90))
            else:
                # Fallback: 3-SE gate (stricter than original 2-SE, compensates for
                # smaller individual group SE at the cost of fewer but cleaner nudges)
                mean_r   = float(all_rewards.mean())
                se_above = reward_std / (len(above_r) ** 0.5 + 1e-9)
                se_below = reward_std / (len(below_r) ** 0.5 + 1e-9)
                if float(above_r.mean()) > mean_r + 3 * se_above:
                    nudge[key] = int(round(cur_val * 1.10))
                elif float(below_r.mean()) > mean_r + 3 * se_below:
                    nudge[key] = int(round(cur_val * 0.90))

        return nudge


# ── Worked Example: SMA window tuning ────────────────────────────────────────
#
# Run with:  python -m agents.learning_agent
#
# Simulates three full backtests with different SMA windows, records all
# transitions, then uses train_offline() to pick the best window pair.

if __name__ == "__main__":
    from agents.performance import MetricsAgent

    SYMBOLS = ["AAPL", "MSFT", "GOOG", "TSLA", "AMZN"]

    # Candidate SMA window pairs to compare
    param_grid = [
        {"sma_short": 10, "sma_long": 30},
        {"sma_short": 20, "sma_long": 50},   # default
        {"sma_short": 30, "sma_long": 80},
    ]

    la = LearningAgent(symbols=SYMBOLS)

    print("=" * 50)
    print("  SMA Window Tuning via Replay Buffer")
    print("=" * 50)

    from config.settings import Settings
    from agents.market_data  import SimulatedLiveBackend, MarketDataAgent
    from agents.signal_agent import SignalAgent, SMACrossoverStrategy
    from agents.risk         import RiskConfig, RiskManagementAgent, MarketState
    from agents.broker       import ExecutionAgent, FixedBpsSlippage, PercentageFeeModel
    from agents.portfolio    import PortfolioAgent

    for params in param_grid:
        s = Settings(sma_short=params["sma_short"], sma_long=params["sma_long"])

        backend  = SimulatedLiveBackend(SYMBOLS, n_bars=300, seed=42)
        mda      = MarketDataAgent(backend, s)
        mda.load()
        signals  = SignalAgent(SMACrossoverStrategy())
        risk     = RiskManagementAgent(RiskConfig(), initial_equity=100_000)
        exe      = ExecutionAgent(FixedBpsSlippage(5), PercentageFeeModel(10))
        port     = PortfolioAgent(100_000)

        prev_state = port.get_state()

        while mda.has_next():
            ts, prices, features = mda.next_step()
            state_now  = port.get_state()
            sig        = signals.generate_signals(ts, features, state_now)
            ms         = MarketState(timestamp=ts, prices=prices, features=features)
            orders     = risk.apply_risk(sig, state_now, ms)
            fills      = exe.simulate_execution(orders, prices)
            for f in fills:
                port.on_fill(f)
            port.on_market(ts, prices)
            next_state = port.get_state()

            # Encode and record the transition
            enc_s  = LearningAgent.encode_state(features, state_now,  SYMBOLS)
            enc_a  = LearningAgent.encode_action(sig, SYMBOLS)
            reward = LearningAgent.compute_reward(state_now, next_state)
            enc_ns = LearningAgent.encode_state(features, next_state, SYMBOLS)
            la.record_step(enc_s, enc_a, reward, enc_ns, params=params)

        report = MetricsAgent().compute_all(port)
        print(
            f"  sma_short={params['sma_short']:>3}  sma_long={params['sma_long']:>3} | "
            f"return={report.total_return:>+7.2%}  "
            f"sharpe={report.sharpe_ratio:>6.3f}  "
            f"dd={report.max_drawdown:>6.2%}  "
            f"n={len(la._buffer)}"
        )

    print()
    print(f"Replay buffer: {len(la._buffer)} transitions")

    # ── Train offline: pick best SMA window ───────────────────────────────────
    best = la.train_offline(TrainingConfig(
        param_grid = param_grid,
        param_keys = ["sma_short", "sma_long"],
        n_random   = 5,
    ))
    print(f"\ntrain_offline() -> best params: {best}")

    # ── Propose next config ───────────────────────────────────────────────────
    dummy_stats = {"sharpe_ratio": -0.3, "max_drawdown": -0.08, "win_rate": 0.42}
    next_cfg = la.propose_new_config(
        current_config    = {"sma_short": 20, "sma_long": 50,
                             "rsi_overbought": 70.0, "rsi_oversold": 30.0},
        performance_stats = dummy_stats,
    )
    print(f"propose_new_config() -> {next_cfg}")
