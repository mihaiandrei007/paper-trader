"""
SB3PolicyAgent — wraps a trained Stable-Baselines3 PPO model as a signal generator.
SB3Trainer     — background thread manager for PPO training via TradingEnv.

Architecture (from design review 2026-04-12):
- Algorithm: PPO (over SAC) — better for CPU-only, short variable-length episodes
- Completely isolated from TeacherAgent's LearningAgent buffer
- SB3 uses its own internal rollout buffer; no buffer sharing
- Model saved to data/training/sb3_model/best_model.zip
- Can be activated/deactivated at runtime without stopping TeacherAgent

Parallelism (added 2026-04-12):
- SubprocVecEnv with n_envs parallel worker processes (default 4)
- _LearnerProxy: minimal picklable proxy so subprocesses don't receive the
  full replay buffer — only the frozen scaler arrays needed for encode_state_norm
- _EnvFactory: module-level picklable callable (required for Windows spawn method)
- Falls back to DummyVecEnv if SubprocVecEnv fails (e.g. pickling error)
"""

from __future__ import annotations

import json
import threading
import time
import traceback
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd


MODEL_DIR = Path(__file__).resolve().parent.parent / "data" / "training" / "sb3_model"


# ── Reproducible seeding (H10) ───────────────────────────────────────────────

def derive_worker_seeds(master_seed: int, n_envs: int) -> list[int]:
    """
    Derive `n_envs` decorrelated, reproducible per-worker seeds from ONE master.

    Audit H10: the old code seeded each SubprocVecEnv worker with its INDEX
    (0,1,2,3) and gave PPO.learn() / torch no seed at all, so the four workers
    ran small adjacent RNG streams (correlated advantages) and runs matched only
    by import luck. We use numpy's SeedSequence — its spawn() is explicitly
    designed to produce statistically-independent child streams from a single
    parent — so:
      • same master_seed  ⇒ identical seed list (reproducible)
      • different indices  ⇒ well-separated 32-bit seeds (decorrelated workers)

    Returns Python ints in [0, 2**32) suitable for Gymnasium env seeds, torch,
    and SB3 (all of which expect a uint32-range integer).
    """
    ss = np.random.SeedSequence(int(master_seed))
    children = ss.spawn(int(n_envs))
    # generate_state(1) draws one uint32 per child stream — independent across
    # children, deterministic given the master.
    return [int(child.generate_state(1, dtype=np.uint32)[0]) for child in children]


def seed_everything(seed: int) -> None:
    """
    Seed numpy, torch (CPU + CUDA) and SB3's global RNG from one master seed.

    Called once at the top of a training run so the whole stack is reproducible.
    torch / SB3 are imported lazily so this module stays importable without them.
    """
    np.random.seed(int(seed) % (2**32))
    try:
        import torch
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
    except Exception:
        pass
    try:
        from stable_baselines3.common.utils import set_random_seed
        set_random_seed(int(seed))
    except Exception:
        pass


# ── Learner proxy (picklable, minimal) ───────────────────────────────────────

class _LearnerProxy:
    """
    Lightweight picklable stand-in for LearningAgent.

    SubprocVecEnv pickles the env factory and sends it to each worker process.
    Sending the full LearningAgent would include the replay buffer (tens of MB)
    and the neural network.  This proxy copies only the three arrays that
    TradingEnv._encode_obs() actually needs:
        _feature_cols, _scaler_mean, _scaler_std, _n_sym_features
    Everything else (buffer, model, etc.) is left behind.
    """

    def __init__(self, learner) -> None:
        self._feature_cols   = list(learner._feature_cols)
        mean                 = getattr(learner, "_scaler_mean", None)
        std                  = getattr(learner, "_scaler_std",  None)
        self._scaler_mean    = mean.copy() if mean is not None else None
        self._scaler_std     = std.copy()  if std  is not None else None
        # Length of the symbol-features block (scaler only covers this slice)
        self._n_sym_features = int(len(self._scaler_mean)) if self._scaler_mean is not None else 0

    @property
    def is_scaler_fitted(self) -> bool:
        return self._scaler_mean is not None

    def encode_state_norm(
        self,
        features_df:     "pd.DataFrame",
        portfolio_state,
        symbols:         list[str],
        feature_cols:    Optional[list[str]] = None,
    ) -> np.ndarray:
        """Replicate LearningAgent.encode_state_norm using the copied scaler."""
        from agents.learning_agent import LearningAgent
        raw = LearningAgent.encode_state(features_df, portfolio_state, symbols, feature_cols)
        if not self.is_scaler_fitted:
            return raw
        scaled    = raw.copy()
        n         = self._n_sym_features
        denom     = np.where(self._scaler_std > 1e-8, self._scaler_std, 1.0)
        scaled[:n] = (raw[:n] - self._scaler_mean) / denom
        return scaled


# ── Env factory (picklable callable for SubprocVecEnv) ───────────────────────

class _EnvFactory:
    """
    Picklable callable that creates one TradingEnv instance.

    Lambda functions defined inside methods are NOT picklable under Windows'
    spawn start method.  A module-level class with __call__ is always picklable.
    """

    def __init__(
        self,
        symbols:        list[str],
        learner_proxy:  _LearnerProxy,
        use_real_data:  bool,
        use_hourly:     bool,
        seed:           int,
    ) -> None:
        self._symbols       = symbols
        self._learner_proxy = learner_proxy
        self._use_real_data = use_real_data
        self._use_hourly    = use_hourly
        self._seed          = seed

    def __call__(self):
        from agents.trading_env import TradingEnv
        return TradingEnv(
            symbols       = self._symbols,
            learner       = self._learner_proxy,
            use_real_data = self._use_real_data,
            use_hourly    = self._use_hourly,
            seed          = self._seed,
        )


# ── Policy Agent (inference) ──────────────────────────────────────────────────

class SB3PolicyAgent:
    """
    Wraps a trained SB3 PPO model to generate trading signals.

    Implements the same generate_signals() interface as SignalAgent so it
    can be injected into TeacherAgent._run_episode() without other changes.
    """

    def __init__(
        self,
        model,
        symbols:      list[str],
        feature_cols: list[str],
        scaler_mean:  Optional[np.ndarray] = None,
        scaler_std:   Optional[np.ndarray] = None,
    ) -> None:
        """
        Wraps a trained PPO model. Optional scaler arrays apply normalization
        identical to LearningAgent.encode_state_norm — REQUIRED to match the
        state distribution PPO was trained on. Without the scaler, observations
        are out-of-distribution (raw indicator values) and the policy outputs
        degenerate.
        """
        self._model        = model
        self._symbols      = symbols
        self._feature_cols = feature_cols
        # Scaler arrays — defensive copies so caller can't mutate after construction
        self._scaler_mean  = None if scaler_mean is None else scaler_mean.copy()
        self._scaler_std   = None if scaler_std  is None else scaler_std.copy()
        self._n_sym        = (int(len(self._scaler_mean))
                              if self._scaler_mean is not None else 0)

    def generate_signals(
        self,
        ts:              pd.Timestamp,
        features_df:     pd.DataFrame,
        portfolio_state,
    ) -> pd.DataFrame:
        """
        Run the PPO policy deterministically and return signals_df.

        Uses the same action→signal conversion as TradingEnv (no dead zone),
        AND the same normalized state encoding so inference matches training.
        """
        from agents.learning_agent import LearningAgent

        raw = LearningAgent.encode_state(
            features_df, portfolio_state, self._symbols, self._feature_cols
        )

        # Apply scaler normalization (same path as LearningAgent.encode_state_norm).
        # If no scaler was provided, fall back to raw — but log nothing here
        # because this is on the hot path. Caller is responsible for passing scaler.
        if self._scaler_mean is not None and self._scaler_std is not None:
            state    = raw.copy()
            n        = self._n_sym
            denom    = np.where(self._scaler_std > 1e-8, self._scaler_std, 1.0)
            state[:n] = (raw[:n] - self._scaler_mean) / denom
        else:
            state = raw

        state = np.nan_to_num(state, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)

        # deterministic=True returns the mean of the policy distribution (no noise)
        action, _ = self._model.predict(state, deterministic=True)
        action     = np.clip(action, -1.0, 1.0)

        signal     = np.where(action >= 0, 1, -1).astype(int)
        confidence = np.abs(action)

        return pd.DataFrame(
            {"signal": signal, "confidence": confidence},
            index=self._symbols,
        )


# ── Trainer (background PPO training) ────────────────────────────────────────

class SB3Trainer:
    """
    Manages PPO training in a background daemon thread.

    - Creates n_envs TradingEnv workers per training run (SubprocVecEnv or DummyVecEnv)
    - Saves model checkpoint every CHECKPOINT_EVERY steps
    - Broadcasts real-time progress via SSE broadcast_fn
    - Supports start() / stop() / status() / load_best_model()
    """

    CHECKPOINT_EVERY = 10_000   # steps between disk saves

    def __init__(
        self,
        symbols:        list[str],
        learner,                    # LearningAgent (for encoding + scaler)
        broadcast_fn:   Callable[[dict], None],
        total_steps:    int  = 100_000,
        use_real_data:  bool = True,
        use_hourly:     bool = False,
        n_envs:         int  = 4,   # parallel worker processes for PPO rollout
        seed:           int  = 42,  # master seed — workers/torch/PPO derive from this (H10)
    ) -> None:
        self._symbols       = symbols
        self._learner       = learner
        self._broadcast     = broadcast_fn
        self._total_steps   = total_steps
        self._use_real_data = use_real_data
        self._use_hourly    = use_hourly
        self._n_envs        = max(1, n_envs)
        self._seed          = int(seed)   # single logged master seed

        self._thread:    Optional[threading.Thread] = None
        self._stop_flag  = threading.Event()
        self._lock       = threading.Lock()

        self._steps_done:       int   = 0
        self._best_mean_reward: float = -float("inf")
        self._is_training:      bool  = False
        self._error:            Optional[str] = None

        MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # ── Public API ─────────────────────────────────────────────────────────

    def scaler_ready(self) -> bool:
        """
        True iff the learner's feature scaler is fitted (H3).

        Training MUST NOT start while this is False: every SubprocVecEnv worker
        is built from a _LearnerProxy snapshot taken at trainer-thread start, so
        an unfitted snapshot makes every training observation RAW, while
        load_best_model later reads the now-fitted scaler and feeds the deployed
        policy normalized inputs it never trained on (out-of-distribution).
        Under SubprocVecEnv the workers cannot see a later parent fit, so the
        only robust contract is: refuse to start until the scaler is fitted.
        """
        return bool(getattr(self._learner, "is_scaler_fitted", False))

    def start(self, total_steps: Optional[int] = None) -> bool:
        """Start training in background. Returns False if already running OR if
        the feature scaler is not yet fitted (H3 — refuse to train on raw obs)."""
        with self._lock:
            if self._is_training:
                return False
            # H3: hard gate — never train on raw observations while inference
            # normalizes. Broadcast a loud warning and refuse to start.
            if not self.scaler_ready():
                self._error = (
                    "scaler NOT fitted — refusing to start PPO training on raw "
                    "observations (would be out-of-distribution vs. normalized "
                    "inference). Accumulate calibration transitions and fit the "
                    "scaler first."
                )
                self._broadcast({
                    "type":    "sb3_error",
                    "message": self._error,
                })
                return False
            if total_steps is not None:
                self._total_steps = total_steps
            self._stop_flag.clear()
            self._is_training = True
            self._error       = None

        self._thread = threading.Thread(target=self._train_loop, daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        """Signal the training thread to stop after the current update."""
        self._stop_flag.set()

    def is_training(self) -> bool:
        with self._lock:
            return self._is_training

    def status(self) -> dict:
        with self._lock:
            return {
                "training":         self._is_training,
                "steps_done":       self._steps_done,
                "total_steps":      self._total_steps,
                "pct_done":         round(100 * self._steps_done / max(self._total_steps, 1), 1),
                "best_mean_reward": round(self._best_mean_reward, 4),
                "model_exists":     (MODEL_DIR / "best_model.zip").exists(),
                "error":            self._error,
                "n_envs":           self._n_envs,
            }

    def load_best_model(self) -> Optional[SB3PolicyAgent]:
        """Load the best saved PPO model. Returns None if no model saved yet."""
        model_path = MODEL_DIR / "best_model"
        if not model_path.with_suffix(".zip").exists():
            return None
        try:
            from stable_baselines3 import PPO
            model = PPO.load(str(model_path))
            # Pass scaler arrays so inference matches training-time normalization
            return SB3PolicyAgent(
                model,
                self._symbols,
                self._learner._feature_cols,
                scaler_mean=getattr(self._learner, "_scaler_mean", None),
                scaler_std=getattr(self._learner,  "_scaler_std",  None),
            )
        except Exception:
            return None

    # ── Training loop ───────────────────────────────────────────────────────

    def _train_loop(self) -> None:
        try:
            self._do_train()
        except Exception as e:
            err = traceback.format_exc()
            with self._lock:
                self._error       = str(e)
                self._is_training = False
            self._broadcast({"type": "sb3_error", "message": err[:2000]})
        finally:
            with self._lock:
                self._is_training = False

    def _do_train(self) -> None:
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import BaseCallback
        from stable_baselines3.common.vec_env import (
            SubprocVecEnv, DummyVecEnv, VecMonitor,
        )

        n_envs = self._n_envs

        # H10: seed the whole stack from ONE master seed so the run is
        # reproducible (numpy/torch/SB3 global RNG).
        seed_everything(self._seed)
        self._broadcast({
            "type":    "sb3_status",
            "message": f"master seed = {self._seed} (workers/torch/PPO derived)",
        })

        # H3: the proxy snapshots the scaler arrays NOW and ships them to every
        # worker. If the scaler were unfitted here, every worker would train on
        # raw obs. start() already gates on scaler_ready(), but assert defensively
        # in case _do_train is ever entered another way.
        if not self.scaler_ready():
            raise RuntimeError(
                "scaler NOT fitted at training start — would train on raw "
                "observations (H3). Refusing."
            )

        # Build a minimal picklable proxy — avoids sending the full replay
        # buffer (~tens of MB) to each subprocess worker.
        proxy = _LearnerProxy(self._learner)

        # H10: per-worker seeds derived from the single master seed via
        # SeedSequence.spawn — decorrelated AND reproducible (was: seed=i).
        worker_seeds = derive_worker_seeds(self._seed, n_envs)

        factories = [
            _EnvFactory(
                symbols       = self._symbols,
                learner_proxy = proxy,
                use_real_data = self._use_real_data,
                use_hourly    = self._use_hourly,
                seed          = worker_seeds[i],   # decorrelated per-worker seed
            )
            for i in range(n_envs)
        ]

        # Try true parallel subprocesses; fall back to sequential dummy envs.
        if n_envs > 1:
            try:
                import sys
                _start = "spawn" if sys.platform == "win32" else "fork"
                env = SubprocVecEnv(factories, start_method=_start)
                self._broadcast({
                    "type":    "sb3_status",
                    "message": f"using {n_envs} parallel envs (SubprocVecEnv)",
                })
            except Exception as spawn_err:
                self._broadcast({
                    "type":    "sb3_status",
                    "message": f"SubprocVecEnv failed ({spawn_err!s:.80}) — using DummyVecEnv",
                })
                env = DummyVecEnv(factories)
        else:
            env = DummyVecEnv(factories)
            self._broadcast({
                "type":    "sb3_status",
                "message": "using 1 env (DummyVecEnv)",
            })

        env = VecMonitor(env)

        # Resume from checkpoint if available
        model_path = MODEL_DIR / "best_model"
        bc_marker  = MODEL_DIR / ".bc_mode"  # presence = model is BC-derived
        if model_path.with_suffix(".zip").exists():
            model = PPO.load(str(model_path), env=env)

            # A persistent marker file records whether this model originated
            # from BC. The marker survives arbitrary restarts so we can always
            # apply gentle hyperparameters, not just when num_timesteps is low.
            is_bc_fresh = (
                model.num_timesteps < 50_000
                and abs(model.policy.log_std.data.mean().item() + 1.0) < 0.1
            )
            if is_bc_fresh:
                # First resume from BC checkpoint — write marker for future resumes
                bc_marker.write_text("bc")

            if bc_marker.exists():
                # BC-derived model: gentle hyperparameters preserve the prior.
                # Aggressive ent_coef / LR cause catastrophic forgetting.
                self._broadcast({"type": "sb3_status",
                    "message": "BC-derived model — using gentle fine-tune hyperparameters"})
                model.ent_coef     = 0.005
                model.learning_rate = 1e-4
                model._setup_lr_schedule()
            else:
                self._broadcast({"type": "sb3_status",
                    "message": "resuming from saved checkpoint (non-BC)"})
                model.ent_coef = 0.03

            # target_kl circuit-breaker: SB3 PPO stops the update early if the
            # policy moves more than this per-update KL distance. Catches
            # catastrophic gradient spikes from regime changes (e.g., the
            # Stage 2 environment-realism shock) that would otherwise silently
            # destroy the BC prior overnight.
            model.target_kl = 0.03

            with self._lock:
                self._steps_done = model.num_timesteps
        else:
            self._broadcast({"type": "sb3_status",
                             "message": f"creating new PPO model ({n_envs} envs)"})
            model = PPO(
                "MlpPolicy",
                env,
                learning_rate = 3e-4,
                n_steps       = 2048,           # rollout steps per env per update
                batch_size    = 256,            # minibatch size for gradient step
                n_epochs      = 10,
                gamma         = 0.95,           # lower discount for short episodes (60-500 bars)
                gae_lambda    = 0.95,           # GAE parameter
                clip_range    = 0.2,
                ent_coef      = 0.01,           # encourages exploration
                vf_coef       = 0.5,
                max_grad_norm = 0.5,            # critical: financial rewards can spike
                target_kl     = 0.03,           # early-stop updates that drift too far
                policy_kwargs = dict(net_arch=[256, 256]),
                seed          = self._seed,     # H10: seed PPO's internal RNG
                verbose       = 0,
            )

        trainer_ref = self

        class ProgressCallback(BaseCallback):
            def __init__(self) -> None:
                super().__init__(verbose=0)
                self._last_checkpoint = 0

            def _on_step(self) -> bool:
                # Check for stop signal
                if trainer_ref._stop_flag.is_set():
                    return False

                # Update step counter (num_timesteps counts all envs combined)
                with trainer_ref._lock:
                    trainer_ref._steps_done = self.num_timesteps

                # Broadcast progress every 1 000 steps
                if self.num_timesteps % 1_000 == 0:
                    ep_info    = list(self.model.ep_info_buffer) if hasattr(self.model, "ep_info_buffer") else []
                    ep_rewards = [e["r"] for e in ep_info if "r" in e]
                    mean_r     = float(np.mean(ep_rewards)) if ep_rewards else 0.0
                    trainer_ref._broadcast({
                        "type":        "sb3_progress",
                        "steps":       self.num_timesteps,
                        "total_steps": trainer_ref._total_steps,
                        "pct_done":    round(100 * self.num_timesteps / max(trainer_ref._total_steps, 1), 1),
                        "mean_reward": round(mean_r, 3),
                    })

                # Save checkpoint every CHECKPOINT_EVERY steps
                if self.num_timesteps - self._last_checkpoint >= SB3Trainer.CHECKPOINT_EVERY:
                    model.save(str(MODEL_DIR / "best_model"))
                    self._last_checkpoint = self.num_timesteps

                    ep_info    = list(self.model.ep_info_buffer) if hasattr(self.model, "ep_info_buffer") else []
                    ep_rewards = [e["r"] for e in ep_info if "r" in e]
                    mean_ep_r  = float(np.mean(ep_rewards)) if ep_rewards else 0.0

                    if mean_ep_r > trainer_ref._best_mean_reward:
                        trainer_ref._best_mean_reward = mean_ep_r

                    trainer_ref._broadcast({
                        "type":             "sb3_checkpoint",
                        "steps":            self.num_timesteps,
                        "mean_ep_reward":   round(mean_ep_r, 3),
                        "best_mean_reward": round(trainer_ref._best_mean_reward, 3),
                    })

                return True

        self._broadcast({
            "type":    "sb3_status",
            "message": f"PPO training — {self._total_steps:,} steps target ({n_envs} envs)",
        })

        try:
            model.learn(
                total_timesteps     = self._total_steps,
                callback            = ProgressCallback(),
                reset_num_timesteps = False,
                progress_bar        = False,
            )
        finally:
            env.close()   # shut down subprocess workers cleanly

        # Final save
        model.save(str(MODEL_DIR / "best_model"))
        self._broadcast({
            "type":             "sb3_done",
            "steps":            self._total_steps,
            "best_mean_reward": round(self._best_mean_reward, 3),
            "message":          "PPO training complete — type 'sb3 activate' to use the model",
        })
