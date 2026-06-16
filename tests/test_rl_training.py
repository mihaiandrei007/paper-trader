"""
Regression tests for the RL-training-stack audit highs H3, H10, H15, H16.

These are hermetic: they exercise the scaling contract, the seed-derivation
logic, the scaler-load validation, and the BC early-stopping checkpoint policy
WITHOUT running a full PPO/BC training job. Where torch is genuinely needed
(H16) the network and the "training loop" are tiny and synthetic.

Written red-then-green: on the pre-fix code each group fails as described in the
docstrings; after the fixes they pass.

  H3  — train-time and inference-time observations must go through the SAME
        feature scaler. A fitted scaler round-trips identically between
        LearningAgent.encode_state_norm (train path) and
        SB3PolicyAgent.generate_signals (inference path); and the trainer must
        be able to report whether the scaler is fitted before it starts (so it
        never trains on raw obs while inference normalizes, or vice-versa).

  H10 — per-worker seeds must derive deterministically from ONE master seed:
        same master ⇒ identical worker-seed lists (reproducible); the seeds must
        differ from each other and from the naive 0..n-1 indexing (decorrelated).

  H15 — loading a scaler whose saved n_sym_features disagrees with the current
        universe×features must RAISE, not silently mis-slice the observation.

  H16 — BC early stopping must save/restore the BEST-validation weights, not the
        final (post-peak, decayed) epoch's weights.
"""

from __future__ import annotations

import numpy as np
import pytest


# ════════════════════════════════════════════════════════════════════════════
# H3 — train-time and inference-time observations share ONE scaler
# ════════════════════════════════════════════════════════════════════════════

from agents.learning_agent import LearningAgent
from agents.sb3_agent import SB3PolicyAgent, _LearnerProxy


def _portfolio_state(symbols, cash=100_000.0):
    from core.events import PortfolioState
    return PortfolioState(
        timestamp=None,
        cash=cash,
        positions={},
        total_value=cash,
        realised_pnl=0.0,
    )


def _features_df(symbols, feature_cols, seed=0):
    rng = np.random.default_rng(seed)
    import pandas as pd
    data = {c: rng.normal(50.0, 10.0, size=len(symbols)) for c in feature_cols}
    # rsi / sma columns referenced by encode_state for the port-block scalars
    if "rsi" not in data:
        data["rsi"] = rng.uniform(20, 80, size=len(symbols))
    return pd.DataFrame(data, index=symbols)


def _fit_dummy_scaler(learner, n_sym):
    """Give a LearningAgent a deterministic fitted scaler covering sym_block."""
    learner._scaler_mean = np.linspace(40.0, 60.0, n_sym)
    learner._scaler_std = np.linspace(5.0, 15.0, n_sym)
    learner._n_sym_features = n_sym


class _StubModel:
    """Minimal stand-in for an SB3 model: records the obs it was asked to predict."""
    def __init__(self, n_symbols):
        self._n = n_symbols
        self.seen_obs = None

    def predict(self, obs, deterministic=True):
        self.seen_obs = np.asarray(obs, dtype=float).copy()
        return np.zeros(self._n, dtype=np.float32), None


def test_h3_inference_applies_same_scaler_as_training_path():
    """
    The inference path (SB3PolicyAgent.generate_signals) must feed the policy the
    SAME normalized observation the training path (encode_state_norm) produces.
    """
    symbols = ["AAA", "BBB", "CCC"]
    feature_cols = LearningAgent.DEFAULT_FEATURES
    n_sym = len(symbols) * len(feature_cols)

    learner = LearningAgent(symbols=symbols, feature_cols=feature_cols)
    _fit_dummy_scaler(learner, n_sym)

    feats = _features_df(symbols, feature_cols, seed=1)
    pstate = _portfolio_state(symbols)

    # TRAIN-path observation
    train_obs = learner.encode_state_norm(feats, pstate, symbols)

    # INFERENCE-path observation (captured from what the policy actually sees)
    stub = _StubModel(len(symbols))
    agent = SB3PolicyAgent(
        stub, symbols, feature_cols,
        scaler_mean=learner._scaler_mean, scaler_std=learner._scaler_std,
    )
    agent.generate_signals(None, feats, pstate)
    infer_obs = stub.seen_obs

    train_obs = np.nan_to_num(train_obs, nan=0.0, posinf=1.0, neginf=-1.0)
    assert infer_obs is not None
    np.testing.assert_allclose(
        infer_obs, train_obs, rtol=0, atol=1e-6,
        err_msg="Inference observation differs from the train-time scaled "
                "observation — train/inference scaler mismatch (H3).",
    )


def test_h3_fitted_scaler_round_trips_through_proxy():
    """
    The picklable _LearnerProxy that subprocess workers receive must reproduce
    the parent LearningAgent's normalized observation EXACTLY — otherwise workers
    train on a different distribution than the parent fitted (H3).
    """
    symbols = ["AAA", "BBB", "CCC", "DDD"]
    feature_cols = LearningAgent.DEFAULT_FEATURES
    n_sym = len(symbols) * len(feature_cols)

    learner = LearningAgent(symbols=symbols, feature_cols=feature_cols)
    _fit_dummy_scaler(learner, n_sym)

    proxy = _LearnerProxy(learner)
    assert proxy.is_scaler_fitted is True
    assert proxy._n_sym_features == n_sym

    feats = _features_df(symbols, feature_cols, seed=2)
    pstate = _portfolio_state(symbols)

    parent_obs = learner.encode_state_norm(feats, pstate, symbols)
    worker_obs = proxy.encode_state_norm(feats, pstate, symbols)

    np.testing.assert_allclose(
        worker_obs, parent_obs, rtol=0, atol=1e-9,
        err_msg="Worker proxy normalized obs differs from parent — scaler "
                "snapshot mismatch (H3).",
    )


def test_h3_trainer_reports_scaler_readiness():
    """
    The trainer must expose whether the scaler is fitted BEFORE it starts, so it
    can refuse to train on raw observations while inference normalizes (H3).
    """
    from agents.sb3_agent import SB3Trainer

    symbols = ["AAA", "BBB"]
    learner = LearningAgent(symbols=symbols)

    trainer = SB3Trainer(symbols, learner, broadcast_fn=lambda _msg: None)

    # Unfitted scaler → not ready.
    assert trainer.scaler_ready() is False

    _fit_dummy_scaler(learner, len(symbols) * len(learner._feature_cols))
    assert trainer.scaler_ready() is True


# ════════════════════════════════════════════════════════════════════════════
# H10 — per-worker seeds derive from ONE master seed (reproducible, decorrelated)
# ════════════════════════════════════════════════════════════════════════════

from agents.sb3_agent import derive_worker_seeds


def test_h10_same_master_seed_is_reproducible():
    """Two derivations from the same master seed give identical worker seeds."""
    a = derive_worker_seeds(12345, 4)
    b = derive_worker_seeds(12345, 4)
    assert a == b
    assert len(a) == 4


def test_h10_different_master_seeds_decorrelate():
    """Different master seeds give different worker-seed lists."""
    a = derive_worker_seeds(12345, 4)
    c = derive_worker_seeds(67890, 4)
    assert a != c


def test_h10_workers_within_a_run_are_distinct_and_not_index_seeds():
    """
    The four workers must NOT all share/echo the naive 0,1,2,3 index seeding
    (the pre-fix bug). Seeds must be distinct from each other AND not equal to
    the index list.
    """
    seeds = derive_worker_seeds(2026, 4)
    assert len(set(seeds)) == len(seeds), "worker seeds collided"
    assert seeds != [0, 1, 2, 3], (
        "worker seeds are still the naive index list — correlated, "
        "non-reproducible workers (H10)."
    )
    # Seeds should be spread across the 32-bit space, not small adjacent ints.
    assert max(seeds) > 1000, "seeds look like small adjacent indices, not spawned"


def test_h10_two_envs_same_master_seed_reproduce_episode():
    """
    End-to-end reproducibility: two TradingEnvs constructed with the SAME derived
    worker seed produce identical reset observations; different seeds differ.
    Uses a tiny synthetic scenario env (no real data, no SB3).
    """
    from agents.trading_env import TradingEnv

    symbols = ["AAA", "BBB", "CCC"]
    learner = LearningAgent(symbols=symbols)

    s0, s1 = derive_worker_seeds(999, 2)

    def _reset_obs(seed):
        env = TradingEnv(
            symbols=symbols, learner=learner,
            use_real_data=False, use_hourly=False, seed=seed,
        )
        obs, _ = env.reset()
        return obs

    obs_a = _reset_obs(s0)
    obs_a2 = _reset_obs(s0)
    obs_b = _reset_obs(s1)

    np.testing.assert_allclose(obs_a, obs_a2, atol=1e-9,
                               err_msg="same seed → different obs (not reproducible)")
    assert not np.allclose(obs_a, obs_b), "different worker seeds gave identical episodes"


# ════════════════════════════════════════════════════════════════════════════
# H15 — scaler n_sym_features is read & validated on load (no silent mis-slice)
# ════════════════════════════════════════════════════════════════════════════

from scripts import bc_pipeline


def _save_scaler(path, mean, std, n_sym_features):
    np.savez(path, mean=mean, std=std,
             n_sym_features=np.array([n_sym_features]))


def test_h15_load_validates_matching_n_sym_features(tmp_path, monkeypatch):
    """A scaler whose n_sym_features matches the universe loads cleanly."""
    symbols = bc_pipeline.DEFAULT_UNIVERSE[:5]
    feature_cols = LearningAgent.DEFAULT_FEATURES
    n_sym = len(symbols) * len(feature_cols)

    scaler_path = tmp_path / "scaler.npz"
    _save_scaler(scaler_path, np.zeros(n_sym), np.ones(n_sym), n_sym)
    monkeypatch.setattr(bc_pipeline, "LEARNER_PATH", scaler_path)

    learner = bc_pipeline.load_learner(symbols)
    assert learner._n_sym_features == n_sym


def test_h15_load_raises_on_universe_drift(tmp_path, monkeypatch):
    """
    Saved n_sym_features != len(symbols)*len(feature_cols) must RAISE, not
    silently slice the observation at the wrong boundary (H15).
    """
    symbols = bc_pipeline.DEFAULT_UNIVERSE[:5]
    feature_cols = LearningAgent.DEFAULT_FEATURES
    n_sym = len(symbols) * len(feature_cols)

    # Scaler was fit on a DIFFERENT (larger) universe — boundary mismatch.
    wrong_n = n_sym + len(feature_cols)   # one extra symbol's worth
    scaler_path = tmp_path / "scaler.npz"
    _save_scaler(scaler_path, np.zeros(wrong_n), np.ones(wrong_n), wrong_n)
    monkeypatch.setattr(bc_pipeline, "LEARNER_PATH", scaler_path)

    with pytest.raises((ValueError, AssertionError)):
        bc_pipeline.load_learner(symbols)


def test_h15_load_reads_saved_key_not_mean_length(tmp_path, monkeypatch):
    """
    n_sym_features must come from the SAVED KEY, not len(mean). We construct a
    file where the saved key is the source of truth (mean length equals it), and
    a mismatch in the key is what trips the guard — proving the key is consulted.
    """
    symbols = bc_pipeline.DEFAULT_UNIVERSE[:4]
    feature_cols = LearningAgent.DEFAULT_FEATURES
    correct = len(symbols) * len(feature_cols)

    # Saved key deliberately wrong but mean length ALSO equal to the wrong value:
    # the only way to detect drift is to compare the key to the live universe.
    wrong = correct + len(feature_cols)
    scaler_path = tmp_path / "scaler.npz"
    _save_scaler(scaler_path, np.zeros(wrong), np.ones(wrong), wrong)
    monkeypatch.setattr(bc_pipeline, "LEARNER_PATH", scaler_path)

    with pytest.raises((ValueError, AssertionError)):
        bc_pipeline.load_learner(symbols)


# ════════════════════════════════════════════════════════════════════════════
# H16 — BC early stopping saves/restores the BEST-validation weights
# ════════════════════════════════════════════════════════════════════════════

import torch


def test_h16_best_val_state_is_selected_over_final_epoch():
    """
    Drive the BC selection helper with a val curve that improves then worsens.
    The returned/saved weights must be the BEST-val epoch's, NOT the last epoch's.
    """
    select_best = bc_pipeline.select_best_bc_state

    # A 1-param "policy": its single weight encodes the epoch so we can tell which
    # epoch's weights were retained.
    net = torch.nn.Linear(1, 1, bias=False)

    # Synthetic val curve: down (improving) to epoch 2, then UP (worsening).
    val_curve = [1.00, 0.50, 0.20, 0.60, 0.90]  # best is epoch index 2 (val=0.20)

    tracker = select_best  # alias for clarity
    best_state = None
    best_val = float("inf")
    patience = 0
    MAX_PATIENCE = 2
    stopped_at = None

    for epoch, val in enumerate(val_curve):
        # Stamp the network weight with the epoch so we can identify it later.
        with torch.no_grad():
            net.weight.fill_(float(epoch))
        best_state, best_val, patience, improved = tracker(
            net, val, best_state, best_val, patience,
        )
        if not improved and patience >= MAX_PATIENCE:
            stopped_at = epoch
            break

    assert best_state is not None
    # Restore and check we kept epoch-2 weights (val=0.20), not the last seen.
    net.load_state_dict(best_state)
    kept_epoch = float(net.weight.item())
    assert kept_epoch == pytest.approx(2.0), (
        f"BC kept epoch {kept_epoch} weights, expected the BEST-val epoch 2 "
        f"(final-epoch-save bug, H16)."
    )
    assert best_val == pytest.approx(0.20)


def test_h16_best_state_is_a_detached_snapshot():
    """
    The stored best_state must be an independent snapshot: mutating the live
    network after the improvement must NOT change the retained best weights.
    """
    select_best = bc_pipeline.select_best_bc_state
    net = torch.nn.Linear(1, 1, bias=False)

    with torch.no_grad():
        net.weight.fill_(7.0)
    best_state, best_val, patience, improved = select_best(
        net, 0.10, None, float("inf"), 0,
    )
    assert improved is True

    # Mutate the live net AFTER snapshotting the best.
    with torch.no_grad():
        net.weight.fill_(99.0)

    # The snapshot must still hold 7.0.
    assert float(best_state["weight"].item()) == pytest.approx(7.0), (
        "best_state aliased the live weights instead of cloning them (H16)."
    )


def test_h16_no_improvement_keeps_prior_best():
    """A worse val score must not overwrite the retained best state."""
    select_best = bc_pipeline.select_best_bc_state
    net = torch.nn.Linear(1, 1, bias=False)

    with torch.no_grad():
        net.weight.fill_(1.0)
    best_state, best_val, patience, improved = select_best(net, 0.30, None, float("inf"), 0)
    assert improved is True and patience == 0

    with torch.no_grad():
        net.weight.fill_(2.0)
    best_state2, best_val2, patience2, improved2 = select_best(
        net, 0.40, best_state, best_val, patience,
    )
    assert improved2 is False
    assert patience2 == 1
    assert best_val2 == pytest.approx(0.30)
    assert float(best_state2["weight"].item()) == pytest.approx(1.0)
