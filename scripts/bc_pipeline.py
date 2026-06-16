"""
Behavior Cloning pipeline: warm-start PPO from the classical GA agent.

Run on server (or laptop) via:
    python scripts/bc_pipeline.py collect   # collect demos from GA
    python scripts/bc_pipeline.py train     # train BC init model
    python scripts/bc_pipeline.py all       # both, sequentially

Output: data/training/sb3_model/bc_init.zip — SB3 PPO model with policy
weights initialized from GA behavior. Use `sb3 bc_init` in the web UI
to install it as the starting checkpoint for PPO fine-tuning.

Design:
- Run GA agent (SignalAgent with 12 strategies) across all synthetic
  scenarios + real data episodes, recording (obs, action) pairs.
- action = ga_signal * ga_confidence, clipped to [-1, 1].
- Train PPO policy network on MSE loss against GA actions.
- Save as SB3 PPO model that can be loaded by sb3_agent.py.
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

# Make project root importable
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.learning_agent import LearningAgent
from agents.signal_agent import (
    SignalAgent, SMACrossoverStrategy, MeanReversionStrategy,
    MomentumBreakoutStrategy, TrendReversalStrategy,
    TimeSeriesMomentumStrategy, SupertrendStrategy,
    BollingerSqueezeStrategy, ElderImpulseStrategy,
    RSIDivergenceStrategy, VolatilityRegimeStrategy,
    PriceMACDDivergenceStrategy, CrossSectionalMomentumStrategy,
)
from agents.trading_env import TradingEnv
from config.settings import Settings


# ── Paths ─────────────────────────────────────────────────────────────────────

MODEL_DIR     = ROOT / "data" / "training" / "sb3_model"
LEARNER_PATH  = ROOT / "data" / "training" / "scaler.npz"
DEMOS_PATH    = ROOT / "data" / "training" / "bc_demonstrations.npz"
BC_INIT_PATH  = MODEL_DIR / "bc_init"    # SB3 saves with .zip suffix added


# ── Universe (must match app.py + training) ───────────────────────────────────

DEFAULT_UNIVERSE = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "AVGO",
    "ORCL", "CRM", "ADBE", "NFLX", "AMD", "INTC", "QCOM", "CSCO",
    "JPM", "V", "MA", "BAC", "WFC", "GS", "MS", "C",
    "JNJ", "PFE", "UNH", "MRK", "LLY", "ABBV", "TMO", "ABT",
    "XOM", "CVX", "COP", "WMT", "HD", "MCD", "KO", "PEP",
]


# ── Step 1: Load or create LearningAgent with fitted scaler ───────────────────

def load_learner(symbols: list[str]) -> LearningAgent:
    """Load the LearningAgent used in training (for scaler + feature_cols).

    Audit H15: the saved scaler.npz carries an explicit `n_sym_features` key
    (the sym_block boundary at fit time). The old code IGNORED it and used
    `len(data["mean"])`, with no check that it matched the current universe. If
    the universe (or per-symbol feature layout) drifted between collect and
    train, encode_state_norm would split the observation at the WRONG index and
    silently corrupt every normalized input. We now READ the saved key and
    VALIDATE it against len(symbols) × len(feature_cols), raising loudly on drift.
    """
    learner = LearningAgent(symbols=symbols)
    expected_n_sym = len(symbols) * len(learner._feature_cols)

    # Try loading fitted scaler from disk
    if LEARNER_PATH.exists():
        data = np.load(LEARNER_PATH)

        # Read the saved boundary from its own key (source of truth), falling
        # back to len(mean) only for legacy files written before the key existed.
        if "n_sym_features" in getattr(data, "files", []):
            saved_n_sym = int(np.asarray(data["n_sym_features"]).reshape(-1)[0])
        else:
            saved_n_sym = int(len(data["mean"]))
            print(f"[bc] WARN scaler.npz has no n_sym_features key — "
                  f"falling back to len(mean)={saved_n_sym}")

        # The scaler arrays themselves must agree with the saved boundary.
        if len(data["mean"]) != saved_n_sym:
            raise ValueError(
                f"[bc] corrupt scaler: n_sym_features={saved_n_sym} but "
                f"len(mean)={len(data['mean'])} — refusing to mis-slice obs (H15)."
            )

        # Hard gate against universe / feature-layout drift.
        if saved_n_sym != expected_n_sym:
            raise ValueError(
                f"[bc] scaler universe drift (H15): saved n_sym_features="
                f"{saved_n_sym} but current universe expects "
                f"{len(symbols)} symbols × {len(learner._feature_cols)} features "
                f"= {expected_n_sym}. The scaler was fit on a different universe; "
                f"re-collect/re-fit on the current universe instead of silently "
                f"corrupting observation boundaries."
            )

        learner._scaler_mean    = data["mean"]
        learner._scaler_std     = data["std"]
        learner._n_sym_features = saved_n_sym
        print(f"[bc] loaded scaler from {LEARNER_PATH} "
              f"(n_sym_features={learner._n_sym_features}, validated vs universe)")
    else:
        print(f"[bc] WARN no scaler at {LEARNER_PATH} — observations will be unnormalized")
    return learner


# ── Step 2: Build the GA SignalAgent (same 12 strategies as teacher) ──────────

def build_ga_agent(settings: Settings) -> SignalAgent:
    """Recreate the GA SignalAgent configuration from teacher_agent.py."""
    return SignalAgent(
        SMACrossoverStrategy(
            rsi_overbought=settings.rsi_overbought,
            rsi_oversold=settings.rsi_oversold,
            max_gap_pct=settings.max_gap_pct,
        ),
        MeanReversionStrategy(
            rsi_overbought=min(settings.rsi_overbought, 70),
            rsi_oversold=max(settings.rsi_oversold, 30),
        ),
        MomentumBreakoutStrategy(breakout_pct=0.03),
        TrendReversalStrategy(overbought_soft=65, oversold_soft=35),
        TimeSeriesMomentumStrategy(),
        SupertrendStrategy(),
        BollingerSqueezeStrategy(),
        ElderImpulseStrategy(),
        RSIDivergenceStrategy(),
        VolatilityRegimeStrategy(),
        PriceMACDDivergenceStrategy(),
        CrossSectionalMomentumStrategy(),
        epsilon=0.0,   # no random exploration for demos — we want deterministic GA behavior
    )


# ── Step 3: Convert GA signal DF → action vector in [-1, 1]^n_symbols ─────────

def signals_to_action(signals_df, symbols: list[str]) -> np.ndarray:
    """
    Convert SignalAgent output to a PPO-compatible action vector.

    GA returns {-1, 0, +1} × confidence per symbol. PPO needs
    continuous action in [-1, 1]. We compute action = signal * confidence.
    Symbols missing from signals_df (warmup bars) → 0.
    """
    action = np.zeros(len(symbols), dtype=np.float32)
    for i, sym in enumerate(symbols):
        if sym in signals_df.index:
            s = signals_df.loc[sym, "signal"]
            c = signals_df.loc[sym, "confidence"]
            action[i] = float(s) * float(c)
    return np.clip(action, -1.0, 1.0)


# ── Step 4: Collect demonstrations ────────────────────────────────────────────

def collect_demonstrations(
    symbols:          list[str],
    n_episodes:       int = 120,
    use_real_data:    bool = True,
    use_hourly:       bool = False,
    gamma:            float = 0.95,
    seed:             int = 42,
    verbose:          bool = True,
) -> None:
    """
    Run the GA agent across many episodes and save (obs, action, mc_return) tuples.

    We also record Monte-Carlo discounted returns per step so the value head
    can be warm-started in addition to the policy — without this, PPO
    fine-tuning's first gradients from a random value function destroy the
    BC-initialized actor in ~1 update (documented catastrophic forgetting).
    """
    learner = load_learner(symbols)
    ga = build_ga_agent(Settings())

    env = TradingEnv(
        symbols       = symbols,
        learner       = learner,
        use_real_data = use_real_data,
        use_hourly    = use_hourly,
        seed          = seed,
    )

    all_obs:     list[np.ndarray] = []
    all_action:  list[np.ndarray] = []
    all_return:  list[float]       = []

    t0 = time.time()
    skipped_ep = 0

    for ep in range(n_episodes):
        try:
            obs, _ = env.reset()
        except Exception as e:
            print(f"[bc] ep {ep} reset failed: {e}")
            skipped_ep += 1
            continue

        assert env._current_features is not None, "env.reset() failed to populate features"

        ep_obs:     list[np.ndarray] = []
        ep_action:  list[np.ndarray] = []
        ep_reward:  list[float]       = []

        done      = False
        truncated = False
        step      = 0

        while not (done or truncated):
            # Ask the GA what it would do here
            try:
                sig_df = ga.generate_signals(
                    env._current_ts,
                    env._current_features,
                    env._portfolio.get_state(),
                )
                action = signals_to_action(sig_df, symbols)
            except Exception as e:
                if verbose and step == 0:
                    print(f"[bc] ep {ep} step {step}: GA error {e}, using flat action")
                action = np.zeros(len(symbols), dtype=np.float32)

            # Record BEFORE stepping — obs matches the action taken
            ep_obs.append(obs.astype(np.float32))
            ep_action.append(action.astype(np.float32))

            obs, reward, done, truncated, _ = env.step(action)
            ep_reward.append(float(reward))
            step += 1

        # Compute Monte-Carlo discounted returns per step (for value warm-start)
        ep_returns = np.zeros(len(ep_reward), dtype=np.float32)
        running    = 0.0
        for i in reversed(range(len(ep_reward))):
            running = ep_reward[i] + gamma * running
            ep_returns[i] = running

        all_obs.extend(ep_obs)
        all_action.extend(ep_action)
        all_return.extend(ep_returns.tolist())

        if verbose and (ep + 1) % 10 == 0:
            elapsed = time.time() - t0
            print(f"[bc] ep {ep+1}/{n_episodes}  "
                  f"demos so far: {len(all_obs):>6}  "
                  f"elapsed: {elapsed:.1f}s")

    obs_arr     = np.stack(all_obs,    axis=0)
    action_arr  = np.stack(all_action, axis=0)
    returns_arr = np.array(all_return, dtype=np.float32)

    DEMOS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DEMOS_PATH,
                        obs=obs_arr, action=action_arr, mc_return=returns_arr)

    print(f"\n[bc] saved {len(all_obs)} demonstrations to {DEMOS_PATH}")
    print(f"[bc]   obs shape:    {obs_arr.shape}")
    print(f"[bc]   action shape: {action_arr.shape}")
    print(f"[bc]   return shape: {returns_arr.shape}")
    print(f"[bc]   skipped eps:  {skipped_ep}/{n_episodes}")
    print(f"[bc]   action stats: min={action_arr.min():.3f} "
          f"max={action_arr.max():.3f} "
          f"mean={action_arr.mean():.3f} "
          f"nonzero_frac={(np.abs(action_arr) > 0.01).mean():.3f}")
    print(f"[bc]   return stats: mean={returns_arr.mean():.3f} "
          f"std={returns_arr.std():.3f} "
          f"min={returns_arr.min():.3f} "
          f"max={returns_arr.max():.3f}")


# ── Step 5: Train BC on collected demonstrations ──────────────────────────────

def select_best_bc_state(policy, val_score, best_state, best_val, patience):
    """
    Standard early-stopping checkpoint selector (audit H16).

    On each epoch, compare `val_score` to the running `best_val`. If it improved,
    snapshot a DETACHED clone of the policy weights as the new best and reset
    patience; otherwise increment patience. The caller saves/restores
    `best_state` at the end so the model that ships is the BEST-validation one,
    NOT whatever weights happened to be live when patience overflowed
    (post-peak, decayed weights — the pre-fix bug).

    Returns (best_state, best_val, patience, improved).
    """
    improved = val_score < best_val - 1e-5
    if improved:
        best_state = {k: v.detach().clone() for k, v in policy.state_dict().items()}
        best_val   = val_score
        patience   = 0
    else:
        patience  += 1
    return best_state, best_val, patience, improved


def _policy_forward(policy, obs_batch):
    """
    Forward obs through SB3 policy returning (action_mean, value).
    Handles both shared and separate features_extractor configurations.
    """
    # Default MlpPolicy has share_features_extractor=True
    features = policy.extract_features(obs_batch)
    if policy.share_features_extractor:
        latent_pi, latent_vf = policy.mlp_extractor(features)
    else:
        # When not shared, extract_features returns (pi_features, vf_features)
        pi_features, vf_features = features
        latent_pi = policy.mlp_extractor.forward_actor(pi_features)
        latent_vf = policy.mlp_extractor.forward_critic(vf_features)
    mean  = policy.action_net(latent_pi)
    value = policy.value_net(latent_vf).squeeze(-1)
    return mean, value


def train_bc(
    symbols:        list[str],
    n_epochs:       int = 40,
    batch_size:     int = 512,
    learning_rate:  float = 3e-4,
    val_split:      float = 0.10,
    log_std_init:   float = -1.0,   # σ ≈ 0.37 — keeps exploration alive
    value_coef:     float = 0.5,
    seed:           int = 42,
) -> None:
    """
    Load demonstrations and train a fresh PPO policy+value net on them.

    Two heads are trained jointly:
    - Policy head: MSE against GA actions
    - Value head: MSE against Monte-Carlo discounted returns

    Training the value head during BC is critical: without it, PPO
    fine-tuning's first advantage estimates come from a random value
    function → massive policy updates → BC prior destroyed.
    """
    if not DEMOS_PATH.exists():
        print(f"[bc] ERROR: no demonstrations at {DEMOS_PATH}")
        print(f"[bc] Run: python {Path(__file__).name} collect")
        sys.exit(1)

    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    print(f"[bc] loading demonstrations from {DEMOS_PATH}")
    data = np.load(DEMOS_PATH)
    obs_all    = data["obs"]
    action_all = data["action"]
    return_all = data["mc_return"] if "mc_return" in data.files else np.zeros(len(obs_all), dtype=np.float32)
    have_returns = "mc_return" in data.files
    if not have_returns:
        print("[bc] WARN no mc_return in demos — value head will NOT be warm-started")
        print("[bc]      (rerun `collect` to include Monte-Carlo returns)")
    print(f"[bc]   {len(obs_all)} demos, obs dim {obs_all.shape[1]}, "
          f"action dim {action_all.shape[1]}")

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(obs_all))
    obs_all    = obs_all[idx]
    action_all = action_all[idx]
    return_all = return_all[idx]

    n_val = int(len(obs_all) * val_split)
    obs_train,    obs_val    = obs_all[n_val:],    obs_all[:n_val]
    action_train, action_val = action_all[n_val:], action_all[:n_val]
    return_train, return_val = return_all[n_val:], return_all[:n_val]
    print(f"[bc]   train: {len(obs_train)}  val: {len(obs_val)}")

    learner = load_learner(symbols)
    env_factory = lambda: TradingEnv(
        symbols=symbols, learner=learner,
        use_real_data=True, use_hourly=False, seed=seed,
    )
    dummy = DummyVecEnv([env_factory])

    print(f"[bc] creating fresh PPO with matching architecture")
    # Explicit squash_output=False is SB3 default; we pin it so downstream
    # config changes can't silently break BC at inference time.
    model = PPO(
        "MlpPolicy",
        dummy,
        learning_rate=learning_rate,   # stored on model for future fine-tuning
        n_steps=2048, batch_size=256, n_epochs=10,
        gamma=0.95, gae_lambda=0.95,
        clip_range=0.2, ent_coef=0.01, vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(net_arch=[256, 256], squash_output=False),
        verbose=0,
    )
    policy = model.policy
    assert not policy.squash_output, "squash_output must be False for BC (GA actions already in [-1,1])"

    device = policy.device
    opt = torch.optim.Adam(policy.parameters(), lr=learning_rate)

    obs_train_t    = torch.from_numpy(obs_train).float().to(device)
    action_train_t = torch.from_numpy(action_train).float().to(device)
    return_train_t = torch.from_numpy(return_train).float().to(device)
    obs_val_t      = torch.from_numpy(obs_val).float().to(device)
    action_val_t   = torch.from_numpy(action_val).float().to(device)
    return_val_t   = torch.from_numpy(return_val).float().to(device)

    best_val   = float("inf")
    best_state = None   # H16: snapshot of the BEST-validation weights
    patience   = 0
    MAX_PATIENCE = 5

    for epoch in range(n_epochs):
        perm = torch.randperm(len(obs_train_t))
        epoch_pi_loss = 0.0
        epoch_vf_loss = 0.0
        n_batches     = 0

        policy.train()
        for start in range(0, len(perm), batch_size):
            batch_idx = perm[start:start + batch_size]
            obs_b    = obs_train_t[batch_idx]
            act_b    = action_train_t[batch_idx]
            ret_b    = return_train_t[batch_idx]

            mean, value = _policy_forward(policy, obs_b)

            pi_loss = F.mse_loss(mean, act_b)
            vf_loss = F.mse_loss(value, ret_b) if have_returns else torch.zeros((), device=device)
            loss    = pi_loss + value_coef * vf_loss

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

            epoch_pi_loss += pi_loss.item()
            epoch_vf_loss += float(vf_loss.item() if have_returns else 0.0)
            n_batches     += 1

        policy.eval()
        with torch.no_grad():
            val_mean, val_value = _policy_forward(policy, obs_val_t)
            val_pi_loss = F.mse_loss(val_mean, action_val_t).item()
            val_vf_loss = F.mse_loss(val_value, return_val_t).item() if have_returns else 0.0
            pred_nonzero = (val_mean.abs() > 0.01).float().mean().item()
            # Correlation between predicted and actual actions
            a_pred = val_mean.flatten().cpu().numpy()
            a_true = action_val_t.flatten().cpu().numpy()
            corr = float(np.corrcoef(a_pred, a_true)[0, 1]) if a_true.std() > 1e-6 else 0.0

        train_pi = epoch_pi_loss / max(n_batches, 1)
        train_vf = epoch_vf_loss / max(n_batches, 1)
        print(f"[bc] epoch {epoch+1:>2}/{n_epochs}  "
              f"train pi={train_pi:.5f} vf={train_vf:.5f}  "
              f"val pi={val_pi_loss:.5f} vf={val_vf_loss:.5f}  "
              f"corr={corr:+.3f} nonzero={pred_nonzero:.3f}")

        combined_val = val_pi_loss + value_coef * val_vf_loss
        # H16: track AND snapshot the best-validation weights (not just the
        # scalar). Without the snapshot, the final epoch's post-peak weights are
        # what model.save() persists below.
        best_state, best_val, patience, improved = select_best_bc_state(
            policy, combined_val, best_state, best_val, patience,
        )
        if not improved and patience >= MAX_PATIENCE:
            print(f"[bc] early stopping at epoch {epoch+1} (no val improvement)")
            break

    # H16: restore the BEST-validation weights before saving. Early stopping (or
    # simply running to the last epoch past the val minimum) otherwise leaves the
    # live policy on post-peak, decayed weights — the BC-initialized PPO start
    # point would be systematically worse than the run actually achieved.
    if best_state is not None:
        policy.load_state_dict(best_state)
        print(f"[bc] restored BEST-val weights (best combined val={best_val:.5f})")

    # Set log_std to a reasonable level — too low kills exploration during fine-tune,
    # too high makes actions noisy. -1.0 gives σ≈0.37 — a sweet spot.
    # Applied AFTER restoring best weights so exploration noise is set on the
    # checkpoint we actually ship.
    with torch.no_grad():
        policy.log_std.data.fill_(log_std_init)
        print(f"[bc] set log_std to {log_std_init} (std ~= {np.exp(log_std_init):.3f})")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(str(BC_INIT_PATH))
    print(f"\n[bc] saved BC-initialized model to {BC_INIT_PATH.with_suffix('.zip')}")
    print(f"[bc] to activate: in the web UI command box, type 'sb3 bc_init' then 'sb3 train <steps>'")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Behavior Cloning pipeline")
    parser.add_argument(
        "phase", choices=["collect", "train", "all"],
        help="collect demos, train BC, or both",
    )
    parser.add_argument("--episodes",  type=int, default=120, help="episodes for collect phase")
    parser.add_argument("--epochs",    type=int, default=40,  help="epochs for train phase")
    parser.add_argument("--batch",     type=int, default=512)
    parser.add_argument("--lr",        type=float, default=3e-4)
    parser.add_argument("--seed",      type=int, default=42)
    parser.add_argument("--no-real",   action="store_true", help="disable real data episodes")
    parser.add_argument("--hourly",    action="store_true", help="include hourly data episodes")
    args = parser.parse_args()

    symbols = DEFAULT_UNIVERSE
    print(f"[bc] universe: {len(symbols)} symbols")

    if args.phase in ("collect", "all"):
        collect_demonstrations(
            symbols=symbols,
            n_episodes=args.episodes,
            use_real_data=not args.no_real,
            use_hourly=args.hourly,
            seed=args.seed,
        )

    if args.phase in ("train", "all"):
        train_bc(
            symbols=symbols,
            n_epochs=args.epochs,
            batch_size=args.batch,
            learning_rate=args.lr,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
