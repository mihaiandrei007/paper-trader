"""
TradingEnv — Gymnasium wrapper around the paper-trader simulation.

One episode = one randomly selected scenario (synthetic or real daily/hourly data).

Observation  : (n_symbols * n_features + 7) float32 vector — same encoding as
               LearningAgent.encode_state_norm()
Action       : Box(-1, 1, shape=(n_symbols,)) — position target per symbol
               +1 = full long, -1 = full short, magnitude = conviction
Reward       : per-bar risk-adjusted P&L, rescaled to [-1, 1]

Design decisions (from Architect + ML Scientist review 2026-04-12):
- Use PPO (not SAC): better for CPU-only, short episodes, non-stationary regimes
- No dead zone: signal = sign(action), confidence = abs(action)
  The RiskAgent's min_confidence is the only gate (set to 0.05 here for RL)
- Reward rescaled to [-1,1] for stronger gradient signal in temporal-difference learning
- Completely isolated agent instances — no shared state with TeacherAgent
- Minimal step(): no regime detection, no trailing stops, no epsilon exploration
  The RL agent must learn these from the reward signal
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import gymnasium as gym
from gymnasium import spaces

from agents.market_data import MarketDataAgent
from agents.risk import RiskManagementAgent, RiskConfig, MarketState
from agents.broker import ExecutionAgent, FixedBpsSlippage, PercentageFeeModel, make_realistic_retail_exec
from agents.portfolio import PortfolioAgent
from agents.learning_agent import LearningAgent
from config.settings import Settings


class TradingEnv(gym.Env):
    """
    Gymnasium-compatible environment wrapping the paper-trader simulation.

    Completely self-contained: creates fresh simulation agents on each reset().
    Safe to run in parallel with TeacherAgent — no shared mutable state.
    """

    metadata = {"render_modes": []}

    # Lower than TeacherAgent's default (0.25) so RL can learn fine-grained sizing.
    # RiskAgent still enforces exposure limits, drawdown halt, and ATR filters.
    RL_MIN_CONFIDENCE = 0.05

    def __init__(
        self,
        symbols:        list[str],
        learner:        LearningAgent,
        use_real_data:  bool            = True,
        use_hourly:     bool            = False,
        max_steps:      Optional[int]   = None,
        settings:       Optional[Settings] = None,
        initial_cash:   float           = 100_000.0,
        seed:           int             = 42,
    ) -> None:
        super().__init__()

        self.symbols      = symbols
        self.n_symbols    = len(symbols)
        self._learner     = learner
        self.use_real_data = use_real_data
        self.use_hourly   = use_hourly
        self.max_steps    = max_steps
        self.settings     = settings or Settings()
        self.initial_cash = initial_cash

        # State dimension: n_symbols × n_features + 7 portfolio scalars
        n_feats         = len(learner._feature_cols)
        self.state_dim  = self.n_symbols * n_feats + 7

        # Gymnasium spaces
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.state_dim,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0,
            shape=(self.n_symbols,),
            dtype=np.float32,
        )

        # Episode state — initialised in reset()
        self._mda:              Optional[MarketDataAgent]      = None
        self._portfolio:        Optional[PortfolioAgent]       = None
        self._risk:             Optional[RiskManagementAgent]  = None
        self._broker:           Optional[ExecutionAgent]       = None
        self._current_ts:       Optional[pd.Timestamp]        = None
        self._current_prices:   Optional[pd.DataFrame]        = None
        self._current_features: Optional[pd.DataFrame]        = None
        self._step_count:       int                           = 0
        self._n_bars:           int                           = 200
        self._return_window:    deque                         = deque(maxlen=20)

        self._rng = np.random.default_rng(seed)

    # ── Gymnasium interface ───────────────────────────────────────────────────

    def reset(
        self,
        seed:    Optional[int]  = None,
        options: Optional[dict] = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        ep_seed = int(self._rng.integers(0, 999_999))
        backend, ep_settings, n_bars = self._make_backend(ep_seed)

        self._n_bars      = n_bars
        self._step_count  = 0
        self._return_window.clear()

        # Fresh simulation agents — completely isolated from TeacherAgent
        self._mda = MarketDataAgent(backend, ep_settings)
        self._mda.load()

        rl_risk_cfg = RiskConfig(
            min_confidence = self.RL_MIN_CONFIDENCE,
            long_only      = False,   # shorts enabled so agent can learn bear strategies
        )
        self._risk = RiskManagementAgent(rl_risk_cfg, self.initial_cash)
        # Use Stage 2 realistic execution: Almgren-Chriss sqrt-law impact +
        # asymmetric slippage + IB-style fees + OHLC clipping. Without this
        # wiring the PPO trains against an unrealistic frictionless environment
        # and overstates edge by 15-40 bps per trade.
        self._broker = make_realistic_retail_exec(
            max_volume_participation = 0.05,
            eta                      = 0.15,
            asymmetry_ratio          = 1.25,
            per_share_fee            = 0.002,
            flat_min_fee             = 0.50,
        )
        self._portfolio = PortfolioAgent(self.initial_cash)

        # Advance one bar to produce the initial observation
        if self._mda.has_next():
            self._current_ts, self._current_prices, self._current_features = (
                self._mda.next_step()
            )

        obs = self._encode_obs()
        return obs, {}

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        assert self._portfolio is not None, "Call reset() before step()"

        before = self._portfolio.get_state()

        # 1. Action → signals from CURRENT bar's features (no dead zone)
        signals_df = self._action_to_signals(action)

        # 2. Compute orders using CURRENT bar's market state
        ms = MarketState(
            timestamp = self._current_ts,
            prices    = self._current_prices,
            features  = self._current_features,
        )
        orders = self._risk.apply_risk(signals_df, before, ms)

        # 3. Advance to NEXT bar BEFORE executing — eliminates lookahead bias.
        # Signal is based on bar t's close → order fills at bar t+1's open,
        # then portfolio is marked-to-market at bar t+1's close.
        self._step_count += 1
        done      = not self._mda.has_next()
        truncated = (self.max_steps is not None) and (self._step_count >= self.max_steps)

        if not done:
            self._current_ts, self._current_prices, self._current_features = (
                self._mda.next_step()
            )
            # 4. Execute at NEXT bar's OPEN (broker uses open price)
            fills = self._broker.simulate_execution(orders, self._current_prices)
            for fill in fills:
                self._portfolio.on_fill(fill)
            # 5. Mark-to-market at NEXT bar's close (standard end-of-bar equity)
            self._portfolio.on_market(self._current_ts, self._current_prices)
        else:
            # No next bar — orders can't fill, just mark existing positions
            fills = []

        after = self._portfolio.get_state()

        # 6. Reward — rescaled from [-0.3, 0.3] to [-1, 1]
        length_scale = self._n_bars / 200.0
        raw    = LearningAgent.compute_reward(before, after, length_scale=length_scale)
        reward = float(raw / 0.30)

        step_return = (after.total_value - before.total_value) / max(before.total_value, 1.0)
        self._return_window.append(step_return)

        obs = self._encode_obs()

        info = {
            "step":            self._step_count,
            "portfolio_value": after.total_value,
            "step_return":     step_return,
            "n_fills":         len(fills),
        }
        return obs, reward, done, truncated, info

    def render(self) -> None:
        pass  # no rendering needed

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _make_backend(self, seed: int):
        """Pick a random backend for this episode. Returns (backend, settings, n_bars)."""
        # Lazy imports avoid circular dependency issues
        from agents.teacher_agent import (
            _ScenarioBackend, _RealDataBackend,
            _HourlyRealDataBackend, SCENARIO_CATALOGUE,
        )
        from config.settings import HOURLY_SETTINGS

        r = float(self._rng.random())

        hourly_ok = self.use_hourly and _HourlyRealDataBackend.has_data()
        daily_ok  = self.use_real_data and bool(_RealDataBackend.available_tickers())

        if hourly_ok and r < 0.33:
            n_bars  = 500
            backend = _HourlyRealDataBackend(self.symbols, n_bars, seed)
            cfg     = HOURLY_SETTINGS
        elif daily_ok and r < 0.66:
            n_bars  = 120
            backend = _RealDataBackend(self.symbols, n_bars, seed)
            cfg     = self.settings
        else:
            sc      = SCENARIO_CATALOGUE[int(self._rng.integers(0, len(SCENARIO_CATALOGUE)))]
            n_bars  = sc.n_bars
            backend = _ScenarioBackend(self.symbols, sc, seed)
            cfg     = self.settings

        return backend, cfg, n_bars

    def _action_to_signals(self, action: np.ndarray) -> pd.DataFrame:
        """
        Convert [-1, 1]^n_symbols → signals_df(index=symbols, cols=[signal, confidence]).

        No dead zone: signal = sign(action), confidence = abs(action).
        Gradient flows everywhere; RiskAgent's min_confidence is the only gate.
        """
        action     = np.clip(action, -1.0, 1.0)
        signal     = np.where(action >= 0, 1, -1).astype(int)
        confidence = np.abs(action)
        return pd.DataFrame(
            {"signal": signal, "confidence": confidence},
            index=self.symbols,
        )

    def _encode_obs(self) -> np.ndarray:
        """Encode current bar as a normalized float32 observation vector."""
        if self._current_features is None or self._portfolio is None:
            return np.zeros(self.state_dim, dtype=np.float32)

        state = self._learner.encode_state_norm(
            self._current_features,
            self._portfolio.get_state(),
            self.symbols,
        )
        # Clamp NaN/inf from indicator warmup bars (first sma_long bars of an episode)
        state = np.nan_to_num(state, nan=0.0, posinf=1.0, neginf=-1.0)
        return state.astype(np.float32)
