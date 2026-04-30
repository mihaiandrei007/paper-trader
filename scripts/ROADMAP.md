# Paper Trader — Post-Stage-2 Roadmap

Captured 2026-04-15 after Stage 1 (critical bug fixes) + Stage 2 (execution realism)
were deployed. This document covers the plan for tomorrow through the next several
weeks, assuming PPO reward plateaus in the -0.1 to -0.3 range (the realistic outcome).

**Server:** Hetzner CPX41 at `46.62.246.199`, 8 vCPU, 32GB RAM, `~€10/month`.
**Model state:** BC-initialized PPO, target_kl=0.03 circuit-breaker active,
gentle fine-tune hyperparameters (ent_coef=0.005, lr=1e-4).

---

## Decision Gate — Morning Assessment (30 min)

Before ANY changes, check overnight result:

```bash
# via browser at http://46.62.246.199:5000, command box:
sb3 status
```

**Branching rules:**

| Overnight best reward | Action |
|-----------------------|--------|
| best < -0.50 | Rollback to `bc_init.zip`. Something went wrong. Investigate `train_errors.log`. |
| -0.50 ≤ best < -0.30 | Rollback + restart with even gentler settings (ent_coef=0.001, lr=5e-5). |
| -0.30 ≤ best ≤ -0.10 | **Expected outcome.** Proceed to Stage 3 (ensemble). |
| best > -0.10 | Unexpected upside. Still proceed to ensemble — it's strictly better. |

**What to look at besides reward:**
- Last 50 episode grades (are they mostly C/D or F/F?)
- Scenario-specific breakdown: does it do well on BULL/RECOVERY but F on SIDEWAYS?
- Mean oscillation width: tight (-0.1 to -0.15) = stable; wide (-0.05 to -0.35) = high variance
- Run `tail -100 data/server.log | grep -i error` — any silent failures?

---

## Stage 3 — Agreement Gating Ensemble (~3 hours, HIGHEST LEVERAGE)

### The idea

Stop trying to make PPO beat GA alone. Run BOTH in parallel. Only trade when they
agree on direction. When they disagree, stay flat. This:
- Filters out ~40% of low-conviction trades
- Floors performance at GA level (safe baseline)
- Published evidence: +0.2-0.5 Sharpe on multi-asset equity strategies

### Where the code goes

New file: `agents/ensemble_agent.py`

New method / wrapper that combines PPO + GA outputs at inference time.

### Pseudocode

```python
class AgreementGatingEnsemble:
    """
    Wraps a PPO policy and a classical SignalAgent. Emits signals only when
    both agree on direction. Size = min(|ppo_confidence|, |ga_confidence|).
    """
    def __init__(self, ppo_policy, ga_signal_agent, 
                 disagreement_action="flat"):  # or "use_ga"
        self._ppo = ppo_policy
        self._ga  = ga_signal_agent
        self._on_disagree = disagreement_action

    def generate_signals(self, ts, features_df, portfolio_state):
        # PPO output: DataFrame(index=symbols, cols=[signal, confidence])
        ppo_sig = self._ppo.generate_signals(ts, features_df, portfolio_state)
        # GA output: same format
        ga_sig  = self._ga.generate_signals(ts, features_df, portfolio_state)

        # Align on symbols
        common = ppo_sig.index.intersection(ga_sig.index)
        ppo_sig, ga_sig = ppo_sig.loc[common], ga_sig.loc[common]

        # Agreement: same sign (both +1 or both -1)
        agree = (ppo_sig["signal"] * ga_sig["signal"]) > 0

        # When they agree, use average. When they disagree, go flat.
        final_signal     = ppo_sig["signal"].where(agree, 0)
        final_confidence = ((ppo_sig["confidence"] + ga_sig["confidence"]) / 2).where(
            agree, 0.0)

        return pd.DataFrame({"signal": final_signal,
                             "confidence": final_confidence}, index=common)
```

### Wiring

In `web/app.py`, add command `ensemble activate` that creates an
`AgreementGatingEnsemble` and assigns it to `teacher._sb3_policy` (which
currently only holds the PPO alone).

### Testing

- Unit test: 40 symbols where PPO=long on 20, GA=long on 30, agreement=both long on 12 → ensemble signals = 12 longs.
- Integration test: run 5 episodes with GA alone, PPO alone, and ensemble. Ensemble total_return should be ≥ GA total_return in ≥3/5 of them (safety net property).

### Effort: ~3 hours total

- 60 min — write ensemble class + tests
- 30 min — wire into app.py + teacher_agent activation path  
- 60 min — local test runs across 5 scenarios
- 30 min — deploy to server + first backtest

---

## Stage 4 — Backtest Validation (~2 hours)

### Goal

Compare four policies on held-out real historical data (2023-2024, NOT in training set):

1. Buy-and-hold (baseline)
2. GA alone
3. PPO alone
4. **Ensemble (PPO + GA agreement gating)**

### Metrics to track

- Total return (period)
- Annualized return
- Sharpe ratio (needs risk-free rate — use 3% default)
- Max drawdown
- Number of trades
- Avg trade P&L
- Win rate

### How to backtest

The system already has a `_run_real_episode` path that runs a policy across real
data. Adapt it to accept an explicit policy argument and run across held-out
date range, then compare the four outputs side-by-side.

### Success criteria

**Ship the ensemble if:**
- Sharpe > 0.3 AND
- Max drawdown < 25% AND  
- Beats buy-and-hold on total return OR is meaningfully less volatile

**Don't ship if:**
- Negative Sharpe across all four policies (market regime issue, not strategy)
- Ensemble underperforms GA (agreement gating not helping — re-think)

### Effort: ~2 hours

- 60 min — backtest harness
- 60 min — run all four, produce comparison report

---

## Stage 5 — Cross-Sectional Features (~1 day, BIG UPSIDE LEVER)

### Why this matters

The 40-symbol universe is currently underexploited. Features are computed 
**per-symbol in absolute terms** (this stock's RSI, this stock's momentum).

Real quant strategies use **cross-sectional** features: where does this stock
rank vs all others in the universe RIGHT NOW? Rank-based features:
- Are inherently market-neutral (survive regime shifts)
- Capture relative value (strongest in its sector, weakest vs peers)
- Work with momentum-factor literature (Barra / AQR style)

### Implementation

Add these features to `features_df` in `market_data.py`:

```python
# At each timestamp, rank symbols by these:
features["rank_20d_return"]  = ret_20d.groupby(level="timestamp").rank(pct=True)
features["rank_volume_ratio"] = (vol / vol.rolling(20).mean()).groupby(level="timestamp").rank(pct=True)
features["zscore_rsi"]        = ((rsi - rsi.mean()) / rsi.std())  # already normalized
features["rank_momentum_3m"]  = ret_60d.groupby(level="timestamp").rank(pct=True)
```

Observation dimension grows from 247 → ~327 (80 new features × 40 symbols + 
new portfolio scalars).

### Cost

- **Must retrain BC (8k demonstrations are now stale-obs)**
- **Must retrain PPO from fresh BC init**
- Time: 1 day coding + 1 overnight retrain

### Expected gain

Zhang/Zohren/Roberts 2020 and AlphaPortfolio 2021 report 10-25% Sharpe
improvement on comparable setups.

---

## Stage 6 — Alpaca Paper Trading (ongoing, THE REAL TEST)

### Why this is the only real validator

Your simulator is the best it's going to get without real market data. The
only way to know if it's lying to you is to compare simulated fills against
real fills.

### Setup

```bash
pip install alpaca-py
```

Create Alpaca paper account (free at alpaca.markets).

### Implementation

New file: `agents/alpaca_live_broker.py`

Implements the same interface as `ExecutionAgent.simulate_execution` but sends
real orders to Alpaca's paper API and returns real fills.

Wire a new "live" mode in the teacher: generates signals via your trained
ensemble, sends orders via Alpaca, logs real slippage vs predicted slippage.

### What to track

- Daily P&L (real fills vs sim fills on same signals)
- Slippage distribution: is real worse than sim? By how much?
- Fill rejection rate (real brokers reject during halts / wide spreads)
- Commission reality vs our CombinedFeeModel prediction

### Go/no-go for real money

After 2-4 weeks of Alpaca paper:

- **Positive Sharpe on real-market paper trading** → consider tiny real money ($500-1000)
- **Break-even** → working system but no edge. Don't risk real money.
- **Negative real-Sharpe but positive sim-Sharpe** → simulator still lies. Investigate the gap.

Sim-to-real gaps are the #1 failure mode of retail quant. Fixing them is
essential work, not optional.

---

## Deferred / Advanced (weeks-months away)

These are valuable but lower ROI than the above:

### KL-regularized PPO fine-tuning
Add `λ × KL(π || π_BC)` to PPO loss. Prevents drift from BC prior. Effort: 1 day.
Revisit after Stage 5.

### Multi-seed PPO ensemble
Train 3-5 PPO seeds with slight hyperparam jitter. Variance-gated position sizing
at inference. Effort: 3-5 days of server training. After Stage 5.

### RecurrentPPO (sb3-contrib)
LSTM policy for temporal patterns. Effort: 1 day code + retrain. After 5+6.

### Walk-forward validation
Train on rolling windows, validate on next window. The gold-standard validation
for quant systems. Effort: 2-3 days. Essential before real money.

### Reward engineering v2
Log-return reward with turnover penalty, differential Sharpe. Only attempt if
architectural changes (stages 5-6) have plateaued. Easy to break training.

### Portfolio-level constraints
Sector caps, beta targeting, correlation penalties. Currently RiskManagementAgent
only does per-trade risk. Add portfolio-level optimization. Effort: 3-5 days.

---

## Key Principles (do NOT break)

1. **Never modify the simulator without regenerating BC demos + re-fine-tuning.**
   Changes to observation space, action space, or reward invalidate the policy.

2. **Always test fixes locally before deploying to server.**
   We had a scaler-shape bug today that would have crashed the first server
   training step — caught by local testing in 30 seconds.

3. **Never change multiple PPO hyperparameters at once when resuming from a
   checkpoint.** We learned this the hard way — 5-hyperparameter shock caused
   catastrophic forgetting from -0.309 to -0.95 in 400k steps.

4. **Treat reward plateaus as information, not problems.** -0.15 in a realistic
   sim is more valuable than +0.2 in an unrealistic sim.

5. **Ensemble first, tune second.** Published research: ensembles of mediocre
   models beat single strong models in quant trading consistently.

6. **The simulator is the most important piece.** Any edge the PPO finds must
   survive Alpaca paper trading. Most don't. Don't skip Stage 6.

---

## What to NOT do (expensive distractions)

- **Don't switch to SAC/TD3 unless PPO plateaus badly below -0.3.** SB3 migration
  is a full weekend project and rarely moves the needle vs good hyperparam tuning.

- **Don't implement GRPO.** Wrong domain fit (LLM reasoning, not continuous
  control), no financial RL precedent, 20-40 hours of custom implementation.

- **Don't add GPU.** 256×256 MLP runs fine on CPU. Env simulation is the
  bottleneck, not gradient compute. Tested and verified.

- **Don't touch the reward function without a backtest-compare harness.**
  Reward engineering is the #1 footgun in RL trading.

- **Don't deploy to real money until Alpaca paper trading shows positive
  Sharpe for 2+ weeks.** No exceptions.

---

## Current Status (2026-04-15)

- [x] Stage 1: Critical bug fixes (portfolio zero-qty, risk HWM, scaler race, etc.)
- [x] Stage 2: Execution realism (Almgren-Chriss, asymmetric slippage, OHLC clip, fees)
- [ ] Stage 3: Agreement gating ensemble — **TOMORROW**
- [ ] Stage 4: Backtest validation
- [ ] Stage 5: Cross-sectional features
- [ ] Stage 6: Alpaca paper trading

## References

- Jump-Start RL: Uchendu et al. 2023, https://arxiv.org/abs/2204.02372
- DAPG (BC+PPO): Rajeswaran et al. 2018, https://arxiv.org/abs/1709.10087
- FinRL benchmarks: Liu et al. 2022, https://github.com/AI4Finance-Foundation/FinRL
- Almgren-Chriss impact: https://www.smallake.kr/wp-content/uploads/2016/03/optliq.pdf
- AlphaPortfolio (attention + equity): Ye et al. 2021, SSRN 3554486
- Deep Learning for Portfolio Optimization: Zhang, Zohren, Roberts 2020, https://arxiv.org/abs/2005.13665
