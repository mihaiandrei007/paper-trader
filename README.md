# Paper Trader

Event-driven backtesting, paper-trading and RL research engine for equity
universes of up to ~500 symbols. Pure Python, vectorized with pandas/numpy —
no per-symbol loops in the hot path.

> Research and simulation only. No live brokerage connections, no order
> routing, and nothing in this repository is financial advice.

## Why this engine is different

Most hobby backtesters quietly lie: same-bar fills, zero slippage, zero fees.
This project treats **execution realism** as the core feature:

- **No lookahead bias** — signals are generated on bar *t*, orders fill at the
  **open of bar *t+1***, equity is marked at *t+1*'s close.
- **Almgren-Chriss square-root market impact** (the academic TCA standard),
  plus **asymmetric slippage** — buying into a rising bar costs more than
  selling into it.
- Fill prices are **clipped to the bar's [low, high]** — impossible fills are
  impossible.
- **Volume-participation caps** produce partial fills on illiquid bars.
- **IB-style fee models** — per-share + minimum ticket + percentage cap.

## Architecture

```
MarketDataAgent ─► SignalAgent ─► RiskManagementAgent ─► ExecutionAgent ─► PortfolioAgent ─► MetricsAgent
 (4 backends)     (12 strategies)  (sizing + hard gates)  (slippage/fees)   (P&L accounting)   (Sharpe, DD…)
```

The per-bar loop lives in [`agents/orchestrator.py`](agents/orchestrator.py).
Backtest and live-paper modes share the identical step sequence — only the
loop-termination condition differs.

**Layers on top of the classic pipeline:**

| Layer | What it does | Where |
|---|---|---|
| Strategy ensemble | 12 pluggable strategies (trend, mean-reversion, breakout, divergence, cross-sectional momentum…) blended by confidence-weighted voting | `agents/signal_agent.py`, `agents/cross_sectional_strategies.py` |
| Risk gate | ATR position sizing, per-symbol & gross exposure caps, drawdown halt with HWM cooldown, liquidity filters | `agents/risk.py` |
| GA evolution | Strategy-parameter evolution across 14 synthetic scenario types (bull, crash, pump & dump, crisis…) + real data; 78k+ episodes logged | `agents/teacher_agent.py`, `agents/config_evolution.py` |
| Reinforcement learning | Behavior Cloning → PPO fine-tuning (Stable-Baselines3), parallel envs, `target_kl` circuit-breaker against catastrophic forgetting | `agents/trading_env.py`, `agents/sb3_agent.py`, `scripts/bc_pipeline.py` |
| Ensemble | Agreement-gating: trade only when PPO and the classical ensemble agree on direction | `agents/ensemble_agent.py` |
| Dashboard | Flask SSE web UI — live equity curve, fills, training control, command console | `web/app.py` |

## Quickstart

```bash
pip install -r requirements.txt

# CLI backtest on synthetic GBM data (no data files needed)
python main.py

# Web dashboard (binds to 127.0.0.1 — local only)
python web/app.py
```

### Remote / server deployment

The dashboard can start and stop training runs, so it refuses to be exposed
without authentication:

```bash
# Required to bind on 0.0.0.0 — pick a long random secret
DASHBOARD_TOKEN=<secret> python web/app.py
# then open http://<server>:5000/?token=<secret>
```

Without `DASHBOARD_TOKEN` the server only listens on `127.0.0.1`.

### Real data

```bash
# Download & cache the default 40-symbol universe (daily + hourly)
python scripts/download_universe.py
```

Backends: synthetic GBM, per-symbol CSV/Parquet directories, Yahoo Finance
daily and hourly (cached under `data/yfinance*/`).

## Validation tooling

- `scripts/backtest_compare.py` — buy & hold vs GA vs PPO vs ensemble on
  held-out real data, identical realistic execution for all four.
- `scripts/walk_forward_ga.py` — walk-forward evaluation across six
  non-overlapping windows of 2020–2026 with an explicit **kill criterion**
  (OOS Sharpe > 0 on ≥ 2/3 windows, or pivot away from signal-based trading).
- Fixed benchmark suite with frozen seeds for regression-testing the learner.

## Tests

```bash
python -m pytest tests/
```

Covers broker execution (slippage models, fees, partial fills, OHLC clipping),
portfolio accounting (all eight position transitions, pro-rata commission on
flips) and the risk gates (sizing, caps, drawdown halt, exit-before-entry
ordering).

## Project structure

```
agents/          one agent per file — market data, signals, risk, broker,
                 portfolio, metrics, orchestrator, teacher (GA), RL env + PPO,
                 ensemble, regime detector, analytics
core/events.py   shared dataclasses (orders, fills, positions, state)
config/          Settings dataclass + risk_config.yaml
scripts/         download, BC pipeline, backtest comparison, walk-forward,
                 diagnostics, ROADMAP.md
web/             Flask SSE dashboard
tests/           pytest suites
data/            price caches, training artifacts (gitignored)
```

## Status

Working today: CLI backtests, dashboard, GA evolution, BC→PPO training,
agreement-gating ensemble. In progress (see
[`scripts/ROADMAP.md`](scripts/ROADMAP.md)): held-out backtest validation,
cross-sectional features, Alpaca paper-trading bridge — the sim-to-real test
that decides whether any of this has an edge.
