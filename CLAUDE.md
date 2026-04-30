# CLAUDE.md — Paper Trading Simulation System

This file is the single source of truth for Claude across all sessions.
Read it fully before writing any code.

---

## Project Overview

A modular, event-driven paper trading and backtesting engine in Python.
Designed to simulate realistic trading across ~500 symbols using
vectorized operations (pandas/numpy). No live brokerage connections —
simulation only.

**Primary goals:**
- Backtest trading strategies on historical data
- Simulate live trading with realistic slippage/commission
- Support pluggable strategies without touching engine code
- Be fast enough to run 500-symbol universes without per-symbol loops

---

## Architecture — One Backtest Step

```
DataFeed → MarketEvent → SignalAgent → SignalEvent → RiskAgent → OrderEvent → BrokerAgent → FillEvent → PortfolioAgent → PortfolioState → PerformanceAgent
                                                                                                  ↑
                                                                                       Central Event Queue (FIFO)
```

All agents communicate exclusively through the event queue.
No agent holds a reference to another agent.

---

## Project Structure

```
paper-trader/
├── CLAUDE.md                  ← YOU ARE HERE
├── README.md
├── requirements.txt
├── .gitignore
├── main.py                    ← wires everything, runs the loop
│
├── core/
│   ├── events.py              ← all dataclasses (MarketEvent, OrderEvent, etc.)
│   ├── event_queue.py         ← FIFO queue wrapper
│   └── engine.py              ← main loop: drain queue each step
│
├── agents/
│   ├── base.py                ← abstract BaseAgent
│   ├── market_data.py         ← STATUS: COMPLETE  (Session 2)
│   ├── signal_agent.py        ← STATUS: COMPLETE  (Session 2)
│   ├── risk.py                ← STATUS: PENDING  (Session 3)
│   ├── broker.py              ← STATUS: PENDING  (Session 4)
│   ├── portfolio.py           ← STATUS: PENDING  (Session 5)
│   └── performance.py         ← STATUS: PENDING  (Session 6)
│
├── config/
│   └── settings.py            ← capital, commission, slippage, risk limits
│
├── data/
│   └── (CSV / Parquet price files go here)
│
├── docs/
│   ├── agent_registry.md      ← every agent: role, interface, dependencies
│   └── architecture.md        ← full data flow diagram + design decisions
│
└── tests/
    └── (one test file per agent)
```

---

## Session Progress Tracker

| Session | Goal                                  | Status     |
|---------|---------------------------------------|------------|
| 1       | Architecture, events, folder layout   | COMPLETE   |
| 2       | MarketDataAgent + SignalAgent design  | COMPLETE   |
| 3       | RiskAgent full implementation         | COMPLETE   |
| 4       | PortfolioAgent + MetricsAgent         | COMPLETE   |
| 5       | OrchestratorAgent + LoggingAgent      | COMPLETE   |
| 6       | Engine loop + main.py + wiring        | COMPLETE   |
| Phase 2 | LearningAgent (ML signals)            | FUTURE     |
| Phase 2 | ConfigAgent (parameter sweep)         | FUTURE     |

---

## Core Event Types (already defined in core/events.py)

```
MarketEvent    — new OHLCV bar arrived for all symbols
SignalEvent    — strategy wants to enter/exit a position
OrderEvent     — validated order ready for the broker
FillEvent      — broker confirms execution
PortfolioState — current snapshot: cash, positions, P&L
Position       — per-symbol: quantity, avg_cost, current_price
```

All events have: type (EventType enum), timestamp (datetime).

---

## Data Conventions

- **Prices**: always in EUR (this is a European retail simulator)
- **Returns**: always decimal (0.08 = 8%), never percentage strings
- **DataFrames**: index = timestamp or symbol (stated per function)
- **Wide format**: time as index, symbols as columns — for indicator computation
- **Long format**: symbol as index, features as columns — for signal generation
- **Signal values**: -1 (short), 0 (flat/hold), 1 (long)
- **Confidence**: float in [0.0, 1.0] — used by RiskAgent for position sizing

---

## Key Design Decisions

1. **Vectorized everywhere** — no `for symbol in universe` loops in hot path.
   Use pandas/numpy broadcasting across all symbols at once.

2. **Two backends, one interface** — `HistoricalBackend` (CSV/Parquet) and
   `SimulatedLiveBackend` (GBM) both satisfy `_DataBackend` ABC.
   Swap backends without changing any other agent.

3. **Indicators precomputed upfront** — In historical mode, all RSI/MACD/SMA/ATR
   values are computed for the full history before the loop starts.
   `next_step()` just slices the current row — O(1) per bar.

4. **Confidence-weighted signal blending** — `SignalAgent` supports multiple
   strategies. Their outputs are merged via weighted vote
   (Σ signal×confidence / Σ confidence).

5. **Event queue is the only coupling** — agents never import each other.
   Adding a new agent = subscribe to events, publish events. Nothing else.

6. **RiskAgent is the gatekeeper** — no order reaches the broker without
   passing position sizing, drawdown guard, and exposure checks.

---

## Coding Rules (enforce in every session)

- Real, working Python — no pseudocode or stubs with `pass`
- Type hints on every function signature
- Short inline comments explaining *why*, not *what*
- One class per file (exceptions allowed for small helpers in same file)
- No per-symbol Python loops — always vectorize with pandas/numpy
- Each agent in its own `.py` file, importable standalone
- Tests go in `tests/test_{agent_name}.py`

---

## Dependencies (requirements.txt)

```
pandas>=2.0
numpy>=1.26
pyarrow>=14.0        # Parquet support
pytest>=7.0
```

Optional (Phase 2):
```
scikit-learn         # LearningAgent
optuna               # ConfigAgent hyperparameter search
matplotlib           # PerformanceAgent charts
```

---

## What NOT to do

- Do not use `yfinance` or any live data API — offline/simulation only
- Do not implement GUI — CLI output only for now
- Do not add async/await — synchronous event loop is intentional
- Do not add database — CSV/Parquet files are the data store
- Do not skip the RiskAgent — every order must be validated before fill

---

## How to Start a New Session

1. Tell Claude: "Session N: [goal]"
2. Claude reads CLAUDE.md + docs/agent_registry.md first
3. Claude updates the Session Progress Tracker after completing work
4. Claude updates agent STATUS in docs/agent_registry.md
