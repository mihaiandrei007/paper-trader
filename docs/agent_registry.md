# Agent Registry

Every agent in the system — role, interface, inputs, outputs, dependencies, status.
Update this file whenever an agent is implemented or its interface changes.

---

## Status Legend

| Badge       | Meaning                                      |
|-------------|----------------------------------------------|
| DESIGNED    | Interface defined, implementation pending    |
| IN PROGRESS | Being implemented in current session         |
| COMPLETE    | Implemented, tested, ready to use            |
| PENDING     | Not yet started                              |
| PHASE 2     | Planned for a future phase                   |

---

---

## 1. MarketDataAgent

**File:** `agents/market_data.py`
**Status:** DESIGNED (Session 2)

### Role
The clock of the simulation. Feeds price data and precomputed technical
indicators into the system one bar at a time. Supports two interchangeable
backends: historical files (CSV/Parquet) or synthetic GBM live simulation.

### Interface

```python
agent = MarketDataAgent(backend, indicator_engine)
agent.load()                          # load data + precompute all indicators
agent.get_universe() -> list[str]     # list of all tradeable symbols
agent.has_next()     -> bool          # False when simulation is finished
agent.next_step()    -> (timestamp, prices_df, features_df)
```

### Outputs per step

| Output        | Type      | Shape / Description                                    |
|---------------|-----------|--------------------------------------------------------|
| `timestamp`   | Timestamp | Current bar time                                       |
| `prices_df`   | DataFrame | index=symbol, cols=[open,high,low,close,volume]        |
| `features_df` | DataFrame | index=symbol, cols=[close,rsi,macd,sma_short,sma_long,atr,volatility] |

### Backends

| Backend                 | Use case                              |
|-------------------------|---------------------------------------|
| `HistoricalBackend`     | Backtesting on real CSV/Parquet data  |
| `SimulatedLiveBackend`  | Integration tests, no real data needed|

### Indicators precomputed (all vectorized across all symbols)

| Indicator    | Description                          | Default params         |
|--------------|--------------------------------------|------------------------|
| `rsi`        | Relative Strength Index              | period=14              |
| `macd`       | MACD line (fast EMA − slow EMA)      | 12, 26                 |
| `macd_signal`| Signal line (EMA of MACD)            | 9                      |
| `sma_short`  | Short simple moving average          | period=20              |
| `sma_long`   | Long simple moving average           | period=50              |
| `atr`        | Average True Range                   | period=14              |
| `volatility` | Rolling std dev of daily returns     | window=20              |

### Dependencies
- No other agents
- Reads from: `data/` directory or generates synthetic data

---

---

## 2. SignalAgent

**File:** `agents/signal_agent.py`
**Status:** DESIGNED (Session 2)

### Role
Receives a snapshot of all features at time t and decides which symbols
to go long, short, or flat. Supports multiple pluggable strategies whose
signals are blended via confidence-weighted voting.

### Interface

```python
agent = SignalAgent(SMACrossoverStrategy())
agent.generate_signals(t, features_df, portfolio_state) -> signals_df
```

### Inputs

| Input             | Type      | Description                              |
|-------------------|-----------|------------------------------------------|
| `t`               | Timestamp | Current bar timestamp                    |
| `features_df`     | DataFrame | index=symbol, cols=features (from MDA)   |
| `portfolio_state` | object    | Current portfolio (used by some strategies to avoid doubling up) |

### Output

| Output       | Type      | Shape / Description                        |
|--------------|-----------|--------------------------------------------|
| `signals_df` | DataFrame | index=symbol, cols=[signal, confidence]    |

Signal values: `-1` (short), `0` (flat/hold), `1` (long)
Confidence: `float` in `[0.0, 1.0]`

### Concrete strategies included

| Strategy              | Logic                                                              |
|-----------------------|--------------------------------------------------------------------|
| `SMACrossoverStrategy`| Long if sma_short > sma_long AND rsi < 70; Short if sma_short < sma_long AND rsi > 30 |

### Multi-strategy blending
When multiple strategies are passed, signals are merged:
```
weighted_signal = Σ(signal_i × confidence_i) / Σ(confidence_i)
final_signal    = sign(weighted_signal) if |weighted_signal| > 0.1
```

### Dependencies
- Consumes output of: **MarketDataAgent** (`features_df`)
- Does NOT consume events — called directly by the Engine

---

---

## 3. RiskAgent

**File:** `agents/risk.py`
**Status:** PENDING (Session 3)

### Role
The gatekeeper between signals and the broker. Converts raw signals into
sized orders, enforces per-symbol exposure limits, guards against
drawdown breaches, and rejects orders that violate risk rules.
No order reaches the broker without passing through here.

### Interface

```python
agent = RiskAgent(settings)
agent.process_signals(t, signals_df, portfolio_state, prices_df) -> list[OrderEvent]
```

### Inputs

| Input             | Type      | Description                             |
|-------------------|-----------|-----------------------------------------|
| `t`               | Timestamp | Current bar timestamp                   |
| `signals_df`      | DataFrame | Output of SignalAgent                   |
| `portfolio_state` | object    | Current cash, positions, total value    |
| `prices_df`       | DataFrame | Current prices (for sizing calculation) |

### Output
List of `OrderEvent` dataclasses, one per approved trade.

### Rules to implement (Session 3)

| Rule                  | Description                                               |
|-----------------------|-----------------------------------------------------------|
| Position sizing       | Fixed-fraction or Kelly criterion per signal confidence   |
| Max position size     | No single position > X% of portfolio                     |
| Max total exposure    | Sum of all position values ≤ Y% of portfolio              |
| Drawdown guard        | Halt new longs if portfolio is in >Z% drawdown            |
| Duplicate prevention  | Do not re-enter a position already held at full size      |
| Short filter          | Optionally disable shorting (long-only mode)              |

### Dependencies
- Consumes: **SignalAgent** output, **PortfolioAgent** state
- Reads from: `config/settings.py`

---

---

## 4. BrokerAgent

**File:** `agents/broker.py`
**Status:** PENDING (Session 4)

### Role
Simulates realistic order execution. Receives `OrderEvent`s and returns
`FillEvent`s with adjusted prices (slippage) and deducted costs (commission).
Handles partial fills when volume is insufficient.

### Interface

```python
agent = BrokerAgent(settings)
agent.execute(order_event, current_bar) -> FillEvent | None
```

### Inputs

| Input         | Type        | Description                              |
|---------------|-------------|------------------------------------------|
| `order_event` | OrderEvent  | Validated order from RiskAgent           |
| `current_bar` | Series      | OHLCV row for the symbol being traded    |

### Output
`FillEvent` (or `None` if order cannot be filled — e.g. zero volume)

### Models to implement (Session 4)

| Model                      | Description                                          |
|----------------------------|------------------------------------------------------|
| Fixed slippage             | Price ± fixed_bps basis points                       |
| Volume-proportional slippage | Larger orders move price more (market impact)       |
| Fixed commission           | Flat fee per trade (e.g. €1.00)                      |
| Percentage commission      | % of trade value (e.g. 0.10%)                        |
| Partial fills              | If order qty > available volume, fill what's possible|

### Dependencies
- Consumes: **RiskAgent** output (`OrderEvent`)
- Reads from: `config/settings.py`

---

---

## 5. PortfolioAgent

**File:** `agents/portfolio.py`
**Status:** PENDING (Session 5)

### Role
The source of truth for the current portfolio state. Updates positions
on every `FillEvent`. Re-prices open positions on every `MarketEvent`.
Tracks cash, realised P&L, and unrealised P&L at all times.

### Interface

```python
agent = PortfolioAgent(initial_cash)
agent.on_fill(fill_event)                    # update positions
agent.on_market(timestamp, prices_df)        # re-price all positions
agent.get_state() -> PortfolioState          # current snapshot
```

### Output: PortfolioState fields

| Field            | Type  | Description                              |
|------------------|-------|------------------------------------------|
| `timestamp`      | Timestamp | Current bar time                     |
| `cash`           | float | Available cash (EUR)                     |
| `positions`      | dict  | symbol → Position dataclass              |
| `realised_pnl`   | float | Cumulative locked-in profit/loss         |
| `unrealised_pnl` | float | Mark-to-market open position P&L         |
| `total_value`    | float | cash + sum of all position market values |

### Position fields

| Field           | Type  | Description                              |
|-----------------|-------|------------------------------------------|
| `symbol`        | str   | Ticker                                   |
| `quantity`      | float | Positive = long, negative = short        |
| `avg_cost`      | float | Average cost basis per share             |
| `current_price` | float | Latest market price                      |
| `market_value`  | float | quantity × current_price                 |
| `unrealised_pnl`| float | quantity × (current_price − avg_cost)    |

### Dependencies
- Consumes: **BrokerAgent** output (`FillEvent`)
- Consumes: **MarketDataAgent** output (for re-pricing)

---

---

## 6. PerformanceAgent

**File:** `agents/performance.py`
**Status:** PENDING (Session 7)

### Role
Collects a `PortfolioState` snapshot at the end of every bar and computes
end-of-run statistics. Does not affect simulation logic — read-only observer.

### Interface

```python
agent = PerformanceAgent()
agent.record(portfolio_state)          # call once per bar
agent.report() -> dict                 # call at end of simulation
agent.equity_curve() -> pd.Series      # total_value over time
```

### Metrics to implement (Session 7)

| Metric              | Description                                    |
|---------------------|------------------------------------------------|
| Total return        | (final − initial) / initial                    |
| Annualised return   | CAGR                                           |
| Sharpe ratio        | (mean daily ret − rf) / std daily ret × √252   |
| Sortino ratio       | Uses downside deviation only                   |
| Max drawdown        | Largest peak-to-trough decline                 |
| Calmar ratio        | Annualised return / max drawdown               |
| Win rate            | % of closed trades with positive P&L           |
| Avg win / avg loss  | Expectancy                                     |
| Total trades        | Count of fills                                 |

### Dependencies
- Consumes: **PortfolioAgent** state snapshots
- No output to other agents

---

---

## 7. Engine (not an agent — the orchestrator)

**File:** `core/engine.py`
**Status:** PENDING (Session 6)

### Role
The main loop. Advances the simulation one bar at a time, calls each
agent in the correct order, drains the event queue between steps.
Does not contain any trading logic.

### Step sequence (per bar)

```
1. data_agent.next_step()           → ts, prices_df, features_df
2. signal_agent.generate_signals()  → signals_df
3. risk_agent.process_signals()     → [OrderEvent, ...]
4. for each order:
       broker_agent.execute()       → FillEvent
       portfolio_agent.on_fill()    → (updates state)
5. portfolio_agent.on_market()      → re-price all positions
6. performance_agent.record()       → log snapshot
```

### Dependencies
- Owns and calls: all agents
- Reads from: `config/settings.py`

---

---

## Phase 2 Agents

### LearningAgent
**File:** `agents/learning_agent.py`
**Status:** COMPLETE (Session 6)

Offline RL / parameter-search agent. Records state→action→reward transitions
during a backtest, then uses `train_offline()` to identify the best config
parameters and `propose_new_config()` to suggest improvements for the next run.

#### Interface

```python
agent = LearningAgent(symbols, feature_cols)
# During backtest loop:
state  = LearningAgent.encode_state(features_df, portfolio_state, symbols)
action = LearningAgent.encode_action(signals_df, symbols)
reward = LearningAgent.compute_reward(before_state, after_state)
agent.record_step(state, action, reward, next_state, params=active_params)
# After backtest:
best     = agent.train_offline(TrainingConfig(param_grid=[...]))
next_cfg = agent.propose_new_config(current_config, performance_stats)
```

#### Key components

| Component              | Description                                              |
|------------------------|----------------------------------------------------------|
| `ReplayBuffer`         | Fixed-capacity FIFO deque of `Transition` objects        |
| `TrainingConfig`       | param_grid, param_keys, discount, n_random, seed         |
| `encode_state()`       | Flattens (symbols × features) + 3 portfolio scalars      |
| `encode_action()`      | Signal vector aligned to symbols list                    |
| `compute_reward()`     | step_return − risk_penalty × max(0, loss − threshold)    |
| `train_offline()`      | Scores grid, random-searches around best, returns winner |
| `propose_new_config()` | Heuristics + buffer gradient nudge + monotone constraint |

### ConfigAgent
**File:** `agents/config_agent.py` (not created yet)
**Status:** PENDING

Manages parameter sweeps and grid/random search across strategy and risk
settings. Runs multiple backtest instances and reports optimal configuration.
Wraps the Engine in an outer optimisation loop.
