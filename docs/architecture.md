# System Architecture

## Full Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         PAPER TRADING ENGINE                            │
│                                                                         │
│  ┌──────────────────┐                                                   │
│  │  MarketDataAgent │  ← reads CSV/Parquet or generates GBM prices      │
│  │                  │                                                   │
│  │  - HistoricalBackend                                                 │
│  │  - SimulatedLiveBackend                                              │
│  │  - IndicatorEngine                                                   │
│  └────────┬─────────┘                                                   │
│           │ (ts, prices_df, features_df)                                │
│           ▼                                                             │
│  ┌──────────────────┐                                                   │
│  │   SignalAgent    │  ← pluggable strategies, confidence-weighted      │
│  │                  │    blend when multiple strategies are used        │
│  │  - SMACrossover  │                                                   │
│  │  - (more later)  │                                                   │
│  └────────┬─────────┘                                                   │
│           │ signals_df  (symbol, signal, confidence)                    │
│           ▼                                                             │
│  ┌──────────────────┐                                                   │
│  │    RiskAgent     │  ← position sizing, drawdown guard, limits        │
│  │                  │    REJECTS signals that breach rules              │
│  └────────┬─────────┘                                                   │
│           │ [OrderEvent, ...]                                           │
│           ▼                                                             │
│  ┌──────────────────┐                                                   │
│  │   BrokerAgent    │  ← slippage, commission, partial fills            │
│  └────────┬─────────┘                                                   │
│           │ FillEvent                                                   │
│           ▼                                                             │
│  ┌──────────────────┐                                                   │
│  │  PortfolioAgent  │  ← positions, cash, realised/unrealised P&L       │
│  └────────┬─────────┘                                                   │
│           │ PortfolioState                                              │
│           ▼                                                             │
│  ┌──────────────────┐                                                   │
│  │ PerformanceAgent │  ← Sharpe, drawdown, win rate, equity curve       │
│  └──────────────────┘                                                   │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Event Types & Flow

```
MarketDataAgent
    └─▶ (ts, prices_df, features_df)  ──▶  SignalAgent
                                                └─▶ signals_df  ──▶  RiskAgent
                                                                          └─▶ [OrderEvent]  ──▶  BrokerAgent
                                                                                                      └─▶ FillEvent  ──▶  PortfolioAgent
                                                                                                                               └─▶ PortfolioState  ──▶  PerformanceAgent
```

---

## DataFrame Shapes at Each Step

### prices_df  (from MarketDataAgent)
```
            open    high     low   close     volume
symbol
AAPL      182.50  183.20  181.90  182.80  52000000.0
MSFT      375.10  376.50  374.20  375.90  28000000.0
GOOGL     140.30  141.00  139.80  140.70  19000000.0
...
```

### features_df  (from MarketDataAgent)
```
          close    rsi    macd  macd_signal  sma_short  sma_long    atr  volatility
symbol
AAPL     182.80  58.30   1.24         0.87     181.20    178.50   2.10       0.012
MSFT     375.90  62.10   2.87         1.94     373.40    369.80   3.80       0.011
GOOGL    140.70  44.20  -0.43        -0.21     141.80    143.20   1.90       0.013
...
```

### signals_df  (from SignalAgent)
```
        signal  confidence
symbol
AAPL         1        0.72
MSFT         1        0.61
GOOGL       -1        0.38
...
```

---

## Engine Loop Pseudocode

```
load all agents
data_agent.load()            # precomputes all indicators upfront

while data_agent.has_next():
    ts, prices, features = data_agent.next_step()

    signals = signal_agent.generate_signals(ts, features, portfolio.get_state())

    orders  = risk_agent.process_signals(ts, signals, portfolio.get_state(), prices)

    for order in orders:
        fill = broker_agent.execute(order, prices.loc[order.symbol])
        if fill:
            portfolio_agent.on_fill(fill)

    portfolio_agent.on_market(ts, prices)    # re-price all open positions
    performance_agent.record(portfolio_agent.get_state())

print(performance_agent.report())
```

---

## Key Design Principles

### 1. Vectorized computation
All indicator calculations and signal generation operate on full DataFrames
(time × symbols or symbol × features). No `for symbol in universe` loops
exist in the hot path. This allows the engine to handle 500+ symbols with
the same speed as 10 symbols.

### 2. Two backends, one interface
Both `HistoricalBackend` and `SimulatedLiveBackend` satisfy the same
`_DataBackend` abstract class. Swapping them requires changing one line
in `main.py`. The rest of the system is unaware of the data source.

### 3. Indicators precomputed upfront
In historical mode, all RSI/MACD/SMA/ATR values for the full history are
computed before the main loop starts. At each bar, `next_step()` simply
slices one row — O(1) per bar regardless of indicator complexity.

### 4. RiskAgent is mandatory
The signal pipeline is:  Signal → Risk → Broker
No OrderEvent is created directly from a SignalEvent.
The RiskAgent is the only place position sizing and exposure logic lives.

### 5. PortfolioAgent is the single source of truth
All agents that need to know current portfolio state call
`portfolio_agent.get_state()`. No agent caches portfolio data locally.

---

## Phase 2 Extensions

```
SignalAgent
    └─▶ LearningAgent (ML model replaces or augments strategy)

Engine
    └─▶ ConfigAgent (outer optimisation loop, runs N backtests)
```
