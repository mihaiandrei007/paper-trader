# Paper Trading Simulation System

Event-driven backtesting and paper trading engine for ~500 symbols.
Built session by session — see `CLAUDE.md` for full architecture and progress.

## Project Status

| Agent            | File                        | Status      |
|------------------|-----------------------------|-------------|
| MarketDataAgent  | agents/market_data.py       | DESIGNED    |
| SignalAgent      | agents/signal_agent.py      | DESIGNED    |
| RiskAgent        | agents/risk.py              | PENDING     |
| BrokerAgent      | agents/broker.py            | PENDING     |
| PortfolioAgent   | agents/portfolio.py         | PENDING     |
| PerformanceAgent | agents/performance.py       | PENDING     |
| Engine           | core/engine.py              | PENDING     |

## Quickstart (once all sessions complete)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Add price data to data/ (CSV or Parquet)
#    Or use SimulatedLiveBackend for synthetic data

# 3. Run
python main.py
```

## Architecture

```
MarketDataAgent → SignalAgent → RiskAgent → BrokerAgent → PortfolioAgent → PerformanceAgent
```

Full diagram: [docs/architecture.md](docs/architecture.md)
Agent details: [docs/agent_registry.md](docs/agent_registry.md)

## Session Roadmap

| Session | Goal                          |
|---------|-------------------------------|
| 1       | Architecture + event types    |
| 2       | MarketDataAgent + SignalAgent |
| 3       | RiskAgent                     |
| 4       | BrokerAgent                   |
| 5       | PortfolioAgent                |
| 6       | Engine + main.py wiring       |
| 7       | PerformanceAgent + metrics    |
