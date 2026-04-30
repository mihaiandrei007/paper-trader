# STATUS: PENDING (Session 6)
# Main simulation loop — orchestrates all agents, one bar at a time.
# Contains NO trading logic; only sequencing.

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agents.market_data  import MarketDataAgent
    from agents.signal_agent import SignalAgent
    from agents.risk         import RiskAgent
    from agents.broker       import BrokerAgent
    from agents.portfolio    import PortfolioAgent
    from agents.performance  import PerformanceAgent


class Engine:
    """
    Advances the simulation one bar at a time.

    Step sequence per bar:
    1. data_agent.next_step()            → ts, prices_df, features_df
    2. signal_agent.generate_signals()   → signals_df
    3. risk_agent.process_signals()      → [OrderEvent, ...]
    4. for each order:
           broker_agent.execute()        → FillEvent
           portfolio_agent.on_fill()
    5. portfolio_agent.on_market()       → re-price all positions
    6. performance_agent.record()        → log snapshot
    """

    def __init__(
        self,
        data_agent:        "MarketDataAgent",
        signal_agent:      "SignalAgent",
        risk_agent:        "RiskAgent",
        broker_agent:      "BrokerAgent",
        portfolio_agent:   "PortfolioAgent",
        performance_agent: "PerformanceAgent",
    ) -> None:
        # TODO (Session 6): implement
        raise NotImplementedError

    def run(self) -> dict:
        """
        Run the full simulation to completion.
        Returns the performance report dict.
        """
        # TODO (Session 6): implement
        raise NotImplementedError

    def _step(self) -> None:
        """Execute one bar. Called by run() in a while loop."""
        # TODO (Session 6): implement
        raise NotImplementedError
