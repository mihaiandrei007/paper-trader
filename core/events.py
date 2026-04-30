# STATUS: COMPLETE (Session 1)
# Shared event dataclasses — no logic, just data shapes.
# All agents communicate exclusively through these types.

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class EventType(Enum):
    MARKET = "MARKET"
    SIGNAL = "SIGNAL"
    ORDER  = "ORDER"
    FILL   = "FILL"


class Direction(Enum):
    LONG  = "LONG"
    SHORT = "SHORT"


class OrderType(Enum):
    MARKET = "MARKET"
    LIMIT  = "LIMIT"


@dataclass
class MarketEvent:
    """A new OHLCV bar has arrived for a symbol."""
    type:      EventType = EventType.MARKET
    timestamp: datetime  = field(default_factory=datetime.utcnow)
    symbol:    str       = ""
    open:      float     = 0.0
    high:      float     = 0.0
    low:       float     = 0.0
    close:     float     = 0.0
    volume:    float     = 0.0


@dataclass
class SignalEvent:
    """Strategy wants to go LONG or SHORT on a symbol."""
    type:      EventType = EventType.SIGNAL
    timestamp: datetime  = field(default_factory=datetime.utcnow)
    symbol:    str       = ""
    direction: Direction = Direction.LONG
    strength:  float     = 1.0   # 0.0–1.0, used by RiskAgent for sizing


@dataclass
class OrderEvent:
    """A validated order ready to send to the broker."""
    type:        EventType = EventType.ORDER
    timestamp:   datetime  = field(default_factory=datetime.utcnow)
    symbol:      str       = ""
    order_type:  OrderType = OrderType.MARKET
    direction:   Direction = Direction.LONG
    quantity:    float     = 0.0
    limit_price: Optional[float] = None   # only for LIMIT orders


@dataclass
class FillEvent:
    """Broker confirms an order was executed."""
    type:        EventType = EventType.FILL
    timestamp:   datetime  = field(default_factory=datetime.utcnow)
    symbol:      str       = ""
    direction:   Direction = Direction.LONG
    quantity:    float     = 0.0
    fill_price:  float     = 0.0
    commission:  float     = 0.0


@dataclass
class Position:
    """Single open position in the portfolio."""
    symbol:        str
    quantity:      float   # positive = long, negative = short
    avg_cost:      float
    current_price: float

    @property
    def market_value(self) -> float:
        return self.quantity * self.current_price

    @property
    def unrealised_pnl(self) -> float:
        return self.quantity * (self.current_price - self.avg_cost)


@dataclass
class PortfolioState:
    """Snapshot of the full portfolio at a point in time."""
    timestamp:    datetime
    cash:         float
    positions:    dict        # symbol → Position
    realised_pnl: float
    total_value:  float       # cash + sum of all position market values
