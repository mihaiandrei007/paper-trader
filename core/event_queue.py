# STATUS: PENDING (Session 6)
# Central FIFO event queue — the only coupling point between agents.
# Agents push events in; the Engine drains them in order.

from collections import deque
from typing import Union
from core.events import MarketEvent, SignalEvent, OrderEvent, FillEvent

AnyEvent = Union[MarketEvent, SignalEvent, OrderEvent, FillEvent]


class EventQueue:
    """
    Thread-safe FIFO queue for simulation events.
    The Engine calls drain() once per bar to process all pending events.
    """

    def __init__(self) -> None:
        # TODO (Session 6): implement
        raise NotImplementedError

    def push(self, event: AnyEvent) -> None:
        """Add an event to the back of the queue."""
        # TODO (Session 6): implement
        raise NotImplementedError

    def pop(self) -> AnyEvent:
        """Remove and return the front event. Raises IndexError if empty."""
        # TODO (Session 6): implement
        raise NotImplementedError

    def is_empty(self) -> bool:
        # TODO (Session 6): implement
        raise NotImplementedError

    def __len__(self) -> int:
        # TODO (Session 6): implement
        raise NotImplementedError
