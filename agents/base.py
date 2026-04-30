# STATUS: PENDING (Session 6)
# Abstract base class all agents inherit from.
# Enforces a consistent lifecycle interface across the system.

from abc import ABC, abstractmethod


class BaseAgent(ABC):
    """
    Every agent must be loadable and resettable.
    The Engine calls load() once at startup, reset() if re-running.
    """

    @abstractmethod
    def load(self) -> None:
        """Initialise resources (read files, allocate state, etc.)."""
        ...

    @abstractmethod
    def reset(self) -> None:
        """Return agent to its initial state (for multi-run scenarios)."""
        ...
