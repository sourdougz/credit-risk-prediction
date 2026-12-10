"""
Base Agent Abstract Class
Defines the interface, logging, and state management for all pipeline agents.
"""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict


class BaseAgent(ABC):
    """Abstract base class for all enterprise AI agents."""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self.execution_logs = []

    def log(self, message: str, level: str = "INFO") -> None:
        """Records an execution event with timestamp."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        log_entry = {
            "agent": self.name,
            "timestamp": timestamp,
            "level": level,
            "message": message,
        }
        self.execution_logs.append(log_entry)

    def get_logs(self):
        """Returns the agent's logged actions."""
        return self.execution_logs

    def clear_logs(self):
        """Resets the agent's log buffer."""
        self.execution_logs = []

    @abstractmethod
    def process(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process incoming state dictionary and return updated state.
        Must be implemented by subclasses.
        """
        pass
