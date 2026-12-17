from typing import TYPE_CHECKING

from .logger import get_logger
from .state import (
    AgentState,
    ControlDecision,
    Critique,
    ExecutionResult,
    IterationRecord,
    Memory,
    MemoryEntry,
    Plan,
    Reflection,
    Step,
    StepResult,
    TraceEntry,
)

if TYPE_CHECKING:
    from .orchestrator import Orchestrator


def __getattr__(name: str):
    if name == "Orchestrator":
        from .orchestrator import Orchestrator

        return Orchestrator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AgentState", "Plan", "Step", "ExecutionResult", "StepResult",
    "Critique", "Reflection", "Memory", "MemoryEntry", "ControlDecision",
    "IterationRecord", "TraceEntry", "Orchestrator", "get_logger",
]
