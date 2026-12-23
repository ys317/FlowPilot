"""FlowPilot: fault-tolerant multi-agent DAG workflow engine."""

from .model import Workflow, Node, SimulatedCrash
from .engine import Engine, RunResult

__all__ = ["Workflow", "Node", "Engine", "RunResult", "SimulatedCrash"]
__version__ = "0.1.0"
