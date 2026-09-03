"""
CodingAgent interface.

The evaluator never cares whether a patch came from a mock, a local model,
or an API-backed model — every agent implementation returns the same
AgentResult shape.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from codeagent_eval.sandbox.base import Sandbox, SandboxHandle
from codeagent_eval.tasks.schema import Task


class AgentFailureError(Exception):
    """Raised by an agent implementation when it cannot produce any output
    (distinct from producing output that later fails tests)."""


@dataclass
class AgentResult:
    task_id: str
    success: bool  # whether the agent believes it produced a solution attempt
    iterations: int = 1
    elapsed_seconds: float = 0.0
    agent_output: str = ""
    error: str | None = None
    extra: dict = field(default_factory=dict)


class CodingAgent(ABC):
    name: str = "base"

    @abstractmethod
    def solve(self, task: Task, sandbox: Sandbox, handle: SandboxHandle) -> AgentResult:
        """Attempt to solve `task` by modifying files inside the sandbox at `handle`.

        Implementations may inspect files, run commands via `sandbox.execute`,
        and iterate. They must not touch anything outside the sandbox.
        """
