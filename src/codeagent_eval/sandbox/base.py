"""
Sandbox abstraction.

The evaluation harness never assumes a specific execution backend. Today
we ship LocalSandbox (isolated temp-directory + subprocess, no container
isolation). A DockerSandbox implementing this exact interface can be
dropped in later (see docs/sandbox.md) without touching harness code.

Agent-generated commands are NEVER executed directly against the host
outside of this abstraction.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from codeagent_eval.tasks.schema import Task


@dataclass
class CommandResult:
    command: str
    exit_code: int
    stdout: str
    stderr: str
    duration_seconds: float
    timed_out: bool = False


@dataclass
class SandboxHandle:
    """Everything the harness needs to interact with a live sandbox instance."""
    task_id: str
    working_dir: Path
    backend: str
    extra: dict = field(default_factory=dict)


class Sandbox(ABC):
    """Abstract execution backend. Replace this to add Docker, gVisor, etc."""

    @abstractmethod
    def create(self, task: Task) -> SandboxHandle:
        """Materialize an isolated copy of the task repository, ready for an agent."""

    @abstractmethod
    def execute(self, handle: SandboxHandle, command: str, timeout_seconds: int) -> CommandResult:
        """Run a shell command inside the sandbox and capture its result."""

    @abstractmethod
    def collect_results(self, handle: SandboxHandle) -> dict:
        """Collect artifacts from the sandbox (e.g. git diff, changed files)."""

    @abstractmethod
    def cleanup(self, handle: SandboxHandle) -> None:
        """Destroy the sandbox and free resources."""
