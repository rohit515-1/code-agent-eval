"""
MockAgent: a deterministic, LLM-free agent used to validate the entire
evaluation pipeline (sandbox -> patch -> tests -> evaluator -> results).

Two modes:
  - "pass": copies the task's oracle solution files over the working repo.
            Used to prove the happy path (PASS).
  - "fail": makes a deliberately wrong edit. Used to prove TEST_FAILURE
            is detected and reported correctly.

Every task in tasks/benchmark/<id>/solution/ is the oracle fix, mirrored
relative to repository/. It is never shown to real (API/local) agents.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

from codeagent_eval.agents.base import AgentResult, CodingAgent
from codeagent_eval.sandbox.base import Sandbox, SandboxHandle
from codeagent_eval.tasks.schema import Task


class MockAgent(CodingAgent):
    name = "mock"

    def __init__(self, mode: str = "pass"):
        if mode not in ("pass", "fail"):
            raise ValueError("MockAgent mode must be 'pass' or 'fail'")
        self.mode = mode

    def solve(self, task: Task, sandbox: Sandbox, handle: SandboxHandle) -> AgentResult:
        start = time.monotonic()
        try:
            if self.mode == "pass":
                self._apply_oracle_solution(task, handle)
                output = "Applied oracle solution (mock pass mode)."
            else:
                self._apply_broken_edit(task, handle)
                output = "Applied deliberately incorrect edit (mock fail mode)."

            return AgentResult(
                task_id=task.id,
                success=True,
                iterations=1,
                elapsed_seconds=time.monotonic() - start,
                agent_output=output,
            )
        except Exception as e:  # agent-level failure, not a test failure
            return AgentResult(
                task_id=task.id,
                success=False,
                iterations=1,
                elapsed_seconds=time.monotonic() - start,
                agent_output="",
                error=str(e),
            )

    @staticmethod
    def _apply_oracle_solution(task: Task, handle: SandboxHandle) -> None:
        solution_dir = task.solution_path()
        if not solution_dir.is_dir():
            raise FileNotFoundError(
                f"No oracle solution found for task '{task.id}' at {solution_dir}"
            )
        for src_file in solution_dir.rglob("*"):
            if src_file.is_file():
                rel = src_file.relative_to(solution_dir)
                dest = handle.working_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dest)

    @staticmethod
    def _apply_broken_edit(task: Task, handle: SandboxHandle) -> None:
        expected_files = task.metadata.expected_files or []
        if not expected_files:
            # Fall back: corrupt the first Python file we find.
            candidates = list(handle.working_dir.rglob("*.py"))
            if not candidates:
                raise FileNotFoundError("No files available to corrupt for fail-mode demo")
            target = candidates[0]
        else:
            target = handle.working_dir / expected_files[0]

        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "a") as f:
            f.write("\n\nraise RuntimeError('mock agent: deliberately broken edit')\n")
