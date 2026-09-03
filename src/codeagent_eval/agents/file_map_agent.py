"""
JSONFileMapAgent: shared base for agents that fix code by asking a text
model for a JSON map of {relative_path: full_new_contents}.

Both APIAgent (remote LLM providers) and LocalModelAgent (a locally-loaded,
possibly fine-tuned checkpoint) share the exact same workflow:

    1. Read every text file in the sandboxed repo.
    2. Ask a model for a JSON object mapping file paths to full new contents.
    3. Parse the response (tolerating markdown code fences).
    4. Write the files into the sandbox (with path-traversal protection).
    5. Run the task's test command for feedback; if it fails and iterations
       remain, feed the failure back and ask for a corrected version.

The only thing that differs between subclasses is *how a completion is
produced* — subclasses implement `_complete(system_prompt, user_prompt)`.
Everything else (prompting, parsing, writing, the iterate-until-pass loop,
final AgentResult shaping) lives here, so the harness/evaluator never care
which backend produced the patch.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from codeagent_eval.agents.base import AgentResult, CodingAgent
from codeagent_eval.sandbox.base import Sandbox, SandboxHandle
from codeagent_eval.tasks.schema import Task

# Files/dirs we never read or write (VCS internals, junit output, caches).
IGNORED_PARTS = {".git", "__pycache__", "codeagent_junit_report.xml", ".pytest_cache"}

MAX_REPO_CHARS = 60_000  # keep prompts within a reasonable context budget

SYSTEM_PROMPT = """You are an expert software engineer fixing a bug in a small codebase.
You will be given the full contents of a repository and a task description.
Respond with ONLY a JSON object (no markdown fences, no commentary) mapping
relative file paths to their COMPLETE new file contents, for every file you
want to create or modify. Do not omit unchanged parts of a file - always
include the full content of any file you touch. Do not include files you
did not change."""


class ModelGenerationError(Exception):
    """Raised by _complete() when the underlying model cannot produce text
    (load failure, backend error). Mapped to AGENT_FAILURE, distinct from a
    model that produces output which later fails tests."""


class JSONFileMapAgent(CodingAgent):
    """Base class implementing the inspect -> patch -> test -> iterate loop."""

    name = "file-map"

    def __init__(self, max_iterations: int = 2):
        self.max_iterations = max_iterations

    # --- subclass hook -----------------------------------------------------

    def _complete(self, system_prompt: str, user_prompt: str) -> str:
        """Return a raw text completion. Subclasses must implement this.

        Should raise ModelGenerationError on any backend failure so solve()
        can classify it as an agent failure cleanly.
        """
        raise NotImplementedError

    def _model_label(self) -> str:
        """Human-readable label for the backend, used in agent_output."""
        return self.name

    # --- the shared workflow ----------------------------------------------

    def solve(self, task: Task, sandbox: Sandbox, handle: SandboxHandle) -> AgentResult:
        start = time.monotonic()
        last_error: str | None = None

        try:
            repo_context = self._read_repo(handle.working_dir)
        except Exception as e:
            return AgentResult(
                task_id=task.id, success=False, iterations=0,
                elapsed_seconds=time.monotonic() - start,
                error=f"Failed to read repository for prompting: {e}",
            )

        feedback = ""
        for iteration in range(1, self.max_iterations + 1):
            user_prompt = self._build_prompt(task, repo_context, feedback)

            try:
                raw_response = self._complete(SYSTEM_PROMPT, user_prompt)
            except ModelGenerationError as e:
                return AgentResult(
                    task_id=task.id, success=False, iterations=iteration,
                    elapsed_seconds=time.monotonic() - start,
                    error=f"{self._model_label()} generation failed: {e}",
                )

            try:
                file_map = self._parse_file_map(raw_response)
            except ValueError as e:
                last_error = f"Malformed model response on iteration {iteration}: {e}"
                feedback = (
                    f"Your previous response could not be parsed as JSON: {e}\n"
                    "Please respond with ONLY valid JSON."
                )
                continue

            if not file_map:
                last_error = f"Model returned no file changes on iteration {iteration}"
                feedback = "You returned no file changes. Please return the fixed file(s) as JSON."
                continue

            self._write_files(handle.working_dir, file_map)

            # Feedback-only test run; the harness's TestRunner makes the final
            # PASS/FAIL call later. Failures here just drive the next prompt.
            test_cmd_result = sandbox.execute(handle, task.tests.command, task.timeout_seconds)

            if test_cmd_result.exit_code == 0:
                return AgentResult(
                    task_id=task.id,
                    success=True,
                    iterations=iteration,
                    elapsed_seconds=time.monotonic() - start,
                    agent_output=f"Applied fix via {self._model_label()} in {iteration} iteration(s).",
                    extra={"files_written": list(file_map.keys())},
                )

            feedback = (
                f"Your previous fix did not pass tests. Command: {task.tests.command}\n"
                f"Exit code: {test_cmd_result.exit_code}\n"
                f"--- stdout (truncated) ---\n{test_cmd_result.stdout[-2000:]}\n"
                f"--- stderr (truncated) ---\n{test_cmd_result.stderr[-2000:]}\n"
                f"Please provide a corrected fix."
            )
            last_error = "Tests still failing after this iteration"

        # Exhausted iterations. We made an attempt (files were written on at
        # least the last successful-parse iteration), so success=True and let
        # the evaluator's TestRunner make the final call — unless we never
        # managed to write anything (last_error will reflect that).
        made_attempt = last_error != f"Model returned no file changes on iteration {self.max_iterations}"
        return AgentResult(
            task_id=task.id,
            success=made_attempt,
            iterations=self.max_iterations,
            elapsed_seconds=time.monotonic() - start,
            agent_output=f"Exhausted {self.max_iterations} iteration(s) via {self._model_label()}.",
            error=last_error,
        )

    # --- shared helpers ----------------------------------------------------

    @staticmethod
    def _read_repo(working_dir: Path) -> str:
        chunks = []
        total = 0
        for path in sorted(working_dir.rglob("*")):
            if not path.is_file():
                continue
            if any(part in IGNORED_PARTS for part in path.parts):
                continue
            try:
                text = path.read_text(errors="ignore")
            except (UnicodeDecodeError, OSError):
                continue
            rel = path.relative_to(working_dir)
            chunk = f"--- FILE: {rel} ---\n{text}\n"
            if total + len(chunk) > MAX_REPO_CHARS:
                break
            chunks.append(chunk)
            total += len(chunk)
        return "\n".join(chunks)

    @staticmethod
    def _build_prompt(task: Task, repo_context: str, feedback: str) -> str:
        parts = [
            f"TASK DESCRIPTION:\n{task.description}\n",
            f"TEST COMMAND (will be run against your changes): {task.tests.command}\n",
            f"REPOSITORY CONTENTS:\n{repo_context}\n",
        ]
        if feedback:
            parts.append(f"FEEDBACK FROM PREVIOUS ATTEMPT:\n{feedback}\n")
        return "\n".join(parts)

    @staticmethod
    def _parse_file_map(raw_response: str) -> dict[str, str]:
        text = raw_response.strip()
        # Strip markdown code fences if the model added them anyway.
        fence_match = re.match(r"^```(?:json)?\s*(.*)```\s*$", text, flags=re.DOTALL)
        if fence_match:
            text = fence_match.group(1).strip()

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"response is not valid JSON: {e}") from e

        if not isinstance(parsed, dict):
            raise ValueError("response JSON must be an object mapping file paths to contents")

        for k, v in parsed.items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise ValueError("all keys and values in the file map must be strings")

        return parsed

    @staticmethod
    def _write_files(working_dir: Path, file_map: dict[str, str]) -> None:
        for rel_path, content in file_map.items():
            # Prevent path traversal outside the sandbox.
            dest = (working_dir / rel_path).resolve()
            if working_dir.resolve() not in dest.parents and dest != working_dir.resolve():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content)
