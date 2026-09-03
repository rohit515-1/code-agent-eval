"""
LocalModelAgent logic tests using an injected fake text_generator - no model
download, no torch/transformers needed. Verifies it reuses the shared
JSONFileMapAgent workflow: JSON parsing (incl. code-fence stripping), the
iterate-until-tests-pass loop, generation-failure handling, and path-traversal
protection - exactly mirroring test_api_agent.py's coverage for the API path.
"""
import json
from pathlib import Path

import pytest

from codeagent_eval.agents.local_model_agent import LocalModelAgent
from codeagent_eval.sandbox.local_sandbox import LocalSandbox
from codeagent_eval.tasks.loader import TaskLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = REPO_ROOT / "tasks" / "benchmark"


class ScriptedGenerator:
    """A fake prompt->text generator returning pre-scripted responses."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def __call__(self, prompt: str) -> str:
        self.calls.append(prompt)
        if not self._responses:
            raise RuntimeError("scripted generator ran out of responses")
        return self._responses.pop(0)


def _make_sandbox_handle(task_id="task_001"):
    task = TaskLoader.load(BENCHMARK_DIR / task_id)
    sandbox = LocalSandbox()
    handle = sandbox.create(task)
    return task, sandbox, handle


def _correct_fix(handle):
    return (handle.working_dir / "src" / "calc.py").read_text().replace("a - b", "a + b")


def test_parses_clean_json_and_passes():
    task, sandbox, handle = _make_sandbox_handle()
    try:
        response = json.dumps({"src/calc.py": _correct_fix(handle)})
        agent = LocalModelAgent(text_generator=ScriptedGenerator([response]))

        result = agent.solve(task, sandbox, handle)

        assert result.success is True
        assert result.iterations == 1
        assert "src/calc.py" in result.extra["files_written"]
    finally:
        sandbox.cleanup(handle)


def test_strips_markdown_code_fences():
    task, sandbox, handle = _make_sandbox_handle()
    try:
        fenced = "```json\n" + json.dumps({"src/calc.py": _correct_fix(handle)}) + "\n```"
        agent = LocalModelAgent(text_generator=ScriptedGenerator([fenced]))

        result = agent.solve(task, sandbox, handle)
        assert result.success is True
    finally:
        sandbox.cleanup(handle)


def test_retries_on_malformed_then_succeeds():
    task, sandbox, handle = _make_sandbox_handle()
    try:
        garbage = "here is your patch, friend"
        good = json.dumps({"src/calc.py": _correct_fix(handle)})
        gen = ScriptedGenerator([garbage, good])
        agent = LocalModelAgent(text_generator=gen, max_iterations=2)

        result = agent.solve(task, sandbox, handle)

        assert result.success is True
        assert result.iterations == 2
        assert len(gen.calls) == 2
    finally:
        sandbox.cleanup(handle)


def test_generation_failure_is_agent_failure():
    task, sandbox, handle = _make_sandbox_handle()
    try:
        def boom(prompt):
            raise RuntimeError("model failed to load")

        agent = LocalModelAgent(text_generator=boom)
        result = agent.solve(task, sandbox, handle)

        assert result.success is False
        assert "model failed to load" in result.error
    finally:
        sandbox.cleanup(handle)


def test_exhausts_iterations_when_fix_never_passes():
    task, sandbox, handle = _make_sandbox_handle()
    try:
        broken = json.dumps({"src/calc.py": "def add(a, b):\n    return a * 999\n"})
        agent = LocalModelAgent(text_generator=ScriptedGenerator([broken, broken]), max_iterations=2)

        result = agent.solve(task, sandbox, handle)

        assert result.success is True  # an attempt was made
        assert result.iterations == 2
        assert result.error is not None
    finally:
        sandbox.cleanup(handle)


def test_path_traversal_is_blocked():
    task, sandbox, handle = _make_sandbox_handle()
    try:
        malicious = json.dumps({"../../etc/passthrough.txt": "pwned"})
        agent = LocalModelAgent(text_generator=ScriptedGenerator([malicious]), max_iterations=1)

        agent.solve(task, sandbox, handle)

        escaped = handle.working_dir.parent.parent / "etc" / "passthrough.txt"
        assert not escaped.exists()
    finally:
        sandbox.cleanup(handle)


def test_requires_model_path_or_generator():
    """A LocalModelAgent with neither model_path nor generator must fail
    cleanly (as an agent failure), not raise a raw traceback, when asked to
    generate."""
    task, sandbox, handle = _make_sandbox_handle()
    try:
        agent = LocalModelAgent()  # nothing provided
        result = agent.solve(task, sandbox, handle)
        assert result.success is False
        assert "model_path" in result.error or "text_generator" in result.error
    finally:
        sandbox.cleanup(handle)
