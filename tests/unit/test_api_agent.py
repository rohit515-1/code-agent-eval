"""
APIAgent logic tests using a fake LLMProvider - no network calls, no real
API key needed. Verifies: JSON parsing (incl. code-fence stripping),
malformed-response retry behavior, path-traversal protection, and the
iterate-until-tests-pass loop.
"""
import json
import shutil
from pathlib import Path

import pytest

from codeagent_eval.agents.api_agent import APIAgent
from codeagent_eval.agents.providers.base import LLMProvider, ProviderError
from codeagent_eval.sandbox.local_sandbox import LocalSandbox
from codeagent_eval.tasks.loader import TaskLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = REPO_ROOT / "tasks" / "benchmark"


class ScriptedProvider(LLMProvider):
    """Returns a pre-scripted sequence of responses, one per call."""
    name = "scripted"

    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.calls = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append(user_prompt)
        if not self._responses:
            raise ProviderError("scripted provider ran out of responses")
        return self._responses.pop(0)


class AlwaysFailingProvider(LLMProvider):
    name = "always_failing"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        raise ProviderError("simulated auth failure")


def _make_sandbox_handle(task_id="task_001"):
    task = TaskLoader.load(BENCHMARK_DIR / task_id)
    sandbox = LocalSandbox()
    handle = sandbox.create(task)
    return task, sandbox, handle


def test_parses_clean_json_response():
    task, sandbox, handle = _make_sandbox_handle()
    try:
        correct_fix = (handle.working_dir / "src" / "calc.py").read_text().replace("a - b", "a + b")
        response = json.dumps({"src/calc.py": correct_fix})
        agent = APIAgent(provider=ScriptedProvider([response]))

        result = agent.solve(task, sandbox, handle)

        assert result.success is True
        assert result.iterations == 1
        assert "src/calc.py" in result.extra["files_written"]
    finally:
        sandbox.cleanup(handle)


def test_strips_markdown_code_fences():
    task, sandbox, handle = _make_sandbox_handle()
    try:
        correct_fix = (handle.working_dir / "src" / "calc.py").read_text().replace("a - b", "a + b")
        fenced = "```json\n" + json.dumps({"src/calc.py": correct_fix}) + "\n```"
        agent = APIAgent(provider=ScriptedProvider([fenced]))

        result = agent.solve(task, sandbox, handle)

        assert result.success is True
    finally:
        sandbox.cleanup(handle)


def test_retries_on_malformed_json_then_succeeds():
    task, sandbox, handle = _make_sandbox_handle()
    try:
        correct_fix = (handle.working_dir / "src" / "calc.py").read_text().replace("a - b", "a + b")
        garbage = "sorry, here's your fix: def add..."
        good = json.dumps({"src/calc.py": correct_fix})
        provider = ScriptedProvider([garbage, good])
        agent = APIAgent(provider=provider, max_iterations=2)

        result = agent.solve(task, sandbox, handle)

        assert result.success is True
        assert result.iterations == 2
        assert len(provider.calls) == 2
    finally:
        sandbox.cleanup(handle)


def test_provider_auth_failure_is_agent_failure():
    task, sandbox, handle = _make_sandbox_handle()
    try:
        agent = APIAgent(provider=AlwaysFailingProvider())
        result = agent.solve(task, sandbox, handle)
        assert result.success is False
        assert "simulated auth failure" in result.error
    finally:
        sandbox.cleanup(handle)


def test_exhausts_iterations_when_fix_never_passes():
    task, sandbox, handle = _make_sandbox_handle()
    try:
        # Always returns a still-broken version.
        broken = json.dumps({"src/calc.py": "def add(a, b):\n    return a * 999\n"})
        agent = APIAgent(provider=ScriptedProvider([broken, broken]), max_iterations=2)

        result = agent.solve(task, sandbox, handle)

        assert result.success is True  # attempt was made
        assert result.iterations == 2
        assert result.error is not None
    finally:
        sandbox.cleanup(handle)


def test_path_traversal_is_blocked():
    task, sandbox, handle = _make_sandbox_handle()
    try:
        malicious = json.dumps({"../../etc/passthrough.txt": "pwned"})
        agent = APIAgent(provider=ScriptedProvider([malicious]), max_iterations=1)

        agent.solve(task, sandbox, handle)

        escaped_path = handle.working_dir.parent.parent / "etc" / "passthrough.txt"
        assert not escaped_path.exists()
    finally:
        sandbox.cleanup(handle)
