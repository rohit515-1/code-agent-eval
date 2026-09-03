"""
Integration tests for DockerSandbox, mirroring test_mock_pipeline.py but
against the container-isolated backend.

These are automatically SKIPPED (not failed) when Docker is unavailable —
the CLI isn't installed, or the daemon isn't running — so the main suite
runs fine on machines without Docker. When Docker *is* available they build
the sandbox image on demand and exercise the full harness end to end.
"""
from pathlib import Path

import pytest

from codeagent_eval.agents.mock_agent import MockAgent
from codeagent_eval.evaluation.failure_taxonomy import FailureCategory
from codeagent_eval.harness.harness import Harness
from codeagent_eval.sandbox.docker_sandbox import DockerSandbox, docker_available
from codeagent_eval.tasks.loader import TaskLoader
from codeagent_eval.utils.logging import get_logger

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = REPO_ROOT / "tasks" / "benchmark"

logger = get_logger("test.integration.docker")

# One decorator, applied to every test in this module.
requires_docker = pytest.mark.skipif(
    not docker_available(),
    reason="Docker not available (CLI missing or daemon not running)",
)


@requires_docker
@pytest.mark.parametrize("task_id", ["task_001", "task_002"])
def test_docker_mock_agent_pass_mode_yields_pass(task_id):
    task = TaskLoader.load(BENCHMARK_DIR / task_id)
    harness = Harness(DockerSandbox())
    agent = MockAgent(mode="pass")

    result = harness.run_task(task, agent, logger)

    assert result.category == FailureCategory.PASS, result.error
    assert result.tests_failed == 0
    assert result.tests_passed > 0


@requires_docker
@pytest.mark.parametrize("task_id", ["task_001", "task_002"])
def test_docker_mock_agent_fail_mode_yields_test_failure(task_id):
    task = TaskLoader.load(BENCHMARK_DIR / task_id)
    harness = Harness(DockerSandbox())
    agent = MockAgent(mode="fail")

    result = harness.run_task(task, agent, logger)

    assert result.category in (
        FailureCategory.TEST_FAILURE,
        FailureCategory.PARTIAL_SUCCESS,
        FailureCategory.BUILD_FAILURE,
    ), result.error


@requires_docker
def test_docker_collect_results_reports_the_patch():
    """A passing mock run should surface a non-empty diff of the changed file."""
    task = TaskLoader.load(BENCHMARK_DIR / "task_001")
    sandbox = DockerSandbox()
    handle = sandbox.create(task)
    try:
        MockAgent(mode="pass").solve(task, sandbox, handle)
        artifacts = sandbox.collect_results(handle)
        assert artifacts["changed_files"], "expected the oracle fix to change a file"
        assert artifacts["patch_size_bytes"] > 0
        assert "calc.py" in "\n".join(artifacts["changed_files"])
    finally:
        sandbox.cleanup(handle)


@requires_docker
def test_docker_full_benchmark_run_produces_summary(tmp_path):
    from codeagent_eval.harness.runner import run_benchmark

    store = run_benchmark(
        dataset_dir=BENCHMARK_DIR,
        agent_name="mock",
        runs_dir=tmp_path,
        workers=1,
        agent_mode="pass",
        sandbox_backend="docker",
    )
    records = store.read_results()
    assert len(records) == 2
    assert all(r["category"] == "PASS" for r in records)
    assert store.summary_path.is_file()


def test_docker_availability_probe_is_boolean():
    """docker_available() must never raise; it just reports True/False.

    This test runs regardless of Docker so the graceful-detection contract is
    always covered.
    """
    assert isinstance(docker_available(), bool)


def test_ensure_docker_raises_clear_error_when_unavailable():
    """When Docker is unavailable, create() surfaces a clear message, not a
    raw traceback."""
    if docker_available():
        pytest.skip("Docker is available; unavailable-path not exercised here")

    from codeagent_eval.sandbox.docker_sandbox import (
        DockerSandbox,
        DockerUnavailableError,
    )

    task = TaskLoader.load(BENCHMARK_DIR / "task_001")
    with pytest.raises(DockerUnavailableError) as exc:
        DockerSandbox().create(task)
    assert "local" in str(exc.value).lower()  # points the user at the fallback
