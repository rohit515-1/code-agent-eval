"""
Integration tests: run the *actual* harness (LocalSandbox + TestRunner +
Evaluator) against the real benchmark tasks shipped in tasks/benchmark/,
using MockAgent in both pass and fail modes. No LLM, no Docker required.
"""
from pathlib import Path

import pytest

from codeagent_eval.agents.mock_agent import MockAgent
from codeagent_eval.evaluation.failure_taxonomy import FailureCategory
from codeagent_eval.harness.harness import Harness
from codeagent_eval.sandbox.local_sandbox import LocalSandbox
from codeagent_eval.tasks.loader import TaskLoader
from codeagent_eval.utils.logging import get_logger

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = REPO_ROOT / "tasks" / "benchmark"

logger = get_logger("test.integration")


@pytest.mark.parametrize("task_id", ["task_001", "task_002"])
def test_mock_agent_pass_mode_yields_pass(task_id):
    task = TaskLoader.load(BENCHMARK_DIR / task_id)
    harness = Harness(LocalSandbox())
    agent = MockAgent(mode="pass")

    result = harness.run_task(task, agent, logger)

    assert result.category == FailureCategory.PASS, result.error
    assert result.tests_failed == 0
    assert result.tests_passed > 0


@pytest.mark.parametrize("task_id", ["task_001", "task_002"])
def test_mock_agent_fail_mode_yields_test_failure(task_id):
    task = TaskLoader.load(BENCHMARK_DIR / task_id)
    harness = Harness(LocalSandbox())
    agent = MockAgent(mode="fail")

    result = harness.run_task(task, agent, logger)

    assert result.category in (
        FailureCategory.TEST_FAILURE,
        FailureCategory.PARTIAL_SUCCESS,
        FailureCategory.BUILD_FAILURE,
    ), result.error


def test_full_benchmark_run_produces_summary(tmp_path):
    from codeagent_eval.harness.runner import run_benchmark

    store = run_benchmark(
        dataset_dir=BENCHMARK_DIR,
        agent_name="mock",
        runs_dir=tmp_path,
        workers=2,
        agent_mode="pass",
    )
    records = store.read_results()
    assert len(records) == 2
    assert all(r["category"] == "PASS" for r in records)

    summary = store.summary_path
    assert summary.is_file()
