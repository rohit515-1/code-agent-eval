"""
Evaluator: turns raw execution artifacts (agent result + test result +
sandbox artifacts) into a single structured EvaluationResult with a
failure category, per the taxonomy documented in docs/failure_taxonomy.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from codeagent_eval.agents.base import AgentResult
from codeagent_eval.evaluation.failure_taxonomy import FailureCategory
from codeagent_eval.execution.test_runner import TestExecutionResult


@dataclass
class EvaluationResult:
    task_id: str
    category: FailureCategory
    tests_total: int
    tests_passed: int
    tests_failed: int
    tests_skipped: int
    duration_seconds: float
    patch_size_bytes: int
    files_changed: list[str]
    agent_iterations: int
    agent_output: str
    diff: str
    error: str | None = None
    extra: dict = field(default_factory=dict)


# Heuristics for spotting infra/dependency issues in stderr text, since
# LocalSandbox has no structured dependency-install phase yet.
DEPENDENCY_MARKERS = (
    "ModuleNotFoundError",
    "No matching distribution found",
    "Could not find a version that satisfies",
    "pip._internal.exceptions",
)
BUILD_MARKERS = (
    "SyntaxError",
    "IndentationError",
    "ImportError: cannot import name",
)


class Evaluator:
    def evaluate(
        self,
        agent_result: AgentResult,
        test_result: TestExecutionResult | None,
        sandbox_artifacts: dict,
    ) -> EvaluationResult:
        files_changed = sandbox_artifacts.get("changed_files", [])
        diff = sandbox_artifacts.get("diff", "")
        patch_size = sandbox_artifacts.get("patch_size_bytes", 0)

        # 1. Agent-level failure: it never produced an attempt at all.
        if not agent_result.success:
            return EvaluationResult(
                task_id=agent_result.task_id,
                category=FailureCategory.AGENT_FAILURE,
                tests_total=0, tests_passed=0, tests_failed=0, tests_skipped=0,
                duration_seconds=agent_result.elapsed_seconds,
                patch_size_bytes=patch_size,
                files_changed=files_changed,
                agent_iterations=agent_result.iterations,
                agent_output=agent_result.agent_output,
                diff=diff,
                error=agent_result.error,
            )

        # 2. No files changed at all -> treat as patch failure (nothing to test).
        if not files_changed:
            return EvaluationResult(
                task_id=agent_result.task_id,
                category=FailureCategory.PATCH_FAILURE,
                tests_total=0, tests_passed=0, tests_failed=0, tests_skipped=0,
                duration_seconds=agent_result.elapsed_seconds,
                patch_size_bytes=patch_size,
                files_changed=files_changed,
                agent_iterations=agent_result.iterations,
                agent_output=agent_result.agent_output,
                diff=diff,
                error="Agent produced no file changes",
            )

        if test_result is None:
            return EvaluationResult(
                task_id=agent_result.task_id,
                category=FailureCategory.INFRASTRUCTURE_FAILURE,
                tests_total=0, tests_passed=0, tests_failed=0, tests_skipped=0,
                duration_seconds=agent_result.elapsed_seconds,
                patch_size_bytes=patch_size,
                files_changed=files_changed,
                agent_iterations=agent_result.iterations,
                agent_output=agent_result.agent_output,
                diff=diff,
                error="Test execution did not run",
            )

        # 3. Timeout takes priority: tests never completed.
        if test_result.timed_out:
            category = FailureCategory.TIMEOUT
        # 4. Dependency issues detected in stderr/stdout.
        elif any(marker in test_result.stderr or marker in test_result.stdout for marker in DEPENDENCY_MARKERS):
            category = FailureCategory.DEPENDENCY_FAILURE
        # 5. Build/syntax issues that prevented tests from being collected.
        elif not test_result.parsed_ok and any(
            marker in test_result.stderr or marker in test_result.stdout for marker in BUILD_MARKERS
        ):
            category = FailureCategory.BUILD_FAILURE
        # 6. junit report never got produced/parsed and exit code is non-zero
        #    with no clearer signal -> infrastructure failure.
        elif not test_result.parsed_ok:
            category = (
                FailureCategory.BUILD_FAILURE if test_result.exit_code != 0
                else FailureCategory.INFRASTRUCTURE_FAILURE
            )
        # 7. All tests passed.
        elif test_result.tests_total > 0 and test_result.tests_failed == 0 and test_result.tests_errored == 0:
            category = FailureCategory.PASS
        # 8. Some passed, some failed -> partial success.
        elif test_result.tests_passed > 0 and (test_result.tests_failed > 0 or test_result.tests_errored > 0):
            category = FailureCategory.PARTIAL_SUCCESS
        # 9. All failed.
        elif test_result.tests_total > 0:
            category = FailureCategory.TEST_FAILURE
        else:
            category = FailureCategory.UNKNOWN_FAILURE

        return EvaluationResult(
            task_id=agent_result.task_id,
            category=category,
            tests_total=test_result.tests_total,
            tests_passed=test_result.tests_passed,
            tests_failed=test_result.tests_failed,
            tests_skipped=test_result.tests_skipped,
            duration_seconds=agent_result.elapsed_seconds + test_result.duration_seconds,
            patch_size_bytes=patch_size,
            files_changed=files_changed,
            agent_iterations=agent_result.iterations,
            agent_output=agent_result.agent_output,
            diff=diff,
        )
