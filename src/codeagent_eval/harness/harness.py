"""
Evaluation harness.

Wires together: Sandbox -> CodingAgent -> TestRunner -> Evaluator, for a
single task. One broken task must never crash the whole benchmark run,
so every stage here is wrapped and failures are converted into
structured EvaluationResults rather than propagated exceptions.
"""
from __future__ import annotations

import logging
import time

from codeagent_eval.agents.base import AgentResult, CodingAgent
from codeagent_eval.evaluation.evaluator import Evaluator, EvaluationResult
from codeagent_eval.evaluation.failure_taxonomy import FailureCategory
from codeagent_eval.execution.test_runner import TestRunner
from codeagent_eval.sandbox.base import Sandbox
from codeagent_eval.tasks.schema import Task
from codeagent_eval.utils.logging import log_event


class Harness:
    def __init__(self, sandbox: Sandbox, test_runner: TestRunner | None = None, evaluator: Evaluator | None = None):
        self.sandbox = sandbox
        self.test_runner = test_runner or TestRunner()
        self.evaluator = evaluator or Evaluator()

    def run_task(self, task: Task, agent: CodingAgent, logger: logging.Logger) -> EvaluationResult:
        log_event(logger, "task_start", task_id=task.id, agent=agent.name)
        handle = None
        try:
            handle = self.sandbox.create(task)
            log_event(logger, "sandbox_created", task_id=task.id, working_dir=str(handle.working_dir))

            try:
                agent_result: AgentResult = agent.solve(task, self.sandbox, handle)
            except Exception as e:  # agent implementation crashed
                log_event(logger, "agent_crashed", task_id=task.id, error=str(e))
                return self._infra_failure(task.id, f"Agent implementation raised: {e}")

            log_event(
                logger, "agent_finished", task_id=task.id,
                success=agent_result.success, iterations=agent_result.iterations,
            )

            artifacts = self.sandbox.collect_results(handle)

            test_result = None
            if agent_result.success and artifacts.get("changed_files"):
                try:
                    test_result = self.test_runner.run(
                        self.sandbox, handle, task.tests.command, task.timeout_seconds
                    )
                    log_event(
                        logger, "tests_finished", task_id=task.id,
                        exit_code=test_result.exit_code, timed_out=test_result.timed_out,
                        tests_passed=test_result.tests_passed, tests_failed=test_result.tests_failed,
                    )
                except Exception as e:
                    log_event(logger, "test_execution_crashed", task_id=task.id, error=str(e))
                    test_result = None

            result = self.evaluator.evaluate(agent_result, test_result, artifacts)
            log_event(logger, "task_evaluated", task_id=task.id, category=result.category.value)
            return result

        except Exception as e:  # sandbox creation or other infra-level failure
            log_event(logger, "infrastructure_failure", task_id=task.id, error=str(e))
            return self._infra_failure(task.id, str(e))
        finally:
            if handle is not None:
                try:
                    self.sandbox.cleanup(handle)
                    log_event(logger, "sandbox_cleaned_up", task_id=task.id)
                except Exception as e:
                    log_event(logger, "cleanup_failed", task_id=task.id, error=str(e))

    @staticmethod
    def _infra_failure(task_id: str, message: str) -> EvaluationResult:
        return EvaluationResult(
            task_id=task_id,
            category=FailureCategory.INFRASTRUCTURE_FAILURE,
            tests_total=0, tests_passed=0, tests_failed=0, tests_skipped=0,
            duration_seconds=0.0, patch_size_bytes=0, files_changed=[],
            agent_iterations=0, agent_output="", diff="",
            error=message,
        )
