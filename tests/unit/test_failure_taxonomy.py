from codeagent_eval.agents.base import AgentResult
from codeagent_eval.evaluation.evaluator import Evaluator
from codeagent_eval.evaluation.failure_taxonomy import FailureCategory
from codeagent_eval.execution.test_runner import TestExecutionResult


def _agent_result(success=True, error=None):
    return AgentResult(task_id="t1", success=success, error=error)


def _test_result(**overrides):
    base = dict(
        command="pytest -q", exit_code=0, stdout="", stderr="",
        duration_seconds=1.0, timed_out=False,
        tests_total=3, tests_passed=3, tests_failed=0, tests_skipped=0,
        tests_errored=0, parsed_ok=True,
    )
    base.update(overrides)
    return TestExecutionResult(**base)


def _artifacts(changed=("src/foo.py",)):
    return {"diff": "diff --git a/x b/x", "changed_files": list(changed), "patch_size_bytes": 42}


def test_agent_failure():
    result = Evaluator().evaluate(_agent_result(success=False, error="boom"), None, {"changed_files": []})
    assert result.category == FailureCategory.AGENT_FAILURE


def test_patch_failure_when_no_files_changed():
    result = Evaluator().evaluate(_agent_result(), None, {"changed_files": [], "diff": "", "patch_size_bytes": 0})
    assert result.category == FailureCategory.PATCH_FAILURE


def test_pass_when_all_tests_pass():
    result = Evaluator().evaluate(_agent_result(), _test_result(), _artifacts())
    assert result.category == FailureCategory.PASS


def test_test_failure_when_all_fail():
    tr = _test_result(tests_passed=0, tests_failed=3)
    result = Evaluator().evaluate(_agent_result(), tr, _artifacts())
    assert result.category == FailureCategory.TEST_FAILURE


def test_partial_success_when_some_pass_some_fail():
    tr = _test_result(tests_passed=2, tests_failed=1)
    result = Evaluator().evaluate(_agent_result(), tr, _artifacts())
    assert result.category == FailureCategory.PARTIAL_SUCCESS


def test_timeout_takes_priority():
    tr = _test_result(timed_out=True, tests_total=0, tests_passed=0, parsed_ok=False)
    result = Evaluator().evaluate(_agent_result(), tr, _artifacts())
    assert result.category == FailureCategory.TIMEOUT


def test_dependency_failure_detected():
    tr = _test_result(
        parsed_ok=False, tests_total=0, tests_passed=0,
        stderr="ModuleNotFoundError: No module named 'foo'",
    )
    result = Evaluator().evaluate(_agent_result(), tr, _artifacts())
    assert result.category == FailureCategory.DEPENDENCY_FAILURE


def test_build_failure_detected():
    tr = _test_result(parsed_ok=False, tests_total=0, tests_passed=0, stderr="SyntaxError: invalid syntax")
    result = Evaluator().evaluate(_agent_result(), tr, _artifacts())
    assert result.category == FailureCategory.BUILD_FAILURE
