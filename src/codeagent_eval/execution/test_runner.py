"""
Test execution and result parsing.

We never rely solely on the shell exit code: pytest is run with
--junitxml so we get structured pass/fail/skip counts even when the
overall process exits non-zero (e.g. some tests failed but others passed).
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from codeagent_eval.sandbox.base import CommandResult, Sandbox, SandboxHandle


@dataclass
class TestExecutionResult:
    __test__ = False  # tell pytest this is not a test class despite the name

    command: str
    exit_code: int
    stdout: str
    stderr: str
    duration_seconds: float
    timed_out: bool
    tests_total: int = 0
    tests_passed: int = 0
    tests_failed: int = 0
    tests_skipped: int = 0
    tests_errored: int = 0
    parsed_ok: bool = False
    junit_raw: str | None = field(default=None, repr=False)


JUNIT_FILENAME = "codeagent_junit_report.xml"


class TestRunner:
    def run(self, sandbox: Sandbox, handle: SandboxHandle, test_command: str, timeout_seconds: int) -> TestExecutionResult:
        # Append --junitxml if not already present, so we can parse structured
        # results regardless of what the task author wrote in task.yaml.
        junit_path = handle.working_dir / JUNIT_FILENAME
        command = test_command
        if "--junitxml" not in command:
            command = f"{command} --junitxml={JUNIT_FILENAME}"

        result: CommandResult = sandbox.execute(handle, command, timeout_seconds)

        parsed = self._parse_junit(junit_path)

        return TestExecutionResult(
            command=result.command,
            exit_code=result.exit_code,
            stdout=result.stdout,
            stderr=result.stderr,
            duration_seconds=result.duration_seconds,
            timed_out=result.timed_out,
            **parsed,
        )

    @staticmethod
    def _parse_junit(junit_path: Path) -> dict:
        if not junit_path.is_file():
            return {
                "tests_total": 0, "tests_passed": 0, "tests_failed": 0,
                "tests_skipped": 0, "tests_errored": 0, "parsed_ok": False,
                "junit_raw": None,
            }
        try:
            raw = junit_path.read_text()
            root = ET.fromstring(raw)
            # junit xml can have a <testsuites> wrapper or a single <testsuite>
            suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))

            total = failed = skipped = errored = 0
            for suite in suites:
                total += int(suite.attrib.get("tests", 0))
                failed += int(suite.attrib.get("failures", 0))
                skipped += int(suite.attrib.get("skipped", 0))
                errored += int(suite.attrib.get("errors", 0))

            passed = max(total - failed - skipped - errored, 0)

            return {
                "tests_total": total,
                "tests_passed": passed,
                "tests_failed": failed,
                "tests_skipped": skipped,
                "tests_errored": errored,
                "parsed_ok": True,
                "junit_raw": raw,
            }
        except ET.ParseError:
            return {
                "tests_total": 0, "tests_passed": 0, "tests_failed": 0,
                "tests_skipped": 0, "tests_errored": 0, "parsed_ok": False,
                "junit_raw": None,
            }
