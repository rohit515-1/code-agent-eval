"""
Failure taxonomy. Keeping infrastructure failures separate from model
(agent) failures is important for meaningful benchmark statistics.
"""
from __future__ import annotations

from enum import Enum


class FailureCategory(str, Enum):
    PASS = "PASS"
    PARTIAL_SUCCESS = "PARTIAL_SUCCESS"
    TEST_FAILURE = "TEST_FAILURE"
    BUILD_FAILURE = "BUILD_FAILURE"
    DEPENDENCY_FAILURE = "DEPENDENCY_FAILURE"
    TIMEOUT = "TIMEOUT"
    PATCH_FAILURE = "PATCH_FAILURE"
    AGENT_FAILURE = "AGENT_FAILURE"
    INFRASTRUCTURE_FAILURE = "INFRASTRUCTURE_FAILURE"
    UNKNOWN_FAILURE = "UNKNOWN_FAILURE"

    @property
    def is_success_like(self) -> bool:
        return self in (FailureCategory.PASS, FailureCategory.PARTIAL_SUCCESS)
