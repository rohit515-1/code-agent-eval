"""
Task schema definitions.

A Task is a self-contained, reproducible SWE problem: a repository snapshot,
a description, a test command, and metadata. The schema is intentionally
extensible so new task types (feature_impl, refactor, perf, etc.) can be
added without breaking existing tasks.
"""
from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator


class TaskCategory(str, Enum):
    BUG_FIX = "bug_fix"
    FEATURE_IMPLEMENTATION = "feature_implementation"
    TEST_GENERATION = "test_generation"
    REFACTORING = "refactoring"
    PERFORMANCE = "performance_improvement"
    DEBUGGING = "debugging"
    DEPENDENCY_CONFIG = "dependency_configuration"


class TaskDifficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class RepositorySpec(BaseModel):
    path: str = "repository/"


class TestSpec(BaseModel):
    command: str = "pytest -q"
    path: str = "tests/"


class TaskMetadata(BaseModel):
    bug_type: str | None = None
    expected_files: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)


class Task(BaseModel):
    id: str
    language: str = "python"
    difficulty: TaskDifficulty = TaskDifficulty.MEDIUM
    category: TaskCategory = TaskCategory.BUG_FIX
    description: str
    repository: RepositorySpec = Field(default_factory=RepositorySpec)
    tests: TestSpec = Field(default_factory=TestSpec)
    timeout_seconds: int = 120
    metadata: TaskMetadata = Field(default_factory=TaskMetadata)

    # Populated by the loader, not part of task.yaml itself.
    task_dir: Path | None = Field(default=None, exclude=True)

    @field_validator("id")
    @classmethod
    def id_must_be_slug(cls, v: str) -> str:
        if not v or not all(c.isalnum() or c in "_-" for c in v):
            raise ValueError(f"task id '{v}' must be alphanumeric with '_'/'-' only")
        return v

    @field_validator("timeout_seconds")
    @classmethod
    def timeout_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("timeout_seconds must be positive")
        return v

    def repository_path(self) -> Path:
        assert self.task_dir is not None, "task_dir not set; load task via TaskLoader"
        return self.task_dir / self.repository.path

    def tests_path(self) -> Path:
        assert self.task_dir is not None, "task_dir not set; load task via TaskLoader"
        return self.task_dir / self.tests.path

    def solution_path(self) -> Path:
        """Oracle solution directory, used only by MockAgent / dataset building.

        Never exposed to real agents during evaluation.
        """
        assert self.task_dir is not None
        return self.task_dir / "solution"


class TaskValidationError(Exception):
    """Raised when a task fails schema or filesystem validation."""
