"""
Task loading and validation.

Responsible for turning a directory on disk into a validated Task object,
and for discovering all tasks under a dataset directory (e.g. tasks/benchmark).
"""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from codeagent_eval.tasks.schema import Task, TaskValidationError


class TaskLoader:
    TASK_FILE_NAME = "task.yaml"

    @classmethod
    def load(cls, task_dir: Path) -> Task:
        """Load and validate a single task from its directory."""
        task_dir = Path(task_dir).resolve()
        task_file = task_dir / cls.TASK_FILE_NAME

        if not task_dir.is_dir():
            raise TaskValidationError(f"Task directory does not exist: {task_dir}")
        if not task_file.is_file():
            raise TaskValidationError(f"Missing {cls.TASK_FILE_NAME} in {task_dir}")

        try:
            raw = yaml.safe_load(task_file.read_text()) or {}
        except yaml.YAMLError as e:
            raise TaskValidationError(f"Invalid YAML in {task_file}: {e}") from e

        try:
            task = Task(**raw)
        except ValidationError as e:
            raise TaskValidationError(f"Schema validation failed for {task_file}:\n{e}") from e

        task.task_dir = task_dir

        # Filesystem-level checks beyond schema validation.
        repo_path = task.repository_path()
        tests_path = task.tests_path()
        if not repo_path.is_dir():
            raise TaskValidationError(f"Task '{task.id}': repository path missing: {repo_path}")
        if not tests_path.is_dir():
            raise TaskValidationError(f"Task '{task.id}': tests path missing: {tests_path}")

        return task

    # Subdirectory name that holds held-out tasks. These are excluded from a
    # normal dataset scan so the main benchmark and any training-data build
    # never see them; they are only discovered when the caller points the
    # dataset path *at* the held-out directory (e.g. tasks/benchmark/heldout).
    HELDOUT_DIR_NAME = "heldout"

    @classmethod
    def discover(cls, dataset_dir: Path) -> list[Path]:
        """Find all task directories (any subdirectory containing task.yaml).

        Held-out tasks (under a `heldout/` subdirectory) are excluded unless
        the scan root is itself inside a held-out directory, so evaluating
        `tasks/benchmark` never accidentally includes the honest held-out set
        used for base-vs-finetuned comparison.
        """
        dataset_dir = Path(dataset_dir).resolve()
        if not dataset_dir.is_dir():
            raise TaskValidationError(f"Dataset directory does not exist: {dataset_dir}")

        scanning_heldout = cls.HELDOUT_DIR_NAME in dataset_dir.parts

        task_dirs = []
        for task_file in dataset_dir.rglob(cls.TASK_FILE_NAME):
            task_dir = task_file.parent
            if not scanning_heldout:
                rel_parts = task_dir.relative_to(dataset_dir).parts
                if cls.HELDOUT_DIR_NAME in rel_parts:
                    continue
            task_dirs.append(task_dir)
        return sorted(task_dirs)

    @classmethod
    def load_dataset(cls, dataset_dir: Path) -> list[Task]:
        """Load and validate every task under a dataset directory.

        A single malformed task raises TaskValidationError with enough
        context to identify it; callers running `task validate` on a whole
        dataset should catch per-task to report all errors at once.
        """
        tasks = []
        for task_dir in cls.discover(dataset_dir):
            tasks.append(cls.load(task_dir))
        return tasks
