import textwrap
from pathlib import Path

import pytest

from codeagent_eval.tasks.loader import TaskLoader
from codeagent_eval.tasks.schema import Task, TaskValidationError


def _write_minimal_task(tmp_path: Path, task_id: str = "task_x", extra_yaml: str = "") -> Path:
    task_dir = tmp_path / task_id
    (task_dir / "repository").mkdir(parents=True)
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "repository" / "main.py").write_text("x = 1\n")
    (task_dir / "tests" / "test_main.py").write_text("def test_ok():\n    assert True\n")

    yaml_content = f"""
    id: {task_id}
    description: "a test task"
    {extra_yaml}
    """
    (task_dir / "task.yaml").write_text(textwrap.dedent(yaml_content))
    return task_dir


def test_load_valid_task(tmp_path):
    task_dir = _write_minimal_task(tmp_path)
    task = TaskLoader.load(task_dir)
    assert task.id == "task_x"
    assert task.category.value == "bug_fix"  # default
    assert task.repository_path().is_dir()


def test_missing_task_yaml_raises(tmp_path):
    empty_dir = tmp_path / "no_task"
    empty_dir.mkdir()
    with pytest.raises(TaskValidationError):
        TaskLoader.load(empty_dir)


def test_missing_repository_dir_raises(tmp_path):
    task_dir = tmp_path / "bad_task"
    task_dir.mkdir()
    (task_dir / "tests").mkdir()
    (task_dir / "task.yaml").write_text("id: bad_task\ndescription: 'x'\n")
    with pytest.raises(TaskValidationError):
        TaskLoader.load(task_dir)


def test_invalid_id_rejected():
    with pytest.raises(Exception):
        Task(id="bad id with spaces", description="x")


def test_negative_timeout_rejected():
    with pytest.raises(Exception):
        Task(id="task_x", description="x", timeout_seconds=-5)


def test_discover_finds_multiple_tasks(tmp_path):
    _write_minimal_task(tmp_path, "task_a")
    _write_minimal_task(tmp_path, "task_b")
    found = TaskLoader.discover(tmp_path)
    assert len(found) == 2
