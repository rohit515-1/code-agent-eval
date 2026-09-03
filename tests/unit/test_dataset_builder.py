"""
Unit tests for the dataset builder: filtering, example format, determinism,
and split leakage prevention.

Everything runs off synthetic run/task fixtures written into tmp_path, so no
real evaluation or Docker is needed.
"""
import json
import textwrap
from pathlib import Path

import pytest

from codeagent_eval.dataset.builder import (
    DatasetBuildError,
    TrainingExample,
    assert_no_leakage,
    build_dataset_from_run,
    build_examples,
    normalize_description,
    split_dataset,
    write_dataset,
)


# --- fixtures --------------------------------------------------------------

def _write_task(dataset_dir: Path, task_id: str, description: str) -> None:
    task_dir = dataset_dir / task_id
    (task_dir / "repository" / "src").mkdir(parents=True)
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "repository" / "src" / "mod.py").write_text("def f():\n    return 0\n")
    (task_dir / "tests" / "test_mod.py").write_text("def test_f():\n    assert True\n")
    (task_dir / "task.yaml").write_text(textwrap.dedent(f"""\
        id: {task_id}
        description: |
          {description}
        repository:
          path: repository/
        tests:
          command: pytest -q
          path: tests/
        """))


def _make_run(
    tmp_path: Path,
    records: list[dict],
    dataset_dir: Path,
) -> tuple[Path, str]:
    """Create experiments/runs/<run_id>/ with config.json + results.jsonl."""
    runs_dir = tmp_path / "runs"
    run_id = "2026-01-01_00-00-00_mock"
    run_dir = runs_dir / run_id
    (run_dir / "logs").mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps({
        "run_id": run_id,
        "agent": "mock",
        "dataset_dir": str(dataset_dir),
        "task_ids": [r["task_id"] for r in records],
    }))
    with open(run_dir / "results.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return runs_dir, run_id


def _record(task_id: str, category: str = "PASS", diff: str | None = None, tests_passed: int = 3) -> dict:
    return {
        "task_id": task_id,
        "category": category,
        "tests_total": 3,
        "tests_passed": tests_passed,
        "tests_failed": 0 if category == "PASS" else 3,
        "tests_skipped": 0,
        "duration_seconds": 1.0,
        "patch_size_bytes": 10,
        "files_changed": ["src/mod.py"],
        "agent_iterations": 1,
        "agent_output": "",
        "diff": diff if diff is not None else f"diff --git a/src/mod.py b/src/mod.py\n+# fix for {task_id}\n",
        "error": None,
        "extra": {},
    }


# --- filtering -------------------------------------------------------------

def test_only_passing_filters_out_non_pass(tmp_path):
    dataset_dir = tmp_path / "tasks"
    _write_task(dataset_dir, "task_a", "fix add")
    _write_task(dataset_dir, "task_b", "fix parens")
    runs_dir, run_id = _make_run(tmp_path, [
        _record("task_a", "PASS"),
        _record("task_b", "TEST_FAILURE"),
    ], dataset_dir)

    examples = build_examples((runs_dir / run_id), only_passing=True)
    assert [e.task_id for e in examples] == ["task_a"]
    assert examples[0].validation_status == "PASS"


def test_include_all_keeps_non_pass_records(tmp_path):
    dataset_dir = tmp_path / "tasks"
    _write_task(dataset_dir, "task_a", "fix add")
    _write_task(dataset_dir, "task_b", "fix parens")
    runs_dir, run_id = _make_run(tmp_path, [
        _record("task_a", "PASS"),
        _record("task_b", "TEST_FAILURE"),
    ], dataset_dir)

    examples = build_examples((runs_dir / run_id), only_passing=False)
    assert {e.task_id for e in examples} == {"task_a", "task_b"}
    statuses = {e.task_id: e.validation_status for e in examples}
    assert statuses["task_b"] == "TEST_FAILURE"


def test_records_with_empty_diff_are_skipped(tmp_path):
    dataset_dir = tmp_path / "tasks"
    _write_task(dataset_dir, "task_a", "fix add")
    runs_dir, run_id = _make_run(tmp_path, [
        _record("task_a", "PASS", diff="   "),  # whitespace-only → nothing to learn
    ], dataset_dir)

    examples = build_examples((runs_dir / run_id), only_passing=True)
    assert examples == []


# --- example format --------------------------------------------------------

def test_example_has_required_spec_fields(tmp_path):
    dataset_dir = tmp_path / "tasks"
    _write_task(dataset_dir, "task_a", "Fix the add function so tests pass.")
    runs_dir, run_id = _make_run(tmp_path, [_record("task_a", "PASS", tests_passed=3)], dataset_dir)

    examples = build_examples((runs_dir / run_id), only_passing=True)
    assert len(examples) == 1
    ex = examples[0]

    # Exactly the spec's fields, no more.
    assert set(vars(ex).keys()) == {
        "task_id", "instruction", "repository_context",
        "solution_patch", "tests_passed", "validation_status",
    }
    assert ex.task_id == "task_a"
    assert "Fix the add function" in ex.instruction
    assert "--- FILE: src/mod.py ---" in ex.repository_context
    assert ex.solution_patch.startswith("diff --git")
    assert ex.tests_passed == 3
    assert ex.validation_status == "PASS"


def test_written_jsonl_round_trips_and_is_sorted(tmp_path):
    examples = [
        TrainingExample("task_b", "b", "ctx_b", "patch_b", 1, "PASS"),
        TrainingExample("task_a", "a", "ctx_a", "patch_a", 2, "PASS"),
    ]
    # write_dataset writes in the order given; build_examples pre-sorts. Here
    # we assert the file is valid JSONL with the exact spec keys per line.
    out = write_dataset(examples, tmp_path / "datasets", timestamp="T")
    assert out.name == "v1_T.jsonl"
    lines = out.read_text().splitlines()
    assert len(lines) == 2
    for line in lines:
        rec = json.loads(line)
        assert set(rec.keys()) == {
            "task_id", "instruction", "repository_context",
            "solution_patch", "tests_passed", "validation_status",
        }


# --- determinism -----------------------------------------------------------

def test_build_is_deterministic_across_runs(tmp_path):
    dataset_dir = tmp_path / "tasks"
    _write_task(dataset_dir, "task_a", "fix add")
    _write_task(dataset_dir, "task_b", "fix parens")
    # Records intentionally out of task-id order to prove sorting.
    runs_dir, run_id = _make_run(tmp_path, [
        _record("task_b", "PASS"),
        _record("task_a", "PASS"),
    ], dataset_dir)

    first = build_examples((runs_dir / run_id), only_passing=True)
    second = build_examples((runs_dir / run_id), only_passing=True)

    # Deterministic ordering (sorted by task_id) and identical contents.
    assert [e.task_id for e in first] == ["task_a", "task_b"]
    assert first == second

    # And the written file contents are byte-identical for the same timestamp.
    p1 = write_dataset(first, tmp_path / "d1", timestamp="T")
    p2 = write_dataset(second, tmp_path / "d2", timestamp="T")
    assert p1.read_bytes() == p2.read_bytes()


# --- splitting & leakage prevention ---------------------------------------

def _examples_with_descriptions(descriptions: list[tuple[str, str]]) -> list[TrainingExample]:
    return [
        TrainingExample(tid, desc, f"ctx_{tid}", f"patch_{tid}", 1, "PASS")
        for tid, desc in descriptions
    ]


def test_split_ratios_are_respected_on_larger_set():
    examples = _examples_with_descriptions([(f"task_{i:02d}", f"unique task {i}") for i in range(20)])
    splits = split_dataset(examples, ratios=(0.70, 0.15, 0.15))
    total = sum(len(v) for v in splits.values())
    assert total == 20
    # 70/15/15 of 20 with greedy whole-unit fill (each task unique → 1 per unit).
    assert len(splits["train"]) == 14
    assert len(splits["val"]) == 3
    assert len(splits["heldout"]) == 3
    assert_no_leakage(splits)


def test_near_duplicate_tasks_do_not_leak_across_splits():
    # Two tasks share the SAME description modulo whitespace/case — they must
    # never land in different splits.
    dupes = [
        ("task_dup_1", "Fix   the ADD function so tests pass."),
        ("task_dup_2", "fix the add function so tests   pass."),
    ]
    others = [(f"task_{i:02d}", f"distinct task number {i}") for i in range(18)]
    examples = _examples_with_descriptions(others + dupes)

    splits = split_dataset(examples)
    # This is the core guarantee — raises if the dup pair straddles splits.
    assert_no_leakage(splits)

    # Explicitly confirm both duplicates are in the same split.
    location = {}
    for name, exs in splits.items():
        for ex in exs:
            location[ex.task_id] = name
    assert location["task_dup_1"] == location["task_dup_2"]


def test_split_is_deterministic():
    examples = _examples_with_descriptions([(f"task_{i:02d}", f"task {i}") for i in range(12)])
    a = split_dataset(examples)
    b = split_dataset(examples)
    assert {k: [e.task_id for e in v] for k, v in a.items()} == \
           {k: [e.task_id for e in v] for k, v in b.items()}


def test_split_is_order_independent():
    descs = [(f"task_{i:02d}", f"task {i}") for i in range(12)]
    forward = _examples_with_descriptions(descs)
    reversed_ = _examples_with_descriptions(list(reversed(descs)))
    a = split_dataset(forward)
    b = split_dataset(reversed_)
    # Same membership per split regardless of input order.
    assert {k: sorted(e.task_id for e in v) for k, v in a.items()} == \
           {k: sorted(e.task_id for e in v) for k, v in b.items()}


def test_assert_no_leakage_detects_injected_leak():
    ex1 = TrainingExample("t1", "same description", "c", "p", 1, "PASS")
    ex2 = TrainingExample("t2", "same   DESCRIPTION", "c", "p", 1, "PASS")  # normalizes equal
    leaked = {"train": [ex1], "val": [], "heldout": [ex2]}
    with pytest.raises(DatasetBuildError):
        assert_no_leakage(leaked)


def test_ratios_must_sum_to_one():
    with pytest.raises(ValueError):
        split_dataset(_examples_with_descriptions([("t1", "x")]), ratios=(0.5, 0.4, 0.4))


def test_normalize_description_collapses_whitespace_and_case():
    assert normalize_description("  Fix   THE\n add  ") == "fix the add"


# --- top-level orchestration ----------------------------------------------

def test_build_dataset_from_run_writes_dataset_and_splits(tmp_path):
    dataset_dir = tmp_path / "tasks"
    _write_task(dataset_dir, "task_a", "fix add")
    _write_task(dataset_dir, "task_b", "fix parens")
    runs_dir, run_id = _make_run(tmp_path, [
        _record("task_a", "PASS"),
        _record("task_b", "PASS"),
    ], dataset_dir)

    summary = build_dataset_from_run(
        runs_dir=runs_dir,
        run_id=run_id,
        datasets_dir=tmp_path / "datasets",
        only_passing=True,
        timestamp="20260101_000000",
    )
    assert summary["num_examples"] == 2
    assert Path(summary["dataset_path"]).is_file()
    assert sum(summary["splits"].values()) == 2
    for path in summary["split_paths"].values():
        assert Path(path).exists()


def test_build_dataset_from_run_errors_when_no_examples(tmp_path):
    dataset_dir = tmp_path / "tasks"
    _write_task(dataset_dir, "task_a", "fix add")
    runs_dir, run_id = _make_run(tmp_path, [
        _record("task_a", "TEST_FAILURE"),
    ], dataset_dir)

    with pytest.raises(DatasetBuildError):
        build_dataset_from_run(
            runs_dir=runs_dir,
            run_id=run_id,
            datasets_dir=tmp_path / "datasets",
            only_passing=True,
            timestamp="T",
        )
