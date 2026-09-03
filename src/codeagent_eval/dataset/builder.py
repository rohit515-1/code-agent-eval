"""
Dataset builder.

Turns a completed evaluation run into a fine-tuning dataset of validated
(task, solution) pairs. Each training example has the shape agreed in the
spec:

    {
        "task_id":            str,
        "instruction":        str,   # the task description the agent was given
        "repository_context": str,   # the (pre-fix) repository the agent saw
        "solution_patch":     str,   # the unified diff that made tests pass
        "tests_passed":       int,   # number of tests that passed
        "validation_status":  str,   # the harness failure-taxonomy category (e.g. PASS)
    }

Only records the harness independently validated as PASS are included by
default (`only_passing=True`); `only_passing=False` keeps every record
(useful for error analysis / partial-credit experiments). The output is a
versioned JSONL file under `datasets/` and is **deterministic** given the
same input run: records are emitted in a stable, sorted order and no
wall-clock or randomness enters the example contents.

Train/val/held-out splitting lives in `split_dataset()` and includes a
near-duplicate safeguard so the same (or near-identical) task can't land in
both the training set and the held-out set — see the README "Design
decisions" section.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from codeagent_eval.results.store import RunStore
from codeagent_eval.tasks.loader import TaskLoader
from codeagent_eval.tasks.schema import Task

PASS_STATUS = "PASS"

# Files/dirs we never surface in repository_context (VCS internals, caches,
# junit output). Mirrors APIAgent's ignore list so the context we train on
# matches what a real agent would have been shown.
IGNORED_PARTS = {".git", "__pycache__", "codeagent_junit_report.xml", ".pytest_cache"}
MAX_CONTEXT_CHARS = 60_000


class DatasetBuildError(Exception):
    pass


@dataclass
class TrainingExample:
    task_id: str
    instruction: str
    repository_context: str
    solution_patch: str
    tests_passed: int
    validation_status: str


# --- repository context rendering -----------------------------------------

def render_repository_context(task: Task, max_chars: int = MAX_CONTEXT_CHARS) -> str:
    """Render the task's (pre-fix) repository as a deterministic text blob.

    Files are concatenated in sorted relative-path order so the output is
    identical across runs and platforms. This is the same "--- FILE: path ---"
    framing the APIAgent shows a live model, so a model fine-tuned on this
    context sees inputs shaped like inference-time inputs.
    """
    repo_root = task.repository_path()
    chunks: list[str] = []
    total = 0
    for path in sorted(repo_root.rglob("*"), key=lambda p: p.relative_to(repo_root).as_posix()):
        if not path.is_file():
            continue
        if any(part in IGNORED_PARTS for part in path.parts):
            continue
        try:
            text = path.read_text(errors="ignore")
        except (UnicodeDecodeError, OSError):
            continue
        rel = path.relative_to(repo_root).as_posix()
        chunk = f"--- FILE: {rel} ---\n{text}\n"
        if total + len(chunk) > max_chars:
            break
        chunks.append(chunk)
        total += len(chunk)
    return "\n".join(chunks)


# --- example construction --------------------------------------------------

def build_examples(
    run_dir: Path,
    only_passing: bool = True,
) -> list[TrainingExample]:
    """Build training examples from a run directory, deterministically.

    Reloads the run's original tasks (via the dataset_dir + task_ids recorded
    in config.json) to recover each task's description and repository context,
    and pairs them with the recorded diff/patch and validation status from
    results.jsonl. Records with no captured diff are skipped (nothing to learn
    from), as are non-PASS records when only_passing is set.
    """
    config_path = run_dir / "config.json"
    results_path = run_dir / "results.jsonl"
    if not config_path.is_file():
        raise DatasetBuildError(f"Run config not found: {config_path}")
    if not results_path.is_file():
        raise DatasetBuildError(f"Run results not found: {results_path}")

    config = json.loads(config_path.read_text())
    dataset_dir = Path(config.get("dataset_dir", "tasks/benchmark"))
    tasks_by_id = _load_tasks_by_id(dataset_dir)

    with open(results_path) as f:
        records = [json.loads(line) for line in f if line.strip()]

    examples: list[TrainingExample] = []
    for rec in records:
        status = rec.get("category", "")
        if only_passing and status != PASS_STATUS:
            continue

        patch = rec.get("diff") or ""
        if not patch.strip():
            # No captured patch: nothing to train on for this record.
            continue

        task_id = rec["task_id"]
        task = tasks_by_id.get(task_id)
        if task is None:
            # Task no longer present in the dataset dir; skip rather than crash
            # so a partially-moved dataset can still produce a partial build.
            continue

        examples.append(
            TrainingExample(
                task_id=task_id,
                instruction=task.description.strip(),
                repository_context=render_repository_context(task),
                solution_patch=patch,
                tests_passed=int(rec.get("tests_passed", 0)),
                validation_status=status,
            )
        )

    # Deterministic ordering independent of results.jsonl append order or
    # thread-pool completion order.
    examples.sort(key=lambda e: e.task_id)
    return examples


def _load_tasks_by_id(dataset_dir: Path) -> dict[str, Task]:
    tasks_by_id: dict[str, Task] = {}
    try:
        for task in TaskLoader.load_dataset(dataset_dir):
            tasks_by_id[task.id] = task
    except Exception as e:  # dataset moved/renamed since the run
        raise DatasetBuildError(
            f"Could not load source tasks from '{dataset_dir}' to recover task "
            f"descriptions/context: {e}"
        ) from e
    return tasks_by_id


# --- writing ---------------------------------------------------------------

def write_dataset(
    examples: list[TrainingExample],
    datasets_dir: Path,
    timestamp: str,
    version: str = "v1",
) -> Path:
    """Write examples to datasets/<version>_<timestamp>.jsonl and return path.

    The file contents are fully determined by `examples` (already sorted); the
    timestamp only affects the filename, so two builds of the same run produce
    byte-identical file *contents*.
    """
    datasets_dir = Path(datasets_dir)
    datasets_dir.mkdir(parents=True, exist_ok=True)
    out_path = datasets_dir / f"{version}_{timestamp}.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(asdict(ex), ensure_ascii=False, sort_keys=True) + "\n")
    return out_path


# --- splitting with near-duplicate leakage prevention ----------------------

def normalize_description(text: str) -> str:
    """Normalize a task description for near-duplicate detection.

    Lowercases, collapses all whitespace runs to single spaces, and strips
    surrounding whitespace. This makes cosmetic edits (reflowing, casing,
    trailing spaces) hash to the same bucket, so two tasks that are the "same
    task, lightly reworded in formatting" are treated as duplicates and pinned
    to the same split.
    """
    return re.sub(r"\s+", " ", text.lower()).strip()


def _dup_key(example: TrainingExample) -> str:
    norm = normalize_description(example.instruction)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def split_dataset(
    examples: list[TrainingExample],
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> dict[str, list[TrainingExample]]:
    """Split examples into train/val/held-out with no near-duplicate leakage.

    The split is:
      1. **Grouped by a normalized-description hash** so all examples that share
         a task description (identical, or identical after whitespace/case
         normalization) form one indivisible unit. A unit is assigned to
         exactly one split — this is what prevents the same or near-identical
         task appearing in both train and held-out.
      2. **Deterministic:** units are ordered by their hash (independent of
         input order), then walked greedily, filling train up to its target
         share, then val, then held-out. No randomness or wall-clock is used,
         so the same input always yields the same split.

    Returns a dict with keys "train", "val", "heldout".
    """
    if not abs(sum(ratios) - 1.0) < 1e-9:
        raise ValueError(f"ratios must sum to 1.0, got {ratios}")
    train_r, val_r, _held_r = ratios

    # Group examples into duplicate-units keyed by normalized-description hash.
    units: dict[str, list[TrainingExample]] = {}
    for ex in examples:
        units.setdefault(_dup_key(ex), []).append(ex)

    # Stable, input-order-independent ordering of units.
    ordered_keys = sorted(units.keys())
    total = sum(len(units[k]) for k in ordered_keys)

    train_target = train_r * total
    val_target = val_r * total

    splits: dict[str, list[TrainingExample]] = {"train": [], "val": [], "heldout": []}
    train_count = val_count = 0

    for key in ordered_keys:
        unit = sorted(units[key], key=lambda e: e.task_id)
        # Greedy fill: keep whole units together to avoid cross-split leakage.
        if train_count < train_target:
            splits["train"].extend(unit)
            train_count += len(unit)
        elif val_count < val_target:
            splits["val"].extend(unit)
            val_count += len(unit)
        else:
            splits["heldout"].extend(unit)

    return splits


def assert_no_leakage(splits: dict[str, list[TrainingExample]]) -> None:
    """Raise if any normalized-description hash appears in more than one split.

    A cheap invariant check callers can run after split_dataset() to guarantee
    train/held-out isolation.
    """
    seen: dict[str, str] = {}
    for split_name, exs in splits.items():
        for ex in exs:
            key = _dup_key(ex)
            prior = seen.get(key)
            if prior is not None and prior != split_name:
                raise DatasetBuildError(
                    f"Near-duplicate task leaked across splits: task "
                    f"'{ex.task_id}' hash appears in both '{prior}' and "
                    f"'{split_name}'"
                )
            seen[key] = split_name


# --- top-level orchestration -----------------------------------------------

def build_dataset_from_run(
    runs_dir: Path,
    run_id: str,
    datasets_dir: Path,
    only_passing: bool = True,
    timestamp: str | None = None,
    write_splits: bool = True,
) -> dict:
    """Build (and write) a dataset + splits from a run. Returns a summary dict.

    `timestamp` is injected (not read from the clock) so the operation stays
    deterministic and testable; the CLI supplies a real UTC timestamp.
    """
    store = RunStore.load(runs_dir, run_id)
    examples = build_examples(store.run_dir, only_passing=only_passing)
    if not examples:
        raise DatasetBuildError(
            f"No usable examples produced from run '{run_id}' "
            f"(only_passing={only_passing}). Nothing written."
        )

    ts = timestamp or "unknown"
    dataset_path = write_dataset(examples, datasets_dir, ts)

    splits = split_dataset(examples)
    assert_no_leakage(splits)

    split_paths: dict[str, str] = {}
    if write_splits:
        for name, exs in splits.items():
            p = Path(datasets_dir) / f"v1_{ts}.{name}.jsonl"
            with open(p, "w", encoding="utf-8") as f:
                for ex in exs:
                    f.write(json.dumps(asdict(ex), ensure_ascii=False, sort_keys=True) + "\n")
            split_paths[name] = str(p)

    return {
        "run_id": run_id,
        "only_passing": only_passing,
        "num_examples": len(examples),
        "dataset_path": str(dataset_path),
        "splits": {name: len(exs) for name, exs in splits.items()},
        "split_paths": split_paths,
    }
