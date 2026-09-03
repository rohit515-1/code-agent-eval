"""
Unit tests for the fine-tuning config loader and the dataset preparation
step (formatting, tokenization, train/val split). A fake tokenizer is
injected so these run without transformers or any model download.
"""
import json
from pathlib import Path

import pytest

from codeagent_eval.dataset.builder import TrainingExample
from codeagent_eval.finetune.config import FinetuneConfigError, load_config
from codeagent_eval.finetune.prepare import (
    PrepareError,
    format_example,
    load_dataset_jsonl,
    prepare_dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "finetune_default.yaml"
TINY_CONFIG = REPO_ROOT / "configs" / "finetune_tiny.yaml"


class FakeTokenizer:
    """A whitespace tokenizer with a stable vocab. Enough to exercise the
    prepare path (produces integer input_ids, respects truncation) without
    downloading a real tokenizer."""

    def __init__(self):
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"

    def __call__(self, text, truncation=False, max_length=None):
        ids = [(abs(hash(tok)) % 30000) for tok in text.split()]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids}


def _dataset_file(tmp_path: Path, records: list[dict]) -> Path:
    path = tmp_path / "dataset.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return path


def _example_record(task_id: str, instruction: str, patch: str = "diff --git ...\n+fix\n") -> dict:
    return {
        "task_id": task_id,
        "instruction": instruction,
        "repository_context": f"--- FILE: src/{task_id}.py ---\ncode here\n",
        "solution_patch": patch,
        "tests_passed": 3,
        "validation_status": "PASS",
    }


# --- config loading --------------------------------------------------------

def test_load_default_config():
    cfg = load_config(DEFAULT_CONFIG)
    assert cfg.model.name  # non-empty
    assert cfg.lora.r > 0
    assert 0.0 < cfg.split.train < 1.0
    assert cfg.training.force_cpu is True  # CPU-safe by default


def test_load_tiny_config_targets_gpt2():
    cfg = load_config(TINY_CONFIG)
    assert "tiny" in cfg.model.name
    assert cfg.lora.target_modules == ["c_attn"]


def test_missing_config_raises():
    with pytest.raises(FinetuneConfigError):
        load_config("configs/does_not_exist.yaml")


# --- formatting ------------------------------------------------------------

def test_format_example_prompt_and_completion():
    ex = TrainingExample(
        task_id="t1",
        instruction="Fix the bug.",
        repository_context="--- FILE: a.py ---\nx = 1\n",
        solution_patch="diff --git a/a.py b/a.py\n+x = 2\n",
        tests_passed=2,
        validation_status="PASS",
    )
    fx = format_example(ex)
    assert "Fix the bug." in fx.prompt
    assert "REPOSITORY CONTENTS:" in fx.prompt
    assert fx.completion == ex.solution_patch
    assert fx.text == fx.prompt + fx.completion


# --- loading ---------------------------------------------------------------

def test_load_dataset_jsonl_roundtrip(tmp_path):
    path = _dataset_file(tmp_path, [_example_record("t1", "a"), _example_record("t2", "b")])
    examples = load_dataset_jsonl(path)
    assert [e.task_id for e in examples] == ["t1", "t2"]


def test_load_dataset_missing_field_errors(tmp_path):
    bad = {"task_id": "t1", "instruction": "a"}  # missing solution_patch etc.
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(bad) + "\n")
    with pytest.raises(PrepareError):
        load_dataset_jsonl(path)


def test_empty_dataset_errors(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    with pytest.raises(PrepareError):
        load_dataset_jsonl(path)


# --- prepare (tokenize + split) -------------------------------------------

def test_prepare_writes_splits_and_tokenizes(tmp_path):
    records = [_example_record(f"t{i}", f"unique instruction number {i}") for i in range(10)]
    path = _dataset_file(tmp_path, records)
    cfg = load_config(TINY_CONFIG)  # split 0.75/0.25

    out = tmp_path / "prepared"
    summary = prepare_dataset(path, out, cfg, tokenizer=FakeTokenizer())

    assert summary["num_examples"] == 10
    assert summary["num_train"] + summary["num_val"] == 10
    # tiny config splits 0.75/0.25 -> 7 or 8 train (greedy whole-unit fill).
    assert summary["num_train"] >= 7

    for name in ("train", "val"):
        assert (out / f"{name}.jsonl").is_file()
        tok_path = out / f"{name}.tokenized.jsonl"
        assert tok_path.is_file()
        for line in tok_path.read_text().splitlines():
            rec = json.loads(line)
            assert isinstance(rec["input_ids"], list)
            assert all(isinstance(t, int) for t in rec["input_ids"])
            # truncation honored max_seq_length
            assert len(rec["input_ids"]) <= cfg.model.max_seq_length
    assert (out / "prepare_summary.json").is_file()


def test_prepare_is_deterministic(tmp_path):
    records = [_example_record(f"t{i}", f"task {i}") for i in range(8)]
    path = _dataset_file(tmp_path, records)
    cfg = load_config(TINY_CONFIG)

    s1 = prepare_dataset(path, tmp_path / "p1", cfg, tokenizer=FakeTokenizer())
    s2 = prepare_dataset(path, tmp_path / "p2", cfg, tokenizer=FakeTokenizer())

    # Same split sizes and same train.jsonl text contents across runs.
    assert s1["num_train"] == s2["num_train"]
    assert (tmp_path / "p1" / "train.jsonl").read_text() == \
           (tmp_path / "p2" / "train.jsonl").read_text()


def test_prepare_no_leakage_across_train_val(tmp_path):
    # Two near-identical instructions (whitespace/case only) must not straddle
    # the train/val boundary - reuses the builder's leakage-safe splitter.
    records = [_example_record(f"t{i}", f"distinct task {i}") for i in range(8)]
    records.append(_example_record("dup_a", "Fix   THE Bug now."))
    records.append(_example_record("dup_b", "fix the bug now."))
    path = _dataset_file(tmp_path, records)
    cfg = load_config(TINY_CONFIG)

    out = tmp_path / "prepared"
    prepare_dataset(path, out, cfg, tokenizer=FakeTokenizer())

    def task_ids(name):
        return {
            json.loads(l)["task_id"]
            for l in (out / f"{name}.jsonl").read_text().splitlines()
        }

    train_ids, val_ids = task_ids("train"), task_ids("val")
    # dup_a and dup_b are the same normalized description -> same split.
    dup_in_train = {"dup_a", "dup_b"} <= train_ids
    dup_in_val = {"dup_a", "dup_b"} <= val_ids
    assert dup_in_train or dup_in_val
    assert not (train_ids & val_ids)  # no task in both


def test_prepare_split_ratios_must_sum_to_one(tmp_path):
    path = _dataset_file(tmp_path, [_example_record("t1", "a")])
    cfg = load_config(TINY_CONFIG)
    cfg.split.train = 0.5
    cfg.split.val = 0.4  # sums to 0.9
    with pytest.raises(PrepareError):
        prepare_dataset(path, tmp_path / "out", cfg, tokenizer=FakeTokenizer())
