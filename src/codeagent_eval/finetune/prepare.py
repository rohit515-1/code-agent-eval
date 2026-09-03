"""
Dataset preparation for fine-tuning.

Takes a dataset JSONL produced by `codeagent dataset build` (records with
`task_id`, `instruction`, `repository_context`, `solution_patch`,
`tests_passed`, `validation_status`), formats each into a supervised
prompt/completion pair, tokenizes it, splits into train/val (reusing the
dataset builder's leakage-safe split logic), and writes the prepared,
tokenized dataset to disk.

The prompt mirrors what LocalModelAgent sends at inference time, so the model
is trained on inputs shaped like the ones it will see during evaluation. The
completion is the recorded solution patch — i.e. the model learns to produce
the fix.

Everything except the actual tokenizer load is import-light so unit tests can
exercise formatting/splitting without transformers installed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from codeagent_eval.dataset.builder import TrainingExample, split_dataset
from codeagent_eval.finetune.config import FinetuneConfig

# Kept consistent with agents.file_map_agent.SYSTEM_PROMPT phrasing so train
# and inference prompts match. Imported lazily-safe (no heavy deps).
from codeagent_eval.agents.file_map_agent import SYSTEM_PROMPT


class PrepareError(Exception):
    pass


@dataclass
class FormattedExample:
    task_id: str
    prompt: str
    completion: str
    text: str  # prompt + completion, the full supervised sequence


def load_dataset_jsonl(path: Path) -> list[TrainingExample]:
    """Read a dataset-builder JSONL back into TrainingExample objects."""
    path = Path(path)
    if not path.is_file():
        raise PrepareError(f"Dataset file not found: {path}")
    examples: list[TrainingExample] = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise PrepareError(f"Malformed JSON on line {i} of {path}: {e}") from e
            try:
                examples.append(TrainingExample(
                    task_id=rec["task_id"],
                    instruction=rec["instruction"],
                    repository_context=rec["repository_context"],
                    solution_patch=rec["solution_patch"],
                    tests_passed=int(rec.get("tests_passed", 0)),
                    validation_status=rec.get("validation_status", "UNKNOWN"),
                ))
            except KeyError as e:
                raise PrepareError(
                    f"Line {i} of {path} is missing required field {e}"
                ) from e
    if not examples:
        raise PrepareError(f"No examples found in {path}")
    return examples


def format_example(example: TrainingExample) -> FormattedExample:
    """Build the supervised prompt/completion text for one example.

    The prompt matches LocalModelAgent._complete()'s composition so the model
    trains on inference-shaped inputs; the completion is the solution patch.
    """
    user_prompt = (
        f"TASK DESCRIPTION:\n{example.instruction}\n\n"
        f"REPOSITORY CONTENTS:\n{example.repository_context}\n"
    )
    prompt = f"{SYSTEM_PROMPT}\n\n{user_prompt}\n\nSOLUTION PATCH:\n"
    completion = example.solution_patch
    return FormattedExample(
        task_id=example.task_id,
        prompt=prompt,
        completion=completion,
        text=prompt + completion,
    )


def prepare_dataset(
    dataset_path: Path,
    output_dir: Path,
    config: FinetuneConfig,
    tokenizer=None,
) -> dict:
    """Format, split, tokenize, and persist a dataset for fine-tuning.

    Args:
        dataset_path: a `codeagent dataset build` JSONL.
        output_dir: directory to write the prepared dataset into.
        config: fine-tuning config (model name, split ratios, max_seq_length).
        tokenizer: optional pre-loaded tokenizer (injected by tests). If None,
            the model's tokenizer is loaded from config.model.name.

    Writes:
        <output_dir>/train.jsonl, val.jsonl  — formatted text records
        <output_dir>/train.tokenized.jsonl, val.tokenized.jsonl — input_ids
        <output_dir>/prepare_summary.json

    Returns a summary dict.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    examples = load_dataset_jsonl(dataset_path)

    # Reuse the leakage-safe splitter. We only need train/val here (held-out is
    # evaluated separately via real tasks), so fold "heldout" into val to keep
    # every example usable while preserving the no-duplicate-across-splits
    # guarantee: the third bucket simply joins val.
    ratios = (config.split.train, config.split.val, 0.0)
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise PrepareError(
            f"split.train + split.val must sum to 1.0, got {config.split.train} + {config.split.val}"
        )
    splits = split_dataset(examples, ratios=ratios)
    train_examples = splits["train"]
    val_examples = splits["val"] + splits["heldout"]

    if tokenizer is None:
        tokenizer = _load_tokenizer(config)

    max_len = config.model.max_seq_length

    def _write_split(name: str, exs: list[TrainingExample]) -> int:
        formatted = [format_example(e) for e in exs]
        text_path = output_dir / f"{name}.jsonl"
        tok_path = output_dir / f"{name}.tokenized.jsonl"
        with open(text_path, "w", encoding="utf-8") as tf, \
             open(tok_path, "w", encoding="utf-8") as kf:
            for fx in formatted:
                tf.write(json.dumps({
                    "task_id": fx.task_id,
                    "prompt": fx.prompt,
                    "completion": fx.completion,
                    "text": fx.text,
                }, ensure_ascii=False) + "\n")
                enc = tokenizer(fx.text, truncation=True, max_length=max_len)
                input_ids = list(enc["input_ids"])
                kf.write(json.dumps({
                    "task_id": fx.task_id,
                    "input_ids": input_ids,
                    "num_tokens": len(input_ids),
                }) + "\n")
        return len(formatted)

    n_train = _write_split("train", train_examples)
    n_val = _write_split("val", val_examples)

    summary = {
        "dataset_path": str(dataset_path),
        "output_dir": str(output_dir),
        "model": config.model.name,
        "max_seq_length": max_len,
        "num_examples": len(examples),
        "num_train": n_train,
        "num_val": n_val,
        "split_ratios": {"train": config.split.train, "val": config.split.val},
    }
    (output_dir / "prepare_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _load_tokenizer(config: FinetuneConfig):
    try:
        from transformers import AutoTokenizer
    except ImportError as e:
        raise PrepareError(
            "transformers not installed. Run: pip install -e \".[finetune]\""
        ) from e
    tok = AutoTokenizer.from_pretrained(
        config.model.name, trust_remote_code=config.model.trust_remote_code
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok
