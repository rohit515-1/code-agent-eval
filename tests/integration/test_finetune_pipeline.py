"""
Integration test for the full CPU-safe fine-tuning loop:
prepare -> LoRA train -> load checkpoint into LocalModelAgent -> evaluate
through the real harness on the held-out tasks.

This is SLOW and requires optional deps (peft, datasets) plus a one-time
model download, so it is skipped by default. Enable it explicitly with:

    CODEAGENT_RUN_FINETUNE_IT=1 pytest tests/integration/test_finetune_pipeline.py

Run it in its OWN process (i.e. select this file directly, as above) rather
than as part of the whole suite: it pulls in torch + transformers + a Hugging
Face Hub network round-trip, and loading those heavy native libraries into a
process that has already imported the rest of the suite can trigger a native
crash on some platforms (observed on Windows). Kept separate and opt-in for
exactly that reason.

It uses configs/finetune_tiny.yaml (sshleifer/tiny-gpt2, ~2MB) so when enabled
it runs in seconds on CPU. The tiny model won't actually fix bugs - the test
asserts the pipeline runs end to end and produces a scored run, not that the
model passes tasks.
"""
import json
import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TINY_CONFIG = REPO_ROOT / "configs" / "finetune_tiny.yaml"
HELDOUT_DIR = REPO_ROOT / "tasks" / "benchmark" / "heldout"

RUN_IT = os.environ.get("CODEAGENT_RUN_FINETUNE_IT") == "1"


def _deps_available() -> bool:
    import importlib.util as u
    return all(u.find_spec(m) for m in ("torch", "transformers", "peft", "datasets"))


pytestmark = pytest.mark.skipif(
    not (RUN_IT and _deps_available()),
    reason="Set CODEAGENT_RUN_FINETUNE_IT=1 and install .[finetune] to run the "
           "slow train->evaluate loop (downloads a tiny model).",
)


def _make_dataset(tmp_path: Path) -> Path:
    """Build a small dataset JSONL in the builder's output format."""
    records = []
    for i in range(4):
        records.append({
            "task_id": f"train_task_{i}",
            "instruction": f"Fix bug number {i} in the module.",
            "repository_context": f"--- FILE: src/mod{i}.py ---\ndef f():\n    return 0\n",
            "solution_patch": f"diff --git a/src/mod{i}.py b/src/mod{i}.py\n+    return {i}\n",
            "tests_passed": 3,
            "validation_status": "PASS",
        })
    path = tmp_path / "dataset.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return path


def test_prepare_train_evaluate_end_to_end(tmp_path):
    from codeagent_eval.finetune.config import load_config
    from codeagent_eval.finetune.prepare import prepare_dataset
    from codeagent_eval.finetune.train import train_lora
    from codeagent_eval.harness.runner import run_benchmark

    cfg = load_config(TINY_CONFIG)
    # Keep the checkpoint inside tmp so we don't litter the repo's checkpoints/.
    cfg.training.output_dir = str(tmp_path / "checkpoints")

    dataset_path = _make_dataset(tmp_path)
    prepared_dir = tmp_path / "prepared"

    prepare_dataset(dataset_path, prepared_dir, cfg)  # real tokenizer download
    summary = train_lora(prepared_dir, cfg, run_name="it_run")

    ckpt = Path(summary["checkpoint_dir"])
    assert (ckpt / "adapter_config.json").is_file() or (ckpt / "adapter_model.safetensors").is_file()

    # Evaluate the checkpoint through the SAME harness on the held-out tasks.
    store = run_benchmark(
        dataset_dir=HELDOUT_DIR,
        agent_name="local-model",
        runs_dir=tmp_path / "runs",
        workers=1,
        model_path=str(ckpt),
    )
    records = store.read_results()
    assert len(records) == 3  # three held-out tasks
    # We don't assert PASS (tiny model can't fix bugs) - just that every task
    # was scored with a valid taxonomy category and nothing crashed the harness.
    assert all(r["category"] for r in records)
    assert store.summary_path.is_file()
