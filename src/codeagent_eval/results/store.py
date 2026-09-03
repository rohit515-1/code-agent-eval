"""
Results store.

Every evaluation run gets a unique run_id and a directory:

    experiments/runs/<run_id>/
        config.json
        results.jsonl
        summary.json
        logs/

JSON/JSONL keeps results portable and diffable; no database dependency
is required for Phase 1.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from codeagent_eval.evaluation.evaluator import EvaluationResult


def make_run_id(agent_name: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
    safe_agent = agent_name.replace("/", "_")
    return f"{ts}_{safe_agent}"


class RunStore:
    def __init__(self, runs_dir: Path, run_id: str):
        self.run_id = run_id
        self.run_dir = Path(runs_dir) / run_id
        self.logs_dir = self.run_dir / "logs"
        self.results_path = self.run_dir / "results.jsonl"
        self.config_path = self.run_dir / "config.json"
        self.summary_path = self.run_dir / "summary.json"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def write_config(self, config: dict[str, Any]) -> None:
        self.config_path.write_text(json.dumps(config, indent=2, default=str))

    def append_result(self, result: EvaluationResult) -> None:
        record = asdict(result)
        record["category"] = result.category.value
        with open(self.results_path, "a") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def read_results(self) -> list[dict]:
        if not self.results_path.is_file():
            return []
        with open(self.results_path) as f:
            return [json.loads(line) for line in f if line.strip()]

    def write_summary(self, summary: dict[str, Any]) -> None:
        self.summary_path.write_text(json.dumps(summary, indent=2, default=str))

    @classmethod
    def load(cls, runs_dir: Path, run_id: str) -> "RunStore":
        store = cls.__new__(cls)
        store.run_id = run_id
        store.run_dir = Path(runs_dir) / run_id
        store.logs_dir = store.run_dir / "logs"
        store.results_path = store.run_dir / "results.jsonl"
        store.config_path = store.run_dir / "config.json"
        store.summary_path = store.run_dir / "summary.json"
        if not store.run_dir.is_dir():
            raise FileNotFoundError(f"No run found with id '{run_id}' under {runs_dir}")
        return store
