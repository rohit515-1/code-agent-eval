"""
Benchmark runner: executes the harness across every task in a dataset,
sequentially or with a thread pool, and writes results through RunStore.

Threads (not processes) are used for Phase 1 since LocalSandbox work is
mostly subprocess/IO-bound; this keeps things simple to run on any
machine including Windows without multiprocessing pitfalls. A process
pool can be swapped in later if CPU-bound agent code needs it.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from codeagent_eval.agents.base import CodingAgent
from codeagent_eval.evaluation.evaluator import EvaluationResult
from codeagent_eval.harness.harness import Harness
from codeagent_eval.results.metrics import compute_summary
from codeagent_eval.results.store import RunStore, make_run_id
from codeagent_eval.sandbox import build_sandbox, resolve_sandbox_backend
from codeagent_eval.tasks.loader import TaskLoader
from codeagent_eval.tasks.schema import Task
from codeagent_eval.utils.logging import get_logger


def build_agent(
    agent_name: str,
    agent_mode: str = "pass",
    model: str | None = None,
    model_path: str | None = None,
    base_model: str | None = None,
) -> CodingAgent:
    if agent_name == "mock":
        from codeagent_eval.agents.mock_agent import MockAgent
        return MockAgent(mode=agent_mode)

    if agent_name in ("gemini", "groq"):
        from codeagent_eval.agents.api_agent import APIAgent
        from codeagent_eval.agents.providers import build_provider
        provider = build_provider(agent_name, model=model)
        return APIAgent(provider=provider)

    if agent_name in ("local-model", "local_model"):
        from codeagent_eval.agents.local_model_agent import LocalModelAgent
        if not model_path:
            raise ValueError(
                "The 'local-model' agent requires --model-path <checkpoint> "
                "(a fine-tuned checkpoint dir or a Hub model id)."
            )
        return LocalModelAgent(model_path=model_path, base_model=base_model)

    raise ValueError(
        f"Unknown agent '{agent_name}'. Available: mock, gemini, groq, local-model"
    )


def run_benchmark(
    dataset_dir: Path,
    agent_name: str,
    runs_dir: Path,
    workers: int = 1,
    agent_mode: str = "pass",
    model: str | None = None,
    sandbox_backend: str = "local",
    model_path: str | None = None,
    base_model: str | None = None,
) -> RunStore:
    tasks: list[Task] = TaskLoader.load_dataset(dataset_dir)
    if not tasks:
        raise ValueError(f"No tasks found under {dataset_dir}")

    # Resolve the requested backend once up front. "docker" silently falls
    # back to "local" if Docker isn't available, so a run never crashes on a
    # machine without Docker; the resolved value is recorded in config.json.
    resolved_backend = resolve_sandbox_backend(sandbox_backend)

    run_id = make_run_id(agent_name)
    store = RunStore(runs_dir, run_id)
    logger = get_logger(f"run.{run_id}", log_file=store.logs_dir / "run.log")

    store.write_config({
        "run_id": run_id,
        "agent": agent_name,
        "agent_mode": agent_mode,
        "model": model,
        "model_path": model_path,
        "base_model": base_model,
        "dataset_dir": str(dataset_dir),
        "task_ids": [t.id for t in tasks],
        "workers": workers,
        "sandbox_backend_requested": sandbox_backend,
        "sandbox_backend": resolved_backend,
    })

    def _run_one(task: Task) -> EvaluationResult:
        # Each worker gets its own agent + sandbox instance for isolation.
        agent = build_agent(
            agent_name, agent_mode, model=model,
            model_path=model_path, base_model=base_model,
        )
        sandbox = build_sandbox(resolved_backend)
        harness = Harness(sandbox)
        return harness.run_task(task, agent, logger)

    results: list[EvaluationResult] = []
    if workers <= 1:
        for task in tasks:
            results.append(_run_one(task))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_run_one, task): task.id for task in tasks}
            for future in as_completed(futures):
                results.append(future.result())

    for result in results:
        store.append_result(result)

    records = store.read_results()
    summary = compute_summary(records)
    store.write_summary(summary)

    return store
