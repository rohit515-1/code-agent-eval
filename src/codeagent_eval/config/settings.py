"""
Central configuration for codeagent_eval.

All tunables live here and can be overridden via environment variables.
No API keys or secrets are ever hard-coded.
"""
from __future__ import annotations

import os
from pathlib import Path
from pydantic import BaseModel


class Settings(BaseModel):
    # Filesystem
    project_root: Path = Path(__file__).resolve().parents[3]
    default_dataset_path: Path = Path("tasks/benchmark")
    runs_dir: Path = Path("experiments/runs")

    # Execution
    default_timeout_seconds: int = 120
    default_workers: int = 1

    # Sandbox backend: "local" (subprocess, no isolation guarantees) or
    # "docker" (container-isolated backend implementing the same Sandbox
    # interface). "docker" falls back to "local" automatically if Docker is
    # not installed or the daemon is not running. Overridable per-run via the
    # `--sandbox` CLI flag.
    sandbox_backend: str = os.environ.get("CODEAGENT_SANDBOX_BACKEND", "local")

    # Agent defaults
    default_agent: str = os.environ.get("CODEAGENT_DEFAULT_AGENT", "mock")

    class Config:
        arbitrary_types_allowed = True


settings = Settings()
