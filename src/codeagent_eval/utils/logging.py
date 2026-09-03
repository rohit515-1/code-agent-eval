"""
Structured logging helpers.

Every important evaluation step should log a structured event rather than
a bare print(). Events are JSON-serializable dicts written through the
standard logging module, so they can be redirected to files per run.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any


def get_logger(name: str, log_file: Path | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # already configured

    logger.setLevel(logging.INFO)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(file_handler)

    return logger


def log_event(logger: logging.Logger, event: str, **fields: Any) -> None:
    """Emit a single structured log event as a JSON line."""
    payload = {"event": event, "ts": time.time(), **fields}
    logger.info(json.dumps(payload, default=str))
