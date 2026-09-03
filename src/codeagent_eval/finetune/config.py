"""
Fine-tuning configuration.

All hyperparameters (model name, LoRA settings, training args, split ratios)
come from a YAML file under configs/ — nothing is hard-coded in the pipeline.
This module loads and validates that YAML into typed pydantic models so the
rest of the pipeline gets clear errors on a malformed config rather than
KeyErrors deep inside training.
"""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

# Default config shipped in the repo; used when --config is not passed.
DEFAULT_CONFIG_PATH = Path("configs/finetune_default.yaml")


class ModelConfig(BaseModel):
    name: str
    max_seq_length: int = 1024
    trust_remote_code: bool = False


class LoRAConfig(BaseModel):
    r: int = 8
    alpha: int = 16
    dropout: float = 0.05
    target_modules: list[str] = Field(default_factory=list)


class TrainingConfig(BaseModel):
    output_dir: str = "checkpoints"
    num_train_epochs: float = 1
    max_steps: int | None = None
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    learning_rate: float = 2e-4
    warmup_steps: int = 0
    weight_decay: float = 0.0
    logging_steps: int = 1
    save_steps: int = 50
    force_cpu: bool = True
    seed: int = 42


class SplitConfig(BaseModel):
    train: float = 0.85
    val: float = 0.15


class FinetuneConfig(BaseModel):
    model: ModelConfig
    lora: LoRAConfig = Field(default_factory=LoRAConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)

    # Where the config was loaded from (informational; excluded from dumps).
    source_path: Path | None = Field(default=None, exclude=True)


class FinetuneConfigError(Exception):
    pass


def load_config(config_path: Path | str | None = None) -> FinetuneConfig:
    """Load and validate a fine-tuning config from YAML.

    Falls back to configs/finetune_default.yaml (relative to CWD) if no path
    is given.
    """
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise FinetuneConfigError(
            f"Fine-tuning config not found: {path}. Pass --config <path> or "
            f"create one (see configs/finetune_default.yaml)."
        )
    try:
        raw = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as e:
        raise FinetuneConfigError(f"Invalid YAML in {path}: {e}") from e

    try:
        cfg = FinetuneConfig(**raw)
    except Exception as e:  # pydantic ValidationError et al.
        raise FinetuneConfigError(f"Invalid fine-tuning config {path}:\n{e}") from e

    cfg.source_path = path
    return cfg
