"""LoRA/PEFT fine-tuning pipeline: config, dataset prep, and training.

Only lightweight modules (config, prepare formatting/splitting) are imported
here. The heavy torch/transformers/peft imports live inside train.py functions
so importing this package never pulls them in.
"""
from codeagent_eval.finetune.config import (
    FinetuneConfig,
    FinetuneConfigError,
    load_config,
)
from codeagent_eval.finetune.prepare import (
    FormattedExample,
    PrepareError,
    format_example,
    load_dataset_jsonl,
    prepare_dataset,
)

__all__ = [
    "FinetuneConfig",
    "FinetuneConfigError",
    "load_config",
    "FormattedExample",
    "PrepareError",
    "format_example",
    "load_dataset_jsonl",
    "prepare_dataset",
]
