"""
LoRA / PEFT fine-tuning.

Loads the base causal-LM named in the config, attaches a LoRA adapter, and
trains it on the prepared dataset produced by `finetune prepare`. All
hyperparameters come from the YAML config (nothing hard-coded); the shipped
defaults are CPU-safe (tiny batch, capped steps) so the whole pipeline can be
verified without a GPU. The trained adapter is saved under
`<training.output_dir>/<run_name>/`.

Heavy imports (torch, transformers, peft, datasets) are done inside the
function so importing this module — and running the rest of the test suite —
never requires them.
"""
from __future__ import annotations

import json
from pathlib import Path

from codeagent_eval.finetune.config import FinetuneConfig


class TrainError(Exception):
    pass


# Sensible LoRA target-module guesses per architecture family, used only when
# the config leaves lora.target_modules empty.
_TARGET_MODULE_GUESSES = {
    "gpt2": ["c_attn"],
    "gptbigcode": ["c_attn"],
    "codegen": ["qkv_proj"],
    "llama": ["q_proj", "v_proj"],
    "qwen2": ["q_proj", "v_proj"],
    "mistral": ["q_proj", "v_proj"],
    "gpt_neox": ["query_key_value"],
    "gptj": ["q_proj", "v_proj"],
}


def _guess_target_modules(model) -> list[str]:
    model_type = getattr(model.config, "model_type", "")
    if model_type in _TARGET_MODULE_GUESSES:
        return _TARGET_MODULE_GUESSES[model_type]
    # Fallback: find linear layers commonly used for attention projections.
    import torch.nn as nn
    names = set()
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            leaf = name.split(".")[-1]
            if leaf in {"q_proj", "v_proj", "k_proj", "query_key_value", "c_attn", "qkv_proj"}:
                names.add(leaf)
    if names:
        return sorted(names)
    raise TrainError(
        f"Could not auto-detect LoRA target modules for model_type "
        f"'{model_type}'. Set lora.target_modules explicitly in the config."
    )


def _load_tokenized_split(prepared_dir: Path, name: str) -> list[dict]:
    path = prepared_dir / f"{name}.tokenized.jsonl"
    if not path.is_file():
        raise TrainError(
            f"Prepared split not found: {path}. Run `codeagent finetune prepare` first."
        )
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if not records:
        raise TrainError(f"No tokenized examples in {path}")
    return records


def train_lora(
    prepared_dir: Path,
    config: FinetuneConfig,
    run_name: str,
) -> dict:
    """Run LoRA fine-tuning and save the adapter. Returns a summary dict.

    Args:
        prepared_dir: output of `finetune prepare` (contains *.tokenized.jsonl).
        config: fine-tuning config.
        run_name: subdirectory name under training.output_dir for this run's
            checkpoint (kept deterministic/injected rather than time-based).
    """
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            DataCollatorForLanguageModeling,
            Trainer,
            TrainingArguments,
            set_seed,
        )
    except ImportError as e:
        raise TrainError(
            "Fine-tuning dependencies not installed. Run: pip install -e \".[finetune]\""
        ) from e

    prepared_dir = Path(prepared_dir)
    tcfg = config.training
    set_seed(tcfg.seed)

    if tcfg.force_cpu:
        # Hide any GPU so training is reproducible on CPU for pipeline tests.
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    tokenizer = AutoTokenizer.from_pretrained(
        config.model.name, trust_remote_code=config.model.trust_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        config.model.name, trust_remote_code=config.model.trust_remote_code
    )

    target_modules = config.lora.target_modules or _guess_target_modules(model)
    lora_config = LoraConfig(
        r=config.lora.r,
        lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    train_records = _load_tokenized_split(prepared_dir, "train")
    train_ds = Dataset.from_list([{"input_ids": r["input_ids"]} for r in train_records])

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    out_dir = Path(tcfg.output_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=tcfg.num_train_epochs,
        max_steps=tcfg.max_steps if tcfg.max_steps is not None else -1,
        per_device_train_batch_size=tcfg.per_device_train_batch_size,
        gradient_accumulation_steps=tcfg.gradient_accumulation_steps,
        learning_rate=tcfg.learning_rate,
        warmup_steps=tcfg.warmup_steps,
        weight_decay=tcfg.weight_decay,
        logging_steps=tcfg.logging_steps,
        save_steps=tcfg.save_steps,
        save_total_limit=1,
        report_to=[],
        no_cuda=bool(tcfg.force_cpu),
        seed=tcfg.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=collator,
    )

    train_result = trainer.train()

    # Save the adapter (+ tokenizer) so LocalModelAgent can load it directly.
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    summary = {
        "run_name": run_name,
        "checkpoint_dir": str(out_dir),
        "base_model": config.model.name,
        "lora": {
            "r": config.lora.r,
            "alpha": config.lora.alpha,
            "target_modules": target_modules,
        },
        "num_train_examples": len(train_records),
        "max_steps": tcfg.max_steps,
        "train_runtime_seconds": getattr(train_result, "metrics", {}).get("train_runtime"),
        "train_loss": getattr(train_result, "training_loss", None),
        "device": "cpu" if tcfg.force_cpu else ("cuda" if torch.cuda.is_available() else "cpu"),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
