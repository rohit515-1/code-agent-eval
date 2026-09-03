"""
LocalModelAgent: a coding agent backed by a locally-loaded Hugging Face
causal-LM checkpoint (e.g. a base model, or a LoRA-fine-tuned checkpoint
produced by `codeagent finetune train`).

It reuses the entire JSON-file-map workflow from `JSONFileMapAgent` — the
same prompting, parsing, path-safe writing, and iterate-until-tests-pass loop
that APIAgent uses — so a fine-tuned model is evaluated through the EXACT
same harness as every other agent. The only thing it adds is loading a
checkpoint and running `.generate()` locally instead of calling a remote API.

Model loading is lazy and injectable: pass a `text_generator` callable
(prompt -> completion) to construct one without touching Transformers/torch
at all. This is what the unit tests use (a fake generator) so they never
download weights or need a GPU.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from codeagent_eval.agents.file_map_agent import JSONFileMapAgent, ModelGenerationError

# A text_generator takes the fully-composed prompt and returns raw completion.
TextGenerator = Callable[[str], str]

DEFAULT_MAX_NEW_TOKENS = 512


class LocalModelAgent(JSONFileMapAgent):
    name = "local-model"

    def __init__(
        self,
        model_path: str | None = None,
        base_model: str | None = None,
        max_iterations: int = 2,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        text_generator: TextGenerator | None = None,
        trust_remote_code: bool = False,
    ):
        """
        Args:
            model_path: path to a fine-tuned checkpoint (a PEFT adapter dir, or
                a full model dir), or a Hub model id. Required unless
                `text_generator` is supplied.
            base_model: base model id/path to load a PEFT adapter on top of.
                If `model_path` is a full (merged) model, leave this None.
            text_generator: an injected prompt->text callable that bypasses all
                model loading. Used by tests and any caller that wants to
                supply its own generation backend.
            max_new_tokens: generation budget per call.
            trust_remote_code: passed through to from_pretrained.
        """
        super().__init__(max_iterations=max_iterations)
        self.model_path = model_path
        self.base_model = base_model
        self.max_new_tokens = max_new_tokens
        self.trust_remote_code = trust_remote_code
        self._generator = text_generator  # may be None -> lazy-load real model
        self._tokenizer = None
        self._model = None

    def _model_label(self) -> str:
        if self._generator is not None and self.model_path is None:
            return "local-model(injected)"
        return f"local-model({self.model_path})"

    # --- generation --------------------------------------------------------

    def _complete(self, system_prompt: str, user_prompt: str) -> str:
        prompt = f"{system_prompt}\n\n{user_prompt}\n\nJSON RESPONSE:\n"
        generate = self._get_generator()
        try:
            return generate(prompt)
        except Exception as e:  # any backend/generation error
            raise ModelGenerationError(str(e)) from e

    def _get_generator(self) -> TextGenerator:
        if self._generator is not None:
            return self._generator
        self._generator = self._build_hf_generator()
        return self._generator

    def _build_hf_generator(self) -> TextGenerator:
        """Load the checkpoint via Transformers (+ PEFT if it's an adapter).

        Kept out of __init__ so importing/constructing this agent never
        requires torch/transformers unless a real model is actually used.
        """
        if not self.model_path:
            raise ModelGenerationError(
                "LocalModelAgent requires either model_path or an injected "
                "text_generator, but neither was provided."
            )
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise ModelGenerationError(
                "transformers/torch not installed. Run: pip install -e \".[finetune]\""
            ) from e

        model_path = self.model_path
        base_model = self.base_model

        # If model_path is a PEFT adapter directory, it will contain an
        # adapter_config.json that records its base model. Detect and load
        # accordingly so callers can just point --model-path at a checkpoint.
        adapter_config = Path(model_path) / "adapter_config.json"
        is_adapter = adapter_config.is_file()

        if is_adapter and base_model is None:
            import json
            cfg = json.loads(adapter_config.read_text())
            base_model = cfg.get("base_model_name_or_path")

        tokenizer_src = base_model if is_adapter else model_path
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_src, trust_remote_code=self.trust_remote_code
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        if is_adapter:
            try:
                from peft import PeftModel
            except ImportError as e:
                raise ModelGenerationError(
                    "peft not installed but a LoRA adapter checkpoint was given. "
                    "Run: pip install -e \".[finetune]\""
                ) from e
            base = AutoModelForCausalLM.from_pretrained(
                base_model, trust_remote_code=self.trust_remote_code
            )
            model = PeftModel.from_pretrained(base, model_path)
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_path, trust_remote_code=self.trust_remote_code
            )
        model.eval()

        self._tokenizer = tokenizer
        self._model = model
        max_new_tokens = self.max_new_tokens

        def _generate(prompt: str) -> str:
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            # Only decode the newly generated tokens (strip the prompt).
            gen_tokens = out[0][inputs["input_ids"].shape[1]:]
            return tokenizer.decode(gen_tokens, skip_special_tokens=True)

        return _generate
