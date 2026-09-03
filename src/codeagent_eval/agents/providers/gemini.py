"""
Gemini provider adapter.

Uses the `google-generativeai` SDK (the free-tier-friendly option). Reads
the API key from the GEMINI_API_KEY environment variable only - never
hard-coded, never logged.

Install with: pip install -e ".[api]"
Get a free key at: https://aistudio.google.com/app/apikey
"""
from __future__ import annotations

import os

from codeagent_eval.agents.providers.base import LLMProvider, ProviderError

DEFAULT_GEMINI_MODEL = "gemini-2.0-flash"


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self, model: str = DEFAULT_GEMINI_MODEL, api_key_env_var: str = "GEMINI_API_KEY"):
        self.model_name = model
        self.api_key_env_var = api_key_env_var
        self._client = None  # lazy-initialized so import doesn't require the SDK unless used

    def _get_client(self):
        if self._client is not None:
            return self._client

        api_key = os.environ.get(self.api_key_env_var)
        if not api_key:
            raise ProviderError(
                f"Missing API key: set {self.api_key_env_var} in your environment "
                f"(see .env.example). Get a free key at https://aistudio.google.com/app/apikey"
            )

        try:
            import google.generativeai as genai
        except ImportError as e:
            raise ProviderError(
                "google-generativeai is not installed. Run: pip install -e \".[api]\""
            ) from e

        genai.configure(api_key=api_key)
        self._client = genai.GenerativeModel(self.model_name)
        return self._client

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        client = self._get_client()
        try:
            response = client.generate_content(
                [system_prompt, user_prompt],
                generation_config={"temperature": 0.2},
            )
            text = getattr(response, "text", None)
            if not text:
                raise ProviderError("Gemini returned an empty response")
            return text
        except ProviderError:
            raise
        except Exception as e:
            raise ProviderError(f"Gemini API call failed: {e}") from e
