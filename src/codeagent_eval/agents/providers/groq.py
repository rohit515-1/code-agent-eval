"""
Groq provider adapter - a second free-tier-friendly option.

Groq hosts open models (Llama, Mixtral, etc.) behind an OpenAI-compatible
REST API with a generous free tier. Uses plain HTTP via `requests` so no
extra SDK dependency is required beyond what's already in pyproject.toml.

Get a free key at: https://console.groq.com/keys
"""
from __future__ import annotations

import os

from codeagent_eval.agents.providers.base import LLMProvider, ProviderError

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqProvider(LLMProvider):
    name = "groq"

    def __init__(self, model: str = DEFAULT_GROQ_MODEL, api_key_env_var: str = "GROQ_API_KEY"):
        self.model_name = model
        self.api_key_env_var = api_key_env_var

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        api_key = os.environ.get(self.api_key_env_var)
        if not api_key:
            raise ProviderError(
                f"Missing API key: set {self.api_key_env_var} in your environment "
                f"(see .env.example). Get a free key at https://console.groq.com/keys"
            )

        try:
            import requests
        except ImportError as e:
            raise ProviderError("requests is not installed. Run: pip install -e \".[api]\"") from e

        try:
            resp = requests.post(
                GROQ_API_URL,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": self.model_name,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": 0.2,
                },
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"]
            if not text:
                raise ProviderError("Groq returned an empty response")
            return text
        except ProviderError:
            raise
        except Exception as e:
            raise ProviderError(f"Groq API call failed: {e}") from e
