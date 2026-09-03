"""
Provider factory. Add a new provider by writing one file implementing
LLMProvider, then registering it in PROVIDERS below.
"""
from __future__ import annotations

from codeagent_eval.agents.providers.base import LLMProvider, ProviderError
from codeagent_eval.agents.providers.gemini import GeminiProvider
from codeagent_eval.agents.providers.groq import GroqProvider

PROVIDERS = {
    "gemini": GeminiProvider,
    "groq": GroqProvider,
}


def build_provider(provider_name: str, model: str | None = None) -> LLMProvider:
    if provider_name not in PROVIDERS:
        raise ValueError(f"Unknown provider '{provider_name}'. Available: {list(PROVIDERS)}")
    cls = PROVIDERS[provider_name]
    return cls(model=model) if model else cls()


__all__ = ["LLMProvider", "ProviderError", "build_provider", "PROVIDERS"]
