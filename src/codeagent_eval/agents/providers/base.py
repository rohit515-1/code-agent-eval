"""
LLMProvider: the adapter boundary between APIAgent and a specific LLM API.

APIAgent never talks to Gemini/OpenAI/etc. directly - it only knows this
interface. Adding a new provider means adding one file here, not touching
the agent's solve() loop.
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class ProviderError(Exception):
    """Raised when a provider call fails (auth, network, rate limit, etc.)."""


class LLMProvider(ABC):
    name: str = "base"

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Return the raw text completion for the given prompts.

        Implementations should raise ProviderError on any failure (missing
        key, network error, API error) rather than letting raw SDK
        exceptions propagate, so APIAgent can classify this as an
        AGENT_FAILURE cleanly.
        """
