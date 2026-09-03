"""
APIAgent: a real, provider-backed coding agent.

The whole inspect -> modify -> test -> iterate workflow (and JSON file-map
parsing, path-traversal protection, etc.) lives in the shared
`JSONFileMapAgent` base. APIAgent only supplies "how to get a completion":
it delegates to a pluggable `LLMProvider` (Gemini, Groq, ...). See
`agents/file_map_agent.py` for the shared logic and `agents/providers/` for
the provider adapters.
"""
from __future__ import annotations

from codeagent_eval.agents.file_map_agent import JSONFileMapAgent, ModelGenerationError
from codeagent_eval.agents.providers.base import LLMProvider, ProviderError


class APIAgent(JSONFileMapAgent):
    name = "api"

    def __init__(self, provider: LLMProvider, max_iterations: int = 2):
        super().__init__(max_iterations=max_iterations)
        self.provider = provider

    def _model_label(self) -> str:
        return self.provider.name

    def _complete(self, system_prompt: str, user_prompt: str) -> str:
        try:
            return self.provider.generate(system_prompt, user_prompt)
        except ProviderError as e:
            # Re-raise in the base class's vocabulary so solve() classifies it
            # as an agent failure. Preserve the original message.
            raise ModelGenerationError(str(e)) from e
