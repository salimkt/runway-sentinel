"""Model switch: Gemini (default), Claude, any OpenAI-compatible server
(Ollama / vLLM), or an offline deterministic mode.

API keys are supplied per request by the client and passed straight into the
chat model object. They are never read from the server environment, never put
into graph state, and never written to the checkpoint database.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel

PROVIDERS = ("gemini", "claude", "openai_compat", "offline")
DEFAULT_MODELS = {
    "gemini": os.getenv("GEMINI_MODEL", "gemini-3.7-flash"),
    "claude": os.getenv("CLAUDE_MODEL", "claude-opus-5-5"),
    "openai_compat": os.getenv("OPENAI_COMPAT_MODEL", "qwen3:8b"),
    "offline": "deterministic-templates",
}
OPENAI_COMPAT_BASE_URL = os.getenv("OPENAI_COMPAT_BASE_URL", "http://localhost:11434/v1")  # Ollama default


class MissingAPIKey(ValueError):
    pass


@dataclass(frozen=True)
class LLMChoice:
    provider: str = os.getenv("LLM_PROVIDER", "gemini")
    model: str | None = None

    @property
    def model_id(self) -> str:
        return self.model or DEFAULT_MODELS[self.provider]


def make_llm(choice: LLMChoice, api_key: str | None) -> BaseChatModel | None:
    """Return a chat model, or ``None`` for offline mode."""
    if choice.provider not in PROVIDERS:
        raise ValueError(f"provider must be one of {PROVIDERS}")
    if choice.provider == "offline":
        return None
    if choice.provider in ("gemini", "claude") and not api_key:
        raise MissingAPIKey(f"{choice.provider} needs an API key from the client (X-LLM-API-Key header)")
    if choice.provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=choice.model_id, api_key=api_key, temperature=0.2, retries=2)
    if choice.provider == "claude":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=choice.model_id, api_key=api_key, max_tokens=2048)
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=choice.model_id, base_url=OPENAI_COMPAT_BASE_URL,
                      api_key=api_key or "not-needed", temperature=0.2)
