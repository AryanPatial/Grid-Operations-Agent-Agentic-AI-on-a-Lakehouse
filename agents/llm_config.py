"""LLM backend selection for the crew.

Supports OpenAI, Azure OpenAI (NRG's stack), and a local Ollama model, chosen by
the ``GRIDOPS_LLM_PROVIDER`` env var. Imported lazily by the crew so nothing here
requires an API key at import time.
"""
from __future__ import annotations

import os


def get_llm():
    """Return a configured crewai LLM instance for the selected provider."""
    from crewai import LLM  # lazy: only needed when actually running the crew

    provider = os.getenv("GRIDOPS_LLM_PROVIDER", "openai").lower()

    if provider == "azure":
        # Azure OpenAI — set AZURE_API_KEY, AZURE_API_BASE, AZURE_API_VERSION.
        return LLM(model=os.getenv("GRIDOPS_LLM_MODEL", "azure/gpt-4o-mini"))
    if provider == "ollama":
        # Local, key-free: requires `ollama serve` running llama3.
        return LLM(
            model=os.getenv("GRIDOPS_LLM_MODEL", "ollama/llama3"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    # Default: OpenAI — set OPENAI_API_KEY.
    return LLM(model=os.getenv("GRIDOPS_LLM_MODEL", "gpt-4o-mini"))
