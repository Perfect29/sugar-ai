"""
ProviderManager — reads AI_PROVIDER from config and instantiates the
appropriate provider. Future providers (Ollama, OpenAI-compatible) will
be added here as additional cases.
"""
import logging

from app.config import settings
from app.providers.base import BaseProvider

logger = logging.getLogger("sugar-ai")

# Supported values for AI_PROVIDER
HUGGINGFACE = "huggingface"
OLLAMA = "ollama"
OPENAI = "openai"


def _resolve_model_name() -> str:
    """Pick the model name using the same precedence as the old RAGAgent."""
    if getattr(settings, "DEV_MODE", False):
        return getattr(settings, "DEV_MODEL_NAME", None) or settings.DEFAULT_MODEL
    return getattr(settings, "PROD_MODEL_NAME", None) or settings.DEFAULT_MODEL


def create_provider() -> BaseProvider:
    """Factory: return a ready-to-use provider based on AI_PROVIDER config."""
    provider_type = getattr(settings, "AI_PROVIDER", HUGGINGFACE).lower().strip()

    if provider_type == HUGGINGFACE:
        from app.providers.huggingface import HuggingFaceLocalProvider

        model_name = _resolve_model_name()
        logger.info("Creating HuggingFaceLocalProvider with model=%s", model_name)
        return HuggingFaceLocalProvider(model_name=model_name)

    if provider_type == OLLAMA:
        # Placeholder for Phase 1 of GSoC — OllamaProvider will go here.
        raise NotImplementedError(
            f"Provider '{OLLAMA}' is not yet implemented. "
            "See the GSoC proposal for the planned OllamaProvider."
        )

    if provider_type == OPENAI:
        # Placeholder for Phase 2 of GSoC — OpenAICompatibleProvider will go here.
        raise NotImplementedError(
            f"Provider '{OPENAI}' is not yet implemented. "
            "See the GSoC proposal for the planned OpenAICompatibleProvider."
        )

    raise ValueError(
        f"Unknown AI_PROVIDER='{provider_type}'. "
        f"Supported values: {HUGGINGFACE}, {OLLAMA}, {OPENAI}"
    )
