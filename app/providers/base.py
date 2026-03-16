"""
Abstract base class for all Sugar-AI inference providers.

Every provider must implement generate(), chat(), stream(), and health_check().
RAGAgent delegates inference to whichever provider is active, without knowing
the backend details.
"""
from abc import ABC, abstractmethod
from typing import AsyncIterator


class BaseProvider(ABC):

    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """Return a text completion for a plain prompt string."""
        ...

    @abstractmethod
    def chat(self, messages: list[dict], **kwargs) -> str:
        """Return a chat completion given a list of role/content messages."""
        ...

    @abstractmethod
    async def stream(self, messages: list[dict], **kwargs) -> AsyncIterator[str]:
        """Yield tokens incrementally as an async iterator."""
        ...

    @abstractmethod
    def health_check(self) -> bool:
        """Return True if the backend is reachable and ready."""
        ...
