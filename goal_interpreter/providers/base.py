from abc import ABC, abstractmethod


class BaseLLMProvider(ABC):
    last_usage: dict[str, int] | None = None

    @abstractmethod
    def generate(self, system: str, user: str) -> str:
        """Send a system + user message and return the raw text response."""

    def generate_bounded(
        self, system: str, user: str, *, timeout: float, max_output_tokens: int
    ) -> str:
        """Compatibility path. Custom synchronous providers must enforce their own timeout."""
        return self.generate(system, user)
