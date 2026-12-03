from .base import BaseLLMProvider
from .runtime import ProviderResponseError, validate_generation_limits


class AnthropicProvider(BaseLLMProvider):
    def __init__(
        self, api_key: str, model: str = "claude-sonnet-4-6",
        *, timeout: float = 60, max_output_tokens: int = 4096,
    ):
        validate_generation_limits(timeout, max_output_tokens)
        try:
            import anthropic
        except ImportError:
            raise ImportError("Install the anthropic extra: pip install 'orchid-orchestrator[anthropic]'") from None
        self._client = anthropic.Anthropic(
            api_key=api_key, timeout=timeout, max_retries=0
        )
        self._model = model
        self._timeout = timeout
        self._max_output_tokens = max_output_tokens

    def generate(self, system: str, user: str) -> str:
        return self.generate_bounded(
            system, user, timeout=self._timeout, max_output_tokens=self._max_output_tokens
        )

    def generate_bounded(self, system, user, *, timeout, max_output_tokens) -> str:
        validate_generation_limits(timeout, max_output_tokens)
        self.last_usage = None
        message = self._client.messages.create(
            model=self._model,
            max_tokens=min(self._max_output_tokens, max_output_tokens),
            timeout=min(self._timeout, timeout),
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        self.last_usage = {
            "input_tokens": message.usage.input_tokens,
            "output_tokens": message.usage.output_tokens,
        }
        if message.stop_reason == "max_tokens":
            raise ProviderResponseError("Endpoint response was truncated")
        text = "\n".join(
            block.text for block in message.content if block.type == "text"
        )
        if not text.strip():
            raise ProviderResponseError("Endpoint returned no non-empty text")
        return text
