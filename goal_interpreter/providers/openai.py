import re

from .base import BaseLLMProvider
from .runtime import ProviderResponseError, validate_generation_limits


class OpenAIProvider(BaseLLMProvider):
    def __init__(
        self, api_key: str, model: str = "gpt-4o", base_url: str | None = None,
        *, timeout: float = 60, max_output_tokens: int = 4096,
        ollama_options: dict | None = None,
    ):
        """OpenAI-compatible chat endpoint. Ollama options are explicit opt-in."""
        validate_generation_limits(timeout, max_output_tokens)
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("Install the openai extra: pip install 'orchid-orchestrator[openai]'") from None
        self._client = OpenAI(
            api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0
        )
        self._model = model
        self._timeout = timeout
        self._max_output_tokens = max_output_tokens
        self._ollama_options = ollama_options

    def generate(self, system: str, user: str) -> str:
        return self.generate_bounded(
            system, user, timeout=self._timeout, max_output_tokens=self._max_output_tokens
        )

    def generate_bounded(self, system, user, *, timeout, max_output_tokens) -> str:
        validate_generation_limits(timeout, max_output_tokens)
        self.last_usage = None
        kwargs: dict[str, object] = {}
        if self._ollama_options is not None:
            kwargs["extra_body"] = {"options": {
                **self._ollama_options,
                "num_predict": min(self._max_output_tokens, max_output_tokens),
            }}
            # Task answer formats must not override internal JSON-only role messages.
            if re.search(r"\b(?:return|output) only valid json\b", system, re.IGNORECASE):
                kwargs["response_format"] = {"type": "json_object"}
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=min(self._max_output_tokens, max_output_tokens),
            timeout=min(self._timeout, timeout),
            **kwargs,
        )
        if response.usage is not None:
            self.last_usage = {
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
            }
        if not response.choices:
            raise ProviderResponseError("Endpoint returned no choices")
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise ProviderResponseError("Endpoint response was truncated")
        text = choice.message.content
        if not isinstance(text, str) or not text.strip():
            raise ProviderResponseError("Endpoint returned no non-empty text")
        return text
