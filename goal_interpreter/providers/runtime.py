"""Per-run accounting and bounded retries shared by every agent."""

import math
import time
from dataclasses import asdict, dataclass
from typing import Callable

from pydantic import BaseModel, ConfigDict, Field

from .base import BaseLLMProvider


class RunLimits(BaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    max_calls: int = Field(default=100, ge=1, strict=True)
    max_tokens: int = Field(default=100_000, ge=1, strict=True)
    max_seconds: float = Field(default=300, gt=0, strict=True)
    max_prompt_chars: int = Field(default=100_000, ge=1, strict=True)
    max_output_chars: int = Field(default=100_000, ge=1, strict=True)
    max_retries: int = Field(default=2, ge=0, le=10, strict=True)


class BudgetExceeded(RuntimeError):
    """A run limit stopped further model work."""


class ProviderResponseError(RuntimeError):
    """An endpoint returned no usable textual response."""


@dataclass(frozen=True)
class CallRecord:
    attempt: int
    latency_ms: float
    input_tokens: int
    output_tokens: int
    estimated: bool
    success: bool
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def estimate_tokens(text: str) -> int:
    """Accounting fallback only, not a tokenizer or a billing measurement."""
    return max(1, math.ceil(len(text.encode("utf-8")) / 4))


def is_transient(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    return (
        isinstance(exc, (TimeoutError, ConnectionError))
        or status in (408, 409, 429, 500, 502, 503, 504)
        or type(exc).__name__ in ("APITimeoutError", "APIConnectionError", "RateLimitError")
    )


def validate_generation_limits(timeout: float, max_output_tokens: int) -> None:
    if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("Timeout must be finite and positive")
    if type(max_output_tokens) is not int or max_output_tokens < 1:
        raise ValueError("Output token limit must be a positive integer")


class ManagedProvider(BaseLLMProvider):
    def __init__(
        self,
        inner: BaseLLMProvider,
        limits: RunLimits,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.inner = inner
        self.limits = limits
        self.clock = clock
        self.sleep = sleep
        self.started = clock()
        self.records: list[CallRecord] = []
        self.last_usage = None

    @property
    def total_tokens(self) -> int:
        return sum(r.input_tokens + r.output_tokens for r in self.records)

    def check(self) -> None:
        if self.clock() - self.started >= self.limits.max_seconds:
            raise BudgetExceeded("Elapsed-time budget exhausted")
        if len(self.records) >= self.limits.max_calls:
            raise BudgetExceeded("Model-call budget exhausted")
        if self.total_tokens >= self.limits.max_tokens:
            raise BudgetExceeded("Token budget exhausted")

    def generate(self, system: str, user: str) -> str:
        if not isinstance(system, str) or not isinstance(user, str):
            raise ValueError("Provider messages must be text")
        if len(system) + len(user) > self.limits.max_prompt_chars:
            raise BudgetExceeded("Prompt size limit exceeded")
        for attempt in range(self.limits.max_retries + 1):
            self.check()
            prompt_tokens = estimate_tokens(system + user)
            remaining_tokens = self.limits.max_tokens - self.total_tokens - prompt_tokens
            if remaining_tokens < 1:
                raise BudgetExceeded("Insufficient token budget for request")
            remaining_time = self.limits.max_seconds - (self.clock() - self.started)
            self.last_usage = None
            self.inner.last_usage = None
            started = self.clock()
            output = ""
            error: Exception | None = None
            try:
                bounded = getattr(self.inner, "generate_bounded", None)
                if callable(bounded):
                    output = bounded(
                        system, user, timeout=remaining_time,
                        max_output_tokens=min(4096, remaining_tokens),
                    )
                else:
                    output = self.inner.generate(system, user)
                if not isinstance(output, str) or not output.strip():
                    raise ProviderResponseError("Endpoint returned no non-empty text")
                if len(output) > self.limits.max_output_chars:
                    raise BudgetExceeded("Response size limit exceeded")
            except Exception as exc:
                error = exc
            usage = getattr(self.inner, "last_usage", None)
            measured_usage: dict | None = None
            if isinstance(usage, dict) and all(
                type(usage.get(k)) is int and usage[k] >= 0
                for k in ("input_tokens", "output_tokens")
            ):
                measured_usage = usage
            measured = measured_usage is not None
            if measured_usage is not None:
                input_tokens = measured_usage["input_tokens"]
                output_tokens = measured_usage["output_tokens"]
            else:
                input_tokens = prompt_tokens
                output_tokens = (
                    estimate_tokens(output) if isinstance(output, str) and output else 0
                )
            self.last_usage = {"input_tokens": input_tokens, "output_tokens": output_tokens}
            if self.total_tokens + input_tokens + output_tokens > self.limits.max_tokens:
                error = BudgetExceeded("Response exceeded token budget")
            if self.clock() - self.started >= self.limits.max_seconds:
                error = BudgetExceeded("Elapsed-time budget exhausted")
            self.records.append(CallRecord(
                attempt=attempt, latency_ms=round((self.clock() - started) * 1000, 3),
                input_tokens=input_tokens, output_tokens=output_tokens,
                estimated=not measured, success=error is None,
                error=type(error).__name__ if error else None,
            ))
            if error is None:
                return output
            if isinstance(error, BudgetExceeded):
                raise error
            if attempt == self.limits.max_retries or not is_transient(error):
                raise error
            delay = min(8.0, 0.25 * 2 ** attempt)
            if self.clock() - self.started + delay >= self.limits.max_seconds:
                raise BudgetExceeded("No time budget remaining for retry") from error
            self.sleep(delay)
        raise RuntimeError("Unreachable retry state")
