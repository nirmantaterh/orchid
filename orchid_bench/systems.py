"""System adapters and metering. No provider backend or answer key imports."""
import time
from dataclasses import dataclass

SYSTEM_OUTPUT_CONTRACT = (
    "Follow the user's output instructions exactly for the final user-visible answer. "
    "Do not add prose, fences, or ANSWER markers unless requested by the task. "
    "Internal orchestration messages must retain their own required JSON schemas."
)


class BudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class Budget:
    max_calls: int = 64
    max_prompt_chars: int = 500000
    max_output_chars: int = 100000

    def __post_init__(self):
        if min(self.max_calls, self.max_prompt_chars, self.max_output_chars) < 1:
            raise ValueError("budgets must be positive")


class CountingProvider:
    """Counts attempted calls, including errors, with no free hidden retries."""
    def __init__(self, inner, budget=Budget()):
        self.inner, self.budget = inner, budget
        self.calls = self.errors = self.prompt_chars = self.output_chars = 0
        self.llm_seconds = 0.0

    def generate(self, system, user):
        system = system + "\n\n" + SYSTEM_OUTPUT_CONTRACT
        size = len(system) + len(user)
        if self.calls + 1 > self.budget.max_calls or self.prompt_chars + size > self.budget.max_prompt_chars:
            raise BudgetExceeded("shared call/prompt budget exhausted")
        self.calls += 1
        self.prompt_chars += size
        start = time.monotonic()
        try:
            output = self.inner.generate(system, user)
            if not isinstance(output, str):
                raise TypeError("provider must return str")
            self.output_chars += len(output)
            if self.output_chars > self.budget.max_output_chars:
                raise BudgetExceeded("shared output budget exhausted")
            return output
        except Exception:
            self.errors += 1
            raise
        finally:
            self.llm_seconds += time.monotonic() - start

    def snapshot(self):
        return dict(llm_calls=self.calls, provider_errors=self.errors, prompt_chars=self.prompt_chars,
                    output_chars=self.output_chars, llm_seconds=self.llm_seconds,
                    input_tokens=None, output_tokens=None, cost_usd=None)


@dataclass(frozen=True)
class RunResult:
    final_text: str
    iterations: int
    self_pass: bool | None = None


def run_single_call(provider, prompt):
    return RunResult(provider.generate("You are a helpful assistant.", prompt), 1)


def run_fixed_loop(provider, prompt, rounds=3):
    if rounds < 1:
        raise ValueError("rounds must be positive")
    answer = provider.generate("You are a helpful assistant.", prompt)
    for _ in range(rounds - 1):
        answer = provider.generate("You are a helpful assistant.", prompt + "\n\nPrevious candidate:\n" + answer + "\n\nCheck it, then return only the corrected final response in the original requested format.")
    return RunResult(answer, rounds)


def final_response(state):
    """Compatibility extraction, shared by quality and recovery runs.

    Preferred public runtime contract is state.final_answer: str. On older
    runtimes only the last execution step is used, never a concatenation.
    """
    if isinstance(getattr(state, "final_answer", None), str):
        return state.final_answer
    result = state.execution_result
    if result and result.step_results:
        return result.step_results[-1].output or ""
    return ""


def run_orchid(provider, prompt, *, max_iterations=3, factory=None):
    if factory is None:
        from core.orchestrator import Orchestrator
        factory = Orchestrator
    state, _ = factory(provider, max_iterations=max_iterations, enable_debate=False).run(prompt)
    return RunResult(final_response(state), len(state.history), None)
