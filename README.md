<p align="center">
  <img src="docs/assets/orchid-hero.svg" width="100%" alt="Orchid: a controller-driven loop of planner, executor, critic, reflection and memory agents. Lessons move from observation to hypothesis to validated only after external grading.">
</p>

<p align="center">
  <a href="https://github.com/nirmantaterh/orchid/actions/workflows/ci.yml"><img alt="CI status" src="https://github.com/nirmantaterh/orchid/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.11 and 3.13" src="https://img.shields.io/badge/python-3.11%20%7C%203.13-3776AB?logo=python&amp;logoColor=white">
  <img alt="Coverage gate 90 percent" src="https://img.shields.io/badge/coverage%20gate-90%25-0d9488">
  <img alt="Secrets scanned with Gitleaks" src="https://img.shields.io/badge/secrets-gitleaks-7c3aed">
  <a href="LICENSE"><img alt="License Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-a21caf"></a>
</p>

<p align="center">
  <a href="#lessons-that-must-prove-themselves">Lessons</a> ·
  <a href="#install">Install</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="docs/CONTINUAL_LEARNING.md">Continual learning</a> ·
  <a href="#development">Development</a>
</p>

Experimental Python framework for adaptive multi-agent orchestration.
The controller can continue, replan, request a specialist, or stop.
Orchid supports OpenAI-compatible endpoints, including local Ollama, and Anthropic.

The executor produces text. It does not execute programs, browse, or verify
real-world actions. A runtime `succeeded` outcome is self-assessed, not proof
that an answer is correct.

## Lessons that must prove themselves

Most agent memories store whatever a model wrote down. Orchid stores a lesson only after it works.
When a check fails, the loop below runs. Only a repair that a real pass/fail check confirms is kept.

```mermaid
flowchart LR
    F["Check fails<br/>(expected vs got)"] --> P["Writer proposes<br/>candidate lessons"]
    P --> B["Backtest: redo the failed<br/>answers using only the lesson"]
    B --> K{"Real check<br/>passes more?"}
    K -- yes --> S[("Knowledge store<br/>kept lesson")]
    K -- no --> D["Dropped"]
    S --> N["Next task starts<br/>with the lesson"]
```

Tested on projects that each hide one house rule (SQL, JSON, documents), Orchid learned about 6 in 10 test answers from
failed checks alone. The other memories reached 11% to 17% on the same tasks, model and feedback:

<p align="center">
  <img src="docs/assets/orchid-results.svg" width="100%" alt="Pass rate: no memory 4.2 percent, Mem0 11.1, newest lesson 14.6, ACE 17.0, ungated lessons 17.4, Orchid 59.4, Orchid with a stronger lesson writer 63.5 (post hoc), told the rule 74.0.">
</p>

<p align="center">
  <a href="docs/assets/orchid-explainer.mp4"><img src="docs/assets/orchid-explainer-poster.png" width="70%" alt="Watch the 97-second Orchid explainer video"></a>
  <br><sub>Watch the 97-second explainer (4 MB, with sound)</sub>
</p>

**Read this before you trust the chart.** These are our own small tasks, one 8B model and one seed. Orchid's lead
over the other memories is outside the noise, but it is not a public benchmark number. SQL is the weak spot,
and the stronger-writer bar is a post-hoc run whose gain over Orchid is not proven. It needs an automatic
pass/fail check to learn. Details, limits and the tests behind it:
[experiments/task_kinds](experiments/task_kinds/README.md).

## Install

Python 3.11 or newer:

```bash
pip install -e ".[openai,dev]"
```

For Anthropic, install `.[anthropic]` instead of `.[openai]`.
Only Pydantic is required for the runtime and offline example.

```bash
python -m examples.offline_usage
```

This example uses scripted responses and makes no network requests.

## Usage

Start Ollama separately and pull a model before using its local endpoint:

```python
from core.orchestrator import Orchestrator
from goal_interpreter.providers.openai import OpenAIProvider
from goal_interpreter.providers.runtime import RunLimits

provider = OpenAIProvider(
    api_key="ollama",
    base_url="http://localhost:11434/v1",
    model="gemma4:e4b",
    timeout=30,
    max_output_tokens=2048,
)
state, tracer = Orchestrator(
    provider,
    max_iterations=5,
    limits=RunLimits(max_calls=64, max_tokens=50_000, max_seconds=180),
).run("Create a 30-day ML study plan for a software engineer")
print(state.outcome, state.stop_reason)
print(state.final_output)
```

`final_output` selects the last execution step's output, with a summary fallback.
Stopped runs retain their final execution, critique, history, and partial trace.
Outcomes are `succeeded`, `failed`, `iteration_limit`, and `budget_exhausted`.
The initial outcome is `running`.

## Runtime limits

`RunLimits` defaults:

| Limit | Default |
|---|---:|
| Model attempts, including retries, debates and specialists | 100 |
| Input and output tokens across attempts | 100,000 |
| Elapsed seconds | 300 |
| Characters per prompt | 100,000 |
| Characters per response | 100,000 |
| Additional retries per transient transport failure | 2 |

Built-in adapters disable SDK retries, pass remaining request limits, and reject
truncated responses. The runtime retries transient transport failures, not
malformed JSON. JSON extraction accepts complete JSON or one complete outer
fence. It does not repair malformed content.

Token accounting uses provider usage when available. Otherwise it records a
character-based estimate, not a billing measurement. A provider can exceed its
reported budget during an in-flight call; Orchid records that overrun and rejects
the result. This is not a guaranteed spending cap.

Custom providers may implement only `generate(system, user)`. Such synchronous
calls cannot be interrupted by Orchid. Implement `generate_bounded` to honor
the supplied timeout and output token limit. Human approval callbacks also
cannot be interrupted. Returned results are checked against elapsed time.
Concurrent runs on one orchestrator are rejected; use separate instances and
providers for concurrency.

## Architecture

```text
GoalInterpreter
  -> Planner -> Executor -> Critic -> Reflection -> MemoryManager -> Controller
       ^                                                              |
       +---------------- continue / replan / specialist ---------------+
```

Agents return Pydantic models in a shared state. Replanning receives the prior
plan and critique. Specialist findings reach the next executor. Debate synthesis
reaches the controller. Failures produce unsuccessful trace spans rather than
successful empty output.

| Directory | Purpose |
|---|---|
| `core/` | State, loop, outcomes, human approval |
| `agents/` | Core agents, debate, typed specialists |
| `goal_interpreter/` | Goal parsing and bounded provider adapters |
| `tracing/` | Per-agent spans and model accounting, JSON and SQLite export |
| `visualization/` | Mermaid graph generation |
| `evaluation/` | Legacy self-assessment diagnostics |
| `orchid_bench/` | Independently authored, frozen external evaluation |

## Evaluation

See [the benchmark protocol](orchid_bench/README.md) and
[its sources](orchid_bench/SOURCES.md). The benchmark author did not implement
runtime changes. The implementer does not inspect answer keys or reserved
holdout prompts. Frozen tasks, keys, graders, and recovery scenarios have
integrity hashes. Grading compares the final response against deterministic
criteria, never Orchid's own critic.

The suite covers reasoning, code, facts, instruction-following and planning.
Public source benchmarks have contamination risk. The reserved holdout is not
a private dataset. No live-model quality, cost, or latency improvement has been
established by this change. The earlier eight self-graded tasks are not external
accuracy evidence.

The driver compares `single_call`, a three-call `fixed_loop`, and `orchid`
under shared call and character ceilings. These are ceilings, not equal spend.
Rows record errors, skips, calls, characters and timing. Unavailable token usage
and monetary cost stay unknown. Run paired repetitions on the same model before
making comparative claims. Code grading requires an explicitly enabled,
digest-pinned Docker sandbox; it never executes candidate code on the host.

Offline plumbing check:

```bash
python -m orchid_bench.run --fake --runs 1 --limit 5 --out results/plumbing.jsonl
```

Fake-provider rows are explicitly marked as not performance evidence.
`run_benchmark.py` remains a legacy self-assessment demo, not an accuracy grader.

An experiment on learning hidden project rules from failed checks (SQL, JSON, documents), with its limits,
is in [experiments/task_kinds](experiments/task_kinds/README.md). It is not the independent benchmark above.

The independent test provenance is in
[docs/INDEPENDENT_TEST_PROTOCOL.md](docs/INDEPENDENT_TEST_PROTOCOL.md).
Evaluation research notes remain local-only and are not included in releases.

## Development

```bash
pip install -e ".[dev,openai,anthropic]"
python -m ruff check .
python -m mypy
python -m pytest -q --ignore=tests/test_benchmark_contracts.py --cov --cov-report=term
python -m build
python scripts/check_release_artifacts.py --artifact-dir dist
```

Tests use offline providers and replaced SDK clients. CI checks Python 3.11 and
3.13 on Linux and Windows, enforces 90% runtime branch-aware coverage, builds a
source distribution and wheel, and runs its installed offline example outside
the checkout.
CI also scans for secrets with Gitleaks.

Judge keys, task assets, and evaluation outputs stay local-only. The unchanged
frozen benchmark contracts run separately with a pinned private fixture
snapshot. See [release scope and private CI setup](docs/RELEASE_SCOPE.md).

## License

Apache 2.0. See [LICENSE](LICENSE). Vendored benchmark material retains the
source notices documented in `orchid_bench/SOURCES.md`.
