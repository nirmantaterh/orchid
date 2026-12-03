# Independent runtime test protocol

Frozen before the first collection or execution of the independent tests.
The test author did not implement runtime changes, inspect orchid_bench contents,
read answer keys, or change existing tests. The synthetic incident and expected
answer are authored locally, not taken from an evaluation dataset.

## Authority and scope

The parent task's public API and acceptance requirements define the oracle.
Existing source was read to learn import paths, provider signatures, prompts,
and compatible model fields. Existing incorrect behavior is not an oracle.
Only new tests/test_independent_*.py files and this protocol are authored.
No runtime, benchmark, existing test, eval/, or eval_comparison.log edits.

## Fixed expectations

- Valid JSON string values survive plain and outer-fenced extraction unchanged.
  Embedded fences, numeric labels, commas before brackets, escapes, Unicode,
  and punctuation inside strings are data, not repair targets.
- Invalid JSON, invalid goal bounds, and truncated goal objects are rejected.
  A plausible goal substring does not justify inventing a valid interpretation.
- Documented model bounds and literal statuses are validated. Mutable defaults
  are independent. Standalone ExecutorAgent does not require a complete mapping
  to every plan step.
- Each core agent and all seven typed specialists records a malformed-response
  attempt with success=false and low confidence. Valid attempts record their own
  confidence, reasoning, and output. Debate serializes _output_field, not the
  first nonempty field in the shared state.
- max_iterations is a positive strict integer. Thresholds are finite numbers
  in [0,1]. Invalid constructor settings and empty/nonstring run inputs raise
  ValueError. Input rejection occurs before provider invocation.
- A terminated run succeeds only with execution status success and critique
  score at least 6. Other explicit terminates fail. Nonterminal decisions at the
  iteration bound yield iteration_limit. Malformed required stages cannot
  claim success. Every stopped run reports a nonempty stop_reason.
- Last-cycle execution and critique survive iteration exhaustion. final_output
  is the final step's output, falling back to summary when that output is empty
  or there are no step results. Initial state has no answer and outcome running.
- Human-effective decisions are stored in iteration history and trace.
  Replanning retains previous_plan and previous_critique and exposes them in
  the next planner prompt. Specialist results persist in specialist_results,
  reach the next executor prompt, and remain visible in closed tracer entries.
- compute_metrics.task_success is legacy self-assessment, not externally
  verified accuracy. It requires execution success, critique >=6, and a
  nonfailed, nonexhausted successful run. Prior-cycle critique is not reused
  after final-cycle critique failure.
- RunLimits has the six defaults supplied in the task. Nonpositive budgets,
  nonfinite time, and negative retry counts are invalid. max_calls bounds actual
  provider invocations, including all runtime roles, and exhaustion is explicit.
- Repeated SQLite persistence of the same tracer does not duplicate agent rows.
  Different run IDs coexist. JSON persistence retains unsuccessful spans.
- Network adapters use replaced SDK modules and fake clients. No network
  request or real key is required.

## Execution and provenance

Collection and execution use only explicit independent test paths:

```
python -m pytest tests/test_independent_contracts.py tests/test_independent_runtime.py --collect-only -q
python -m pytest tests/test_independent_contracts.py tests/test_independent_runtime.py -q --tb=short
```

Logging is disabled by per-module fixtures and restored after each test.
All provider responses are deterministic. Routing-provider retries remain on
the failed role. A local emergency bound prevents accidental unlimited calls.
Persistence uses pytest temporary directories. No live adapters are called.

The schema hash is SHA-256 over each sorted test filename, a newline, its exact
file bytes, and another newline. The freeze digest is recorded below after the
files are written and before collection. Hashing reads no production source or
benchmark data. Expected assertions must not change in response to failures.
Any test-author defect correction must be disclosed separately with its reason
and a replacement digest rather than silently changing the oracle.

Pre-execution freeze SHA-256:
`957abce477894e403c15d362e77dd49b7ca575877f0dee2c6abe70085e551007`.

## Disclosed fixture corrections after first run

The first collection contained 332 tests. The first run returned 241 passed
and 91 failed while production files were being updated by the implementer.
Two fixture defects were corrected without changing any behavioral expectation:

- Debate expected payloads now include documented Pydantic defaults before
  comparison. The original nested steps omitted dependencies=[] and issues=[],
  which made valid serialization fail the planner case.
- Fake SDK responses now supply normal SDK usage and completion-reason fields.
  Their absence caused six AttributeErrors when the new adapters read telemetry.
  Answers, message assertions, and offline behavior remain unchanged.

The replacement digest is recorded before the next execution.

Replacement pre-execution SHA-256:
`1b099e4996feef2f46cce1866f4b132c0226983911e4ab64f641219f3da5e3de`.

## Second disclosed fixture correction

The second run returned 303 passed and 29 failed. Two further fixture defects
were corrected, again without weakening any behavioral expectation:

- The routing provider matched only "you are a " and so classified the
  "You are an Optimization Specialist" prompt as the goal interpreter. That was
  a test-side string defect, not a runtime defect; only the optimization
  parameter failed while the other six specialists passed.
- The "no step results" fallback case is unconstructible under the committed
  schema, because ExecutionResult.step_results now requires at least one item.
  The reachable equivalent, a whitespace-only final step output, replaces it.
  The expectation, summary fallback, is unchanged. The unreachable branch is
  reported to the implementer as a specification question rather than tested.

No expected value was relaxed, and no runtime, benchmark, or existing test file
was modified at any point.

Second replacement pre-execution SHA-256:
`60896e94deb70b88856586b45c52cbc6d4d1d61b1a0b8bb20a7c3cd01df335d1`.
