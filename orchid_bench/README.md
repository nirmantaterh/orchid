# orchid_bench: externally graded benchmark suite

This package was designed and frozen by someone other than the runtime
implementer. It grades only the final user-visible response, with plain Python
checks. Nothing here calls an LLM judge, the Orchid critic, or `self_pass`.

## Contents

- `build.py` - one-shot deterministic builder. Writes `data/tasks.jsonl` (public
  prompts, no answers), `data/judge_keys.jsonl` (answer keys, judge side only),
  `data/excluded.json`, `data/recovery.json` and `freeze.json`.
- `tasks.py` - public loader with `verify_freeze()`; never reads answer keys.
- `graders.py` - deterministic graders plus `load_judge_keys()`.
- `sandbox.py` - the only supported code-execution backend, an explicitly
  enabled, digest-pinned Docker container.
- `systems.py` - shared output contract, call/size budgets, metering, and the
  `single_call` and `fixed_loop` baselines.
- `recovery.py` - 12 fixed failure injections against the public orchestrator
  API, kept apart from answer-quality tasks.
- `run.py` - repeated-run driver. Its CLI is offline-only.

## Grading policy, version `external-exact-v1`

- Only the final response text is graded, identically for every system.
- `number` and `text`: the response must end with a line `ANSWER: <value>`. The
  value must parse as a whole number or fraction, or match an accepted alias
  after case and whitespace folding. A number embedded in surrounding prose on
  that line does not pass.
- `exact`: the response, stripped, must equal the expected string.
- `json`: the whole response must parse as JSON with no duplicate keys, no
  NaN/Infinity, and types that match exactly (`true` is not `1`).
- `code`: the response must be exactly one fenced Python block that defines the
  required function, and its tests must pass inside the container backend.
  Without that backend the grader returns `skip`, never `pass`, and never runs
  candidate code on the host.
- Every other outcome is `fail`. Provider and system errors are `fail` with the
  exception type recorded.

## Running code safely

A subprocess with a timeout is not a sandbox. `graders.grade` executes nothing
unless the caller passes `code_backend=DockerSandbox(image="repo@sha256:...",
explicitly_enabled=True)`. The container runs with `--network=none`,
`--read-only`, `--cap-drop=ALL`, `--pids-limit`, memory and CPU caps, an
unprivileged user, and a `noexec` tmpfs. Operators must provision the image
themselves. Docker isolation is the trust boundary; this is a benchmark
sandbox, not a defense against deliberately hostile code.

## No network model calls here

`run.py --fake` uses a scripted offline provider so the harness can be checked
without a model. Those rows carry `fake: true` and
`performance_evidence: false`. They are plumbing proof, never results. Real
model runs require injecting a provider in Python; no paid benchmark API is
called from this package.

## Splits and contamination

`data/tasks.jsonl` carries `split`. The HumanEval group (157 tasks after
de-duplication) is reserved as `holdout`; everything else is `development`.
Splits are reserved at whole-group level, so no prompt template or source
family is split across the two, and prompt SHA-256 values are disjoint.

The holdout is a *reserved* split, not a private one. HumanEval, GSM8K and MBPP
are public and very likely in model pretraining data, so absolute scores on
them are inflated for every system. The split limits tuning against the same
items, not contamination. Treat the comparison between systems on a shared
model as the signal, and read absolute numbers on public data as an upper
bound. The authored format, planning and recovery items are the only content
here that was never public before this package.

## Honest limits

- Mechanical de-duplication (identical prompts, repeated code entry points,
  near-identical task prose) is not proof that items test distinct skills.
- `number` tasks reuse GSM8K reference answers, so their correctness inherits
  upstream label quality.
- Recovery scenarios exercise orchestration behavior with scripted providers.
  They say nothing about answer quality or model ability.
