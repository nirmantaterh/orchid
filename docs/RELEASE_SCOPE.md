# Release scope and private benchmark fixtures

The branch retains the existing product code and the continual-learning changes.
No existing evaluation files or user artifacts are deleted.

## Public Git and packages

The following paths remain local-only:

- `orchid_bench/data/` and `orchid_bench/sources/`
- `eval/` and `eval_comparison.log`
- `reports/` and `research_notes/`

Git ignore rules protect ordinary staging. They do not prevent `git add -f`.
The CI tracked-file check rejects these paths even if force-added. Source
distribution rules and explicit wheel exclusions also keep the paths out of
release archives. CI checks archive file names without opening fixture payloads.
The benchmark code, notices, freeze metadata, and frozen tests remain unchanged.
Git attributes disable newline conversion for the frozen paths so their hashes
survive Windows and Linux checkouts.
Benchmark APIs that load datasets need a source checkout with private fixtures;
the installed public package does not supply those datasets.

## Public checks

```bash
python scripts/check_release_artifacts.py --tracked-root .
python -m pytest -q --ignore=tests/test_benchmark_contracts.py --cov --cov-report=term
python -m build --outdir dist
python scripts/check_release_artifacts.py --artifact-dir dist
```

Public CI runs the offline suite, including the unchanged independent runtime
tests. It does not collect the frozen benchmark contract module, which loads
judge keys and task assets during import. Those contracts run in the separate
private workflow, with no assertion changes.

Public CI now runs on every branch push and on pull requests. A PR checks out
its head commit explicitly, not GitHub's synthetic merge commit. Each job
compares the actual checkout SHA with the requested SHA and records `tested_sha`
in its outputs and step summary. Manual public runs accept a full lowercase
40-character `candidate_sha` when that workflow is available on the default
branch. Public jobs have no private fixtures or provider credentials.

## Before a push

Review the actual outgoing commit range and its file names, including
intermediate revisions where a secret could have been added and later deleted.
Reject private paths before reading any payloads. Scan only permitted code,
including pending local changes; do not scan the ignored worktree blindly.
Disable live credential verification so suspected values cannot be sent to a
provider. Use a synthetic positive control to confirm the scanner detects a
credential-shaped input. Retain the scope, tool version, skipped paths, and
reviewed false positives with the result.

A tracked-file or archive check is not a history or credential scan. A scoped
scan is not comprehensive security clearance. Protected benchmark source/tests
and private assets remain outside the assistant's payload inspection scope.
Any broader inspection needs explicit authorization and must still respect
the prohibition on reading judge keys or holdout prompts.

## Workflow bootstrap

GitHub requires a manually dispatched workflow to exist on the default branch.
The remote default was confirmed read-only as `master`. This feature branch
alone therefore cannot enable its private dispatch workflow.

Before a private run, obtain separate approval for a small, reviewed workflow
bootstrap on the default branch, or an alternative trusted execution route.
Do not merge the whole feature merely to enable its own release gate. Dispatch
from the reviewed default-branch workflow and supply the exact reviewed
candidate SHA as `candidate_sha`, plus the trusted fixture fingerprint.
The candidate must include the support scripts that the trusted workflow uses.
No bootstrap, PR, merge, workflow dispatch, or external configuration has been
performed by this change.

## Private fixture setup

A maintainer must provision a dedicated, ephemeral Linux runner with the label
`orchid-private-benchmark`. Do not use a developer's worktree or a runner that
executes untrusted pull requests. Configure an approval-protected GitHub
environment named `private-benchmark`. These are external setup steps, not
performed by this change.

Approvers must trust the complete candidate, workflow, dependency lock, and
dependency wheels, not just the continual-learning subset previously reviewed.
The runner must have no model-provider or production credentials.

Provision a reviewed, platform-specific dependency lock outside the candidate
checkout and set `ORCHID_PRIVATE_REQUIREMENTS` to it. Every entry must be an exact
version pin with one or more SHA-256 hashes. The lock must include all transitive
dependencies and the required build/test/provider packages. Conditional markers,
URLs, includes, editable entries, and pip directives are rejected by the input
checker. Comments and backslash continuations are supported.

Set `ORCHID_PRIVATE_WHEELHOUSE` to a trusted local directory containing only the
matching binary wheels. Retain the lock digest and artifact provenance. The
workflow installs those hash-checked dependencies without an index, before
restoring fixtures. It then installs candidate source with no dependency
resolution or build isolation and checks installed dependency consistency.
No dependency registry is needed during the private installation step.

Provision a trusted read-only snapshot outside the runner's checkout and
temporary directory. Its layout is:

```text
private-snapshot/
  data/
  sources/
```

Set the runner process environment variable `ORCHID_BENCHMARK_FIXTURES` to this
directory. Installation and test steps remove that pointer from their environment;
the restore step alone receives it. This is not a filesystem access control.
Do not put fixture contents in workflow inputs, logs, Git, or
uploaded artifacts. The snapshot must match the unchanged benchmark freeze.

The custodian must enforce fixture access and network policy on the runner:
dependency-install subprocesses must not be able to read the original snapshot,
and private fixture execution needs restricted public-network egress. Grant the
read-only access needed for restoration only after installation. This requires
runner-side isolation; YAML ordering, pip flags, hash pins, and log redirection
do not enforce a sandbox or a firewall. Confirm that policy and ephemeral-runner
disposal before approving private execution. Neither has been configured here.

The authorized fixture custodian computes its fingerprint locally:

```bash
python scripts/stage_private_benchmark_fixtures.py --fingerprint /private/private-snapshot
```

Retain that digest with the snapshot's provenance and exact tested commit.
The fingerprint hashes sorted relative file names and file bytes in `data/`
and `sources/`, with length prefixes. It is not the independently frozen
runtime-test digest or a replacement for the benchmark's own freeze checks.
Changing a file or name changes the snapshot fingerprint.

Manually dispatch `Private benchmark contracts` using the bootstrapped trusted
workflow, the full `candidate_sha`, and the trusted fingerprint. The workflow
checks out that exact candidate, compares and records its actual SHA, then copies source into
a disposable checkout, verifies a copied fixture snapshot against the pin,
and runs the full offline suite, including the unchanged frozen contracts.
It refuses pre-existing asset directories, overlapping source and checkout
paths, and symlinks. Temporary fixtures are removed afterward. The original
snapshot is never modified. Use an ephemeral runner so cancellation or a hard
runner failure cannot leave fixture copies for later jobs.

The private workflow has no pull-request trigger and uploads no artifacts.
Test output stays in the disposable checkout and is removed with it; CI emits
only the test process exit status, not assertion diagnostics or fixture values.
It is not model or accuracy evaluation. No private runner, environment, fixture
snapshot, or remote workflow has been configured or run by this change.

## Release gate

A release needs both public CI and the private workflow to pass for the same
actual `tested_sha`, with the trusted snapshot fingerprint and dependency-lock
provenance retained. Compare recorded SHAs and successful run results rather than
assuming branch names identify the same code. An integration/merge-commit change
needs its own matching runs. Public CI alone is not
full benchmark validation. Until the private infrastructure is provisioned and
that run succeeds, the private validation gate remains unresolved.
