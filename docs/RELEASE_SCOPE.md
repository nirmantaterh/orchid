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

## Private fixture setup

A maintainer must provision a dedicated, ephemeral Linux runner with the label
`orchid-private-benchmark`. Do not use a developer's worktree or a runner that
executes untrusted pull requests. Configure an approval-protected GitHub
environment named `private-benchmark`. These are external setup steps, not
performed by this change.

Provision a trusted read-only snapshot outside the runner's checkout and
temporary directory. Its layout is:

```text
private-snapshot/
  data/
  sources/
```

Set the runner process environment variable `ORCHID_BENCHMARK_FIXTURES` to this
directory. Do not put fixture contents in workflow inputs, logs, Git, or
uploaded artifacts. The snapshot must match the unchanged benchmark freeze.

The authorized fixture custodian computes its fingerprint locally:

```bash
python scripts/stage_private_benchmark_fixtures.py --fingerprint /private/private-snapshot
```

Retain that digest with the snapshot's provenance and exact tested commit.
The fingerprint hashes sorted relative file names and file bytes in `data/`
and `sources/`, with length prefixes. It is not the independently frozen
runtime-test digest or a replacement for the benchmark's own freeze checks.
Changing a file or name changes the snapshot fingerprint.

Manually dispatch `Private benchmark contracts` for the exact candidate commit
and supply the trusted fingerprint. The workflow copies committed source into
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
commit, with the trusted snapshot fingerprint retained. Public CI alone is not
full benchmark validation. Until the private infrastructure is provisioned and
that run succeeds, the private validation gate remains unresolved.
