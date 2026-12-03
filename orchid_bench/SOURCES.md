# Benchmark sources, revisions and licenses

All public data is vendored under `orchid_bench/sources/` at a pinned upstream
commit. The builder reads those bytes only; it makes no network request and it
never executes any downloaded program.

| Dataset | Upstream | Pinned revision | License | SHA-256 of vendored file |
| --- | --- | --- | --- | --- |
| GSM8K test split | https://github.com/openai/grade-school-math (`grade_school_math/data/test.jsonl`) | `3101c7d5072418e28b9008a6636bde82a006892c` | MIT (OpenAI) | `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14` |
| HumanEval | https://github.com/openai/human-eval (`data/HumanEval.jsonl.gz`) | `b9453e8f1865df0a0057a1383767caa400acfbcf` | MIT (OpenAI) | `b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef` |
| MBPP (task IDs 11-510, the upstream test split) | https://github.com/google-research/google-research/tree/master/mbpp (`mbpp/mbpp.jsonl`) | `2d88d558b4f8fb32f5023719b2ea3efe97a6ccd7` | CC BY 4.0 (Google Research) | `ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f` |
| Orchid `eval-v2` hand-written math, facts and logic items | this repository, branch `eval-v2`, `eval/tasks.py` | `dc3095c123adba1633ea2b04c0481459b6dbf41f` | same license as this repository | see `freeze.json` entry for `legacy_tasks.py` |

Attribution for the three public datasets:

- Cobbe et al., *Training Verifiers to Solve Math Word Problems*, 2021 (GSM8K).
- Chen et al., *Evaluating Large Language Models Trained on Code*, 2021 (HumanEval).
- Austin et al., *Program Synthesis with Large Language Models*, 2021 (MBPP).

Format and planning items in `orchid_bench/authored.py` and every recovery
scenario in `orchid_bench/recovery.py` were written for this package and are not
derived from any external benchmark.

## Sampling

`orchid_bench/build.py` uses `random.Random(0)`: 250 of the 1319 GSM8K test
rows, every HumanEval task, and 100 of the 500 MBPP test-split rows. Re-running
the builder on the same vendored bytes reproduces the same selection. The
builder refuses to overwrite an existing `freeze.json`.
