# Task kinds: learning a hidden project rule from failed checks

An experiment, not a product claim. Orchid's lesson memory is tested on projects that each hide one house rule
(for example "amounts are in dollars, not cents"). A task passes only when a code check accepts the answer.

## Contents
- `task_kinds.py`: 42 hidden rules in three kinds (SQL, JSON, documents), task builder and graders.
  Grading uses code only (in-memory sqlite3, json, text compare). No model grades anything.
- `task_kinds_dev.py`: 6 extra SQL rules used for one failed follow-up check.
- `test_task_kinds.py`: 27 tests. For every project, an answer that follows the rule passes and a correct
  answer that ignores the rule fails.
- `results.json`: the analysis of the final run (rates, comparisons, learner-over-oracle ratios).

Run the tests: `python -m pytest -q experiments/task_kinds`.
The run harness, the raw answers and the model calls are not published here. They live in a private `eval/` folder.

## Result (one run, llama-3.1-8b, 36 projects, 8 tests each)
| Method | Pass rate |
|---|---|
| No memory | 4.2% |
| Newest lesson only | 14.6% |
| Mem0 | 11.1% |
| ACE | 17.0% |
| Ungated lessons | 17.4% |
| **Orchid** | **59.4%** |
| Orchid, deepseek-chat writes the lessons (post hoc, same projects) | 63.5% |
| Told the rule in text (oracle) | 74.0% |

Orchid's lead over each other method is above 0 with a 95% bootstrap interval over projects
(+55 vs no memory, +48 vs Mem0, +42 vs ACE, +45 vs newest).

By kind, Orchid as a share of the told-the-rule score: SQL 52%, JSON 110% (the model often ignores a rule even
when told it, so that ceiling is low), documents 84%. Rules that change partway: 51%, against 63.5% for fixed rules.

## Limits
- Our own small tasks, one 8B model, one seed, 8 tests per project. No public benchmark number.
- Needs an automatic pass/fail check. It cannot learn a rule from a vague signal.
- SQL is weak: it did not learn computed values (cents to dollars), "biggest first" or amount thresholds.
- Two follow-ups on 6 fresh SQL rules (told-the-rule arm: 20/48): 6 candidate lessons with longer examples scored
  0/48 and 1/48. A stronger lesson writer (deepseek-chat, 8B still solving) scored 6/48. It found a rule for 2 of 6
  projects. A small gain, far below the 80% goal.
- The 63.5% run is post hoc: the writer was chosen after SQL failed on these same projects. Its gain over 59.4% is +4.2
  points with a 95% interval of -4.5 to +13.9, so it is not proven. SQL rose from 39.6% to 51.0%.
- Mem0 and ACE ran with this pipeline's feedback and a custom instruction for Mem0. This is not a public ranking.
- The frozen-input hashes of the runner files changed after the run, because later SQL-gate options were added.
  All 2,016 saved answers were re-graded with the final grader code: 0 mismatches.
