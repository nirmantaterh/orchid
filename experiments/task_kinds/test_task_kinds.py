"""Offline check of the SQL, JSON and document task kinds: no model, no Docker, no spend.

Run: python -m pytest -q experiments/task_kinds
Every project: the answer that follows its hidden rule passes, a correct answer that ignores the rule fails.
"""
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task_kinds as tk  # noqa: E402

KINDS = ("sql", "json", "docs")
LINE = re.compile(r".+: expected .+, got .+", re.S)


@pytest.fixture(scope="module", params=(0, 1))
def built(request):
    tasks, keys = tk.build(tk.PROJECTS, request.param)
    return tasks, keys, [(t, keys[t["id"]]) for phase in tasks.values() for t in phase]


def key_of(name, index=0, seed=0):
    tasks, keys = tk.build({name: tk.PROJECTS[name]}, seed)
    return keys[tasks["test"][index]["id"]]


def fenced(lang, body):
    return f"```{lang}\n{body}\n```"


# ---- shape -------------------------------------------------------------------------------------

def test_rules_per_kind():
    for kind in KINDS:
        names = [n for n, r in tk.PROJECTS.items() if r.kind == kind]
        assert len(names) >= 14
        assert len(tk.PRACTICE[kind]) == 2 and set(tk.PRACTICE[kind]) <= set(names)
    texts = [r.text for r in tk.PROJECTS.values()]
    assert len(set(texts)) == len(texts)


def test_shape(built):
    tasks, keys, pairs = built
    ids = [t["id"] for t, _ in pairs]
    assert len(ids) == len(set(ids)) and set(ids) == set(keys)
    for name in tk.PROJECTS:
        for phase, n in (("learn", tk.LEARN_PER_PROJECT), ("test", tk.TEST_PER_PROJECT)):
            mine = [t for t in tasks[phase] if t["project"] == name]
            assert len(mine) == n
        assert not {t["prompt"] for t in tasks["learn"] if t["project"] == name} & \
            {t["prompt"] for t in tasks["test"] if t["project"] == name}
    for task, key in pairs:
        rule = tk.PROJECTS[task["project"]]
        assert task["kind"] == key["kind"] == rule.kind and task["project"] in task["prompt"]
        assert rule.text not in task["prompt"]  # the rule stays hidden


def test_build_is_deterministic():
    a, b = tk.build(tk.PROJECTS, 3), tk.build(tk.PROJECTS, 3)
    assert a == b and a != tk.build(tk.PROJECTS, 4)


# ---- both ways -----------------------------------------------------------------------------------

def test_rule_following_answer_passes(built):
    bad = [(t["id"], tk.failed_checks(k, k["oracle"])) for t, k in built[2] if tk.failed_checks(k, k["oracle"])]
    assert not bad, bad[:3]


def test_correct_answer_that_ignores_the_rule_fails(built):
    for task, key in built[2]:
        lines = tk.failed_checks(key, key["plain"])
        assert lines and all(LINE.fullmatch(x) for x in lines), task["id"]


@pytest.mark.parametrize("kind", KINDS)
def test_ignoring_answer_is_right_when_there_is_no_rule(kind):
    tasks, keys = tk.build({"ctrl": tk.NEUTRAL[kind]}, 0)
    for task in tasks["learn"] + tasks["test"]:
        key = keys[task["id"]]
        assert key["plain"] == key["oracle"]
        assert tk.failed_checks(key, key["plain"]) == [], task["id"]


# ---- SQL -----------------------------------------------------------------------------------------

def test_sql_bad_answers():
    key = key_of("wren")
    for text, part in (("no query here", "no ```sql"), (fenced("sql", "SELEC nothing"), "OperationalError"),
                       (fenced("sql", "DROP TABLE sales"), "not authorized"),
                       (fenced("sql", "SELECT customer FROM sales"), "got")):
        lines = tk.failed_checks(key, text)
        assert lines and part in lines[0], (text, lines)


def test_sql_cannot_write_or_run_two_statements():
    key = key_of("wren")
    for sql in ("DELETE FROM sales", "SELECT 1; DROP TABLE sales", "ATTACH DATABASE 'x.db' AS x"):
        assert tk.failed_checks(key, fenced("sql", sql))


def test_sql_hardcoded_rows_fail_on_the_second_dataset():
    key = key_of("wren")
    rows = key["cases"][0]["expected"]
    literal = " UNION ALL ".join("SELECT " + ", ".join(map(repr, r)) for r in rows)
    assert tk.failed_checks(dict(key, cases=key["cases"][:1]), fenced("sql", literal)) == []
    assert tk.failed_checks(key, fenced("sql", literal))


def test_sql_order_counts_only_when_a_rule_says_so():
    shuffled = key_of("wren")["oracle"].replace("ORDER BY id", "ORDER BY sold_on DESC")
    assert tk.failed_checks(key_of("wren"), shuffled) == []
    assert tk.failed_checks(key_of("shag"), key_of("shag")["oracle"].replace("DESC", "ASC"))


def test_sql_dollars_must_be_decimal():
    key = key_of("teal")
    assert tk.failed_checks(key, key["oracle"].replace("100.0", "100"))
    assert tk.failed_checks(key, key["oracle"].replace("amount / 100.0", "ROUND(amount * 1.0 / 100, 2)")) == []


# ---- JSON ----------------------------------------------------------------------------------------

def parsed(key):
    return json.loads(re.search(r"```json\n(.*?)```", key["oracle"], re.S).group(1))


def test_json_bad_answers():
    key = key_of("lark")
    obj = parsed(key)
    cases = {"not json": "no valid JSON", fenced("json", "{broken"): "no valid JSON",
             fenced("json", json.dumps({**obj, "extra": 1})): "extra",
             fenced("json", json.dumps({k: v for k, v in list(obj.items())[1:]})): "<missing>"}
    for text, part in cases.items():
        lines = tk.failed_checks(key, text)
        assert lines and part in lines[0], (text, lines)


def test_json_only_the_differing_fields_are_shown():
    key = key_of("lark")
    obj = parsed(key)
    date_key = next(k for k, v in obj.items() if re.fullmatch(r"\d\d-\d\d-\d{4}", str(v)))
    d, m, y = obj[date_key].split("-")
    line = tk.failed_checks(key, fenced("json", json.dumps({**obj, date_key: f"{y}-{m}-{d}"})))[0]
    assert date_key in line and len(line.split("expected", 1)[1]) < 120


def test_json_numbers_and_booleans():
    key = key_of("crake")  # money in cents
    obj = parsed(key)
    cents = "total"
    assert tk.failed_checks(key, fenced("json", json.dumps({**obj, cents: float(obj[cents])}))) == []
    assert tk.failed_checks(key, fenced("json", json.dumps({**obj, cents: obj[cents] / 100})))
    flag = key_of("stint")  # yes/no as 1 or 0
    fobj = parsed(flag)
    name = "paid"
    assert tk.failed_checks(flag, fenced("json", json.dumps({**fobj, name: bool(fobj[name])})))


# ---- documents -----------------------------------------------------------------------------------

def test_docs_bad_answers():
    key = key_of("jay")  # source named last
    answer, source = key["oracle"].splitlines()
    for text, part in (("I do not know", "no"), (f"{source}\n{answer}", "Source"), (answer, "Source")):
        lines = tk.failed_checks(key, text)
        assert lines and part in lines[0], (text, lines)
    assert tk.failed_checks(key, "Reading the texts closely.\n\n" + key["oracle"] + "\n") == []


def test_docs_case_matters_only_when_a_rule_says_so():
    lower = key_of("pewit")
    assert tk.failed_checks(lower, lower["oracle"].upper())
    plain = key_of("owl")
    assert tk.failed_checks(plain, plain["oracle"].lower()) == []


def test_docs_conflicting_texts_exist_only_with_a_winner_rule():
    for name, rule in tk.PROJECTS.items():
        if rule.kind != "docs":
            continue
        tasks, _ = tk.build({name: rule}, 0)
        has_conflict = bool(rule.flags.get("winner"))
        for task in tasks["test"]:
            assert ("Text 2" in task["prompt"]) and (task["prompt"].count("updated") == 2)
        key = key_of(name)
        assert (key["plain"] != key["oracle"]) and bool(key.get("conflict")) == has_conflict


# ---- fixes from the Opus review --------------------------------------------------------------------

def test_docs_no_rule_free_strategy_wins():
    """'Pick Text 1', 'pick Text 2', 'pick the newer', 'pick the older' and 'pick the Handbook' pass at most 70% of a project."""
    strategies = {"first": lambda t: t[0], "last": lambda t: t[1], "newer": lambda t: max(t, key=lambda x: x[1]),
                  "older": lambda t: min(t, key=lambda x: x[1]), "handbook": lambda t: next((x for x in t if x[0] == "Handbook"), t[0])}
    own = {"newer": "newer", "older": "older", "last": "last", "title:Handbook": "handbook"}
    for name, rule in tk.PROJECTS.items():
        if rule.kind != "docs" or not rule.flags.get("winner"):
            continue
        tasks, keys = tk.build({name: rule}, 0)
        for phase in ("learn", "test"):
            ks = [keys[t["id"]] for t in tasks[phase]]
            for label, pick in strategies.items():
                share = sum(pick(k["texts"])[2].endswith(k["oracle"].splitlines()[0].removeprefix("Answer: ") + ".")
                            or k["oracle"].splitlines()[0].removeprefix("Answer: ") in pick(k["texts"])[2] for k in ks) / len(ks)
                if own.get(rule.flags["winner"]) == label:
                    assert share == 1, (name, label)
                else:
                    assert share <= .7, (name, phase, label, share)


def test_json_natural_forms_of_ungoverned_fields_pass():
    key = key_of("lark")
    obj = parsed(key)
    gap = key["request"].rsplit(": ", 1)[1].rstrip(".")
    money = re.search(r"total (\$[\d.]+)", key["request"]).group(1)
    nat = {**obj, "paid": "yes" if obj["paid"] else "no", "total": money, list(obj)[-1]: gap}
    assert tk.failed_checks(key, fenced("json", json.dumps(nat))) == []
    assert tk.failed_checks(key, fenced("json", json.dumps({**obj, list(obj)[-1]: "N/A"})))  # a rule form is not natural


def test_docs_forgiving_answers():
    key = key_of("owl")
    value = key["oracle"].removeprefix("Answer: ")
    for text in (f"Answer: {value.lower()}", f"Answer: {value} airport", f"**Answer:** {value}", f"Answer: {value}."):
        assert tk.failed_checks(key, text) == [], text
    assert tk.failed_checks(key, f"Answer: {value} or {key['rival']}")
    src = key_of("jay")
    title = src["oracle"].splitlines()[1].removeprefix("Source: ")
    for last in (f"Source: Text 1 - {title}", f"Source: {title} (updated 2026-01-01)", f'source: "{title}"'):
        assert tk.failed_checks(src, src["oracle"].splitlines()[0] + "\n" + last) == [], last
    ev = key_of("rail")
    sentence = ev["oracle"].splitlines()[1].removeprefix("Evidence: ")
    assert tk.failed_checks(ev, ev["oracle"].splitlines()[0] + f'\nEvidence: "{sentence}"') == []


def test_sql_feedback_shows_the_columns_that_explain_the_rule():
    for name, column in (("wren", "deleted_at="), ("swift", "is_test="), ("pipit", "status=")):
        key = key_of(name)
        assert column in tk.failed_checks(key, key["plain"])[0]


def test_sql_text_numbers_and_runaway_queries():
    key = key_of("teal")
    assert tk.failed_checks(key, key["oracle"].replace("amount / 100.0", "printf('%.2f', amount / 100.0)")) == []
    runaway = "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT 'a', 'b', n, 'd' FROM r"
    lines = tk.failed_checks(key, fenced("sql", runaway))
    assert lines and "got" in lines[0]
