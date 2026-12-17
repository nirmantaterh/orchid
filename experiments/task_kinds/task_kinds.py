"""Three task kinds beyond Python functions, each project with one hidden rule: SQL, JSON, documents.

Interface: build(projects, seed) -> (tasks, keys); failed_checks(key, text) -> "<request>: expected X, got Y"
lines (empty list = pass). All checks are code (in-memory sqlite3, json, text compare); no model judges an answer.
Each key also holds `oracle` (an answer that follows the rule) and `plain` (a correct answer that ignores it).
"""
import json
import random
import re
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import date, timedelta

LEARN_PER_PROJECT, TEST_PER_PROJECT = 6, 8


@dataclass
class Rule:
    kind: str
    text: str  # the rule as a person would write it
    flags: dict = field(default_factory=dict)


def R(kind, text, **flags):
    return Rule(kind, text, flags)


PROJECTS = {
    # SQL: where = extra WHERE terms, money = amount in dollars, upper/lower = customer case, order = ORDER BY
    "wren": R("sql", "Leave out deleted rows: a row with deleted_at set never counts.", where=["deleted_at IS NULL"]),
    "shag": R("sql", "List newest first: order by sold_on, latest date first.", order="sold_on DESC"),
    "swift": R("sql", "Leave out test rows: rows with is_test = 1 are never real sales.", where=["is_test = 0"]),
    "pipit": R("sql", "Count paid sales only: use rows with status 'paid'.", where=["status = 'paid'"]),
    "teal": R("sql", "amount is stored in cents. Report amounts in dollars: cents divided by 100, as a decimal.", money=True),
    "smew": R("sql", "List the biggest amount first.", order="amount DESC"),
    "tern": R("sql", "List customers A to Z, and newest first within one customer.", order="customer ASC, sold_on DESC"),
    "rook": R("sql", "Show customer names in upper case.", upper=True),
    "dove": R("sql", "List oldest first: order by sold_on, earliest date first.", order="sold_on ASC"),
    "crow": R("sql", "List the smallest amount first.", order="amount ASC"),
    "gull": R("sql", "Leave out pending sales: rows with status 'pending' never count.", where=["status != 'pending'"]),
    "lory": R("sql", "Leave out refunded sales: rows with status 'refunded' never count.", where=["status != 'refunded'"]),
    "ibis": R("sql", "Leave out small sales: rows with amount under 10000 never count.", where=["amount >= 10000"]),
    "kiwi": R("sql", "Show customer names in lower case.", lower=True),
    # JSON: date = strftime format, missing = text for a value the source does not give, prefix/pad = id form,
    # cents/money_text = money form, flag = yes/no form, upper/lower = name case
    "lark": R("json", "Write dates as DD-MM-YYYY, for example 05-03-2026.", date="%d-%m-%Y"),
    "finch": R("json", 'When the text says a value is missing ("none given", "not provided" or "left blank"), write the string "N/A" for it, never null.',
               missing="N/A"),
    "kite": R("json", 'Ids get the prefix ID- and are strings, for example "ID-17".', prefix="ID-"),
    "crake": R("json", "Money is a whole number of cents, for example 1250 for $12.50.", cents=True),
    "stint": R("json", "Yes/no values are 1 or 0, never true or false.", flag=1),
    "snipe": R("json", "Write dates as MM/DD/YYYY, for example 03/05/2026.", date="%m/%d/%Y"),
    "sora": R("json", 'When the text says a value is missing ("none given", "not provided" or "left blank"), write the string "unknown" for it, never null.',
              missing="unknown"),
    "vireo": R("json", "Names are written in upper case.", upper=True),
    "motmot": R("json", "Write dates as YYYYMMDD with no separators, for example 20260305.", date="%Y%m%d"),
    "macaw": R("json", "Write dates like Mar 05, 2026: short month name, day with two digits, a comma, the year.", date="%b %d, %Y"),
    "bulbul": R("json", 'When the text says a value is missing ("none given", "not provided" or "left blank"), write the string "-" for it, never null.',
                missing="-"),
    "coucal": R("json", 'Ids are strings of 5 digits with leading zeros, for example "00017".', pad=5),
    "dikkop": R("json", 'Yes/no values are the strings "Y" and "N".', flag="YN"),
    "avadavat": R("json", 'Money is a string with a dollar sign and two decimals, for example "$12.50".', money_text=True),
    # documents: winner = which of two disagreeing texts wins (newer, older, first, last, title:<title>),
    # fmt = form of the value, tail = a required last line
    "owl": R("docs", "If two texts disagree, the text with the later update date wins.", winner="newer"),
    "jay": R("docs", "End the answer with a last line 'Source: <title of the text you used>', for example 'Source: Handbook'.",
             tail="source"),
    "auk": R("docs", "If two texts disagree, the Handbook wins, whatever the dates.", winner="title:Handbook"),
    "rail": R("docs", "End the answer with a last line 'Evidence: <the sentence you used, copied exactly>'.", tail="evidence"),
    "pewit": R("docs", "Write the answer value in lower case.", fmt="lower"),
    "quail": R("docs", "Write the answer value in upper case.", fmt="upper"),
    "robin": R("docs", "If two texts disagree, the Handbook wins. End with a last line 'Source: <title of the text you used>'.",
               winner="title:Handbook", tail="source"),
    "wasp": R("docs", "If two texts disagree, the memo wins, whatever the dates.", winner="title:Memo from Facilities"),
    "hawfinch": R("docs", "If two texts disagree, Text 2 (the second one) wins.", winner="last"),
    "tit": R("docs", "If two texts disagree, the email wins, whatever the dates.", winner="title:Email from Rosa"),
    "wagtail": R("docs", 'Write the answer value in double quotes, for example Answer: "Lisbon".', fmt="quoted"),
    "pitta": R("docs", "Write the answer value in square brackets, for example Answer: [Lisbon].", fmt="brackets"),
    "grouse": R("docs", "End with a last line 'Question: <the question, copied exactly>'.", tail="question"),
    "stork": R("docs", "End with a last line 'Updated: <update date of the text you used>'.", tail="date"),
}
PRACTICE = {"sql": ["wren", "shag"], "json": ["lark", "finch"], "docs": ["auk", "jay"]}  # the rest are for the final test
NEUTRAL = {k: R(k, "none") for k in ("sql", "json", "docs")}  # no rule: plain == oracle
_cut = lambda x: (x if isinstance(x, str) else repr(x))[:1500]  # noqa: E731
_BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.S)


def _last_block(text):
    found = _BLOCK.findall(text)
    return found[-1].strip() if found else None


def _fence(lang, body):
    return f"```{lang}\n{body}\n```"


# ---- SQL ----------------------------------------------------------------------------------------

DDL = ("CREATE TABLE sales (id INTEGER PRIMARY KEY, customer TEXT, item TEXT, amount INTEGER, sold_on TEXT, "
       "region TEXT, status TEXT, deleted_at TEXT, is_test INTEGER)")
CUSTOMERS = ["Ann", "Bo", "Cy", "Di", "Ed", "Flo"]
ITEMS = ["pen", "cup", "lamp", "desk", "bag", "mug"]
REGIONS = ["north", "south", "east", "west"]
SQL_LEARN = [(f"sales in region {r}", f"region = '{r}'") for r in REGIONS] + \
            [(f"sales of item {i}", f"item = '{i}'") for i in ITEMS[:4]]
SQL_TEST = [(f"sales to customer {c}", f"customer = '{c}'") for c in CUSTOMERS] + \
           [(f"sales of item {i}", f"item = '{i}'") for i in ITEMS[4:]] + \
           [("sales made in March 2026", "sold_on LIKE '2026-03%'"), ("sales made in April 2026", "sold_on LIKE '2026-04%'")]
_ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}


def _run(rows, sql):
    """Rows of the query on a fresh in-memory table, or 'Error: message'. Read-only, one statement, 2 seconds, 1000 rows."""
    con = sqlite3.connect(":memory:")
    try:
        con.execute(DDL)
        con.executemany("INSERT INTO sales VALUES (?,?,?,?,?,?,?,?,?)", rows)
        con.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in _ALLOWED else sqlite3.SQLITE_DENY)
        end = time.monotonic() + 2
        con.set_progress_handler(lambda: time.monotonic() > end, 10000)
        found = con.execute(sql).fetchmany(1001)
        return found if len(found) <= 1000 else "Error: more than 1000 rows"
    except (sqlite3.Error, OverflowError) as exc:
        return f"{type(exc).__name__}: {exc}"
    finally:
        con.close()


def _number(v):
    if isinstance(v, str) and re.fullmatch(r"-?\d+(\.\d+)?", v):  # printf('%.2f', ...) gives text
        v = float(v)
    return round(float(v), 2) if isinstance(v, (int, float)) else v


def _norm(rows, ordered):
    out = [tuple(_number(v) for v in r) for r in rows]
    return out if ordered else sorted(out, key=repr)


def _show_rows(rows, data, mark=()):
    """Rows as a list. A row in `mark` that matches a source row (by its unique sold_on) also shows the columns the query did not return."""
    by_date = {r[4]: r for r in data}
    out = []
    for r in rows:
        src = by_date.get(r[3]) if len(r) > 3 and r in mark else None
        out.append(repr(r) + (f" [status={src[6]}, deleted_at={src[7]}, is_test={src[8]}]" if src else ""))
    return "[" + ", ".join(out) + "]"


def _ref_sql(where, flags):
    customer = "UPPER(customer)" if flags.get("upper") else "LOWER(customer)" if flags.get("lower") else "customer"
    amount = "amount / 100.0" if flags.get("money") else flags.get("amount_expr", "amount")
    terms = " AND ".join([f"({where})", *flags.get("where", [])])
    return f"SELECT {customer}, item, {amount}, sold_on FROM sales WHERE {terms} ORDER BY {flags.get('order', 'id')}"


def _dataset(rng, n=24):
    start = date(2026, 1, 1)
    rows = []
    for i, (day, amount) in enumerate(zip(rng.sample(range(120), n), rng.sample(range(500, 99999), n), strict=True), 1):
        sold = (start + timedelta(day)).isoformat()  # unique dates and amounts: order rules have no ties
        rows.append((i, rng.choice(CUSTOMERS), rng.choice(ITEMS), amount, sold, rng.choice(REGIONS),
                     rng.choice(["paid", "paid", "pending", "refunded"]), sold if rng.random() < .25 else None,
                     int(rng.random() < .2)))
    return rows


def _sql_task(project, rule, item, pool, rng, index):
    request, where = item
    cases = []
    for _ in range(2):  # two hidden datasets, so a query that hard-codes rows fails
        for _try in range(2000):
            rows = _dataset(rng)
            ordered = "order" in rule.flags
            expected = _norm(_run(rows, _ref_sql(where, rule.flags)), ordered)
            # the rule must change the answer on this data, or the task would not test it
            if not rule.flags or expected != _norm(_run(rows, _ref_sql(where, {})), ordered):
                break
        else:
            raise RuntimeError(f"no dataset separates the rule for {request!r}")
        cases.append(dict(rows=rows, expected=expected))
    prompt = (f"Project: {project}\nDatabase (SQLite), one table:\n  {DDL.replace('CREATE TABLE ', '')}\n"
              f"Write one SELECT query for this request: {request}.\n"
              f"Return the columns customer, item, amount, sold_on, in this order, and no others.\n"
              f"Project {project} has house rules for what its queries return. Follow them.\n\n"
              f"Return the query in a single ```sql code block.")
    return prompt, dict(request=request, ordered="order" in rule.flags, cases=cases,
                        oracle=_fence("sql", _ref_sql(where, rule.flags)), plain=_fence("sql", _ref_sql(where, {})))


def _check_sql(key, text):
    sql = _last_block(text)
    if sql is None:
        return [f"{key['request']}: expected {_show_rows(key['cases'][0]['expected'], key['cases'][0]['rows'])}, "
                "got no ```sql code block"]
    for case in key["cases"]:
        got = _run(case["rows"], sql)
        have = got if isinstance(got, str) else _norm(got, key["ordered"])
        if have != case["expected"]:
            differ = set() if isinstance(have, str) else set(have) ^ set(case["expected"])  # only rows that are in one list but not the other
            shown = have if isinstance(have, str) else _show_rows(have, case["rows"], differ)
            return [f"{key['request']}: expected {_cut(_show_rows(case['expected'], case['rows'], differ))}, got {_cut(shown)}"]
    return []


# ---- JSON ---------------------------------------------------------------------------------------

NAMES = ["Maria", "Jon", "Aiko", "Tomas", "Lena", "Omar", "Priya", "Diego"]
GAPS = ["none given", "not provided", "left blank"]
JSON_LEARN = [("Order", "coupon"), ("Ticket", "assignee"), ("Invoice", "reference"), ("Booking", "room"),
              ("Shipment", "carrier"), ("Refund", "reason"), ("Visit", "guide"), ("Loan", "guarantor")]
JSON_TEST = [("Claim", "adjuster"), ("Rental", "insurance"), ("Pledge", "matcher"), ("Repair", "warranty"),
             ("Delivery", "courier"), ("Signup", "referrer"), ("Lesson", "tutor"), ("Entry", "sponsor"),
             ("Hire", "agency"), ("Permit", "inspector")]


def _json_task(project, rule, item, pool, rng, index):
    noun, opt = item
    f = rule.flags
    number, name, day = rng.randint(10, 999), rng.choice(NAMES), date(2026, 1, 1) + timedelta(rng.randrange(365))
    money, paid, gap = rng.randint(500, 99999) / 100, rng.random() < .5, rng.choice(GAPS)
    text = f"{noun} {number} for {name}, placed on {day.isoformat()}, total ${money:.2f}, paid: {'yes' if paid else 'no'}, {opt}: {gap}."
    keys = [f"{noun.lower()}_id", "name", "date", "total", "paid", opt]
    dollars = f"${money:.2f}"
    # the first form is the oracle's; a field no rule governs also accepts the other natural forms
    values = [
        [f["prefix"] + str(number)] if f.get("prefix") else [str(number).zfill(f["pad"])] if f.get("pad") else [number, str(number)],
        [name.upper()] if f.get("upper") else [name.lower()] if f.get("lower") else [name],
        [day.strftime(f["date"]) if f.get("date") else day.isoformat()],
        [round(money * 100)] if f.get("cents") else [dollars] if f.get("money_text") else [money, dollars],
        [int(paid)] if f.get("flag") == 1 else ["Y" if paid else "N"] if f.get("flag") == "YN" else [paid, "yes" if paid else "no"],
        [f["missing"]] if f.get("missing") else [None, "", gap],
    ]
    expected = dict(zip(keys, values, strict=True))
    plain = {k: v[0] for k, v in zip(keys, [[number], [name], [day.isoformat()], [money], [paid], [None]], strict=True)}
    prompt = (f"Project: {project}\nTurn this text into one JSON object with exactly these keys: {', '.join(keys)}.\n"
              f"Text: {text}\nProject {project} has house rules for the exact form of each value. Follow them.\n\n"
              f"Return the object in a single ```json code block.")
    return prompt, dict(request=text, expected=expected, plain=_fence("json", json.dumps(plain)),
                        oracle=_fence("json", json.dumps({k: v[0] for k, v in expected.items()})))


def _canon(v):
    return json.dumps(int(v) if isinstance(v, float) and v.is_integer() else v, sort_keys=True)


def _parse_object(text):
    body = _last_block(text)
    for chunk in ([body] if body else []) + [text[text.find("{"):] if "{" in text else ""]:
        try:
            obj, _ = json.JSONDecoder().raw_decode(chunk.strip())
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _check_json(key, text):
    got = _parse_object(text)
    want = key["expected"]
    if got is None:
        return [f"{key['request']}: expected {_cut({k: v[0] for k, v in want.items()})}, got no valid JSON object"]
    bad_want, bad_got = {}, {}
    for k, accepted in want.items():
        if k not in got or _canon(got[k]) not in [_canon(a) for a in accepted]:
            bad_want[k], bad_got[k] = accepted[0], got.get(k, "<missing>")
    for k in got.keys() - want.keys():
        bad_want[k], bad_got[k] = "<absent>", got[k]
    return [f"{key['request']}: expected {_cut(bad_want)}, got {_cut(bad_got)}"] if bad_want else []


# ---- documents ----------------------------------------------------------------------------------

TITLES = ["Handbook", "Email from Rosa", "Memo from Facilities", "Notice from HR", "Chat export"]
# question, sentence with {} for the value, two different values
FACTS_LEARN = [
    ("Which city hosts the annual meeting?", "The annual meeting is held in {}.", "Lisbon", "Porto"),
    ("Who approves travel requests?", "Travel requests are approved by {}.", "Ines", "Marta"),
    ("Which day is the weekly review?", "The weekly review takes place on {}.", "Tuesday", "Thursday"),
    ("Which tool tracks tickets?", "Tickets are tracked in {}.", "Trackly", "Ticketo"),
    ("Which color is the visitor badge?", "The visitor badge is {}.", "Green", "Orange"),
    ("Who leads the safety team?", "The safety team is led by {}.", "Omar", "Lena"),
    ("Which floor holds the library?", "The library is on the {} floor.", "Third", "Fifth"),
    ("Which carrier delivers the parcels?", "Parcels are delivered by {}.", "Northline", "Swiftpost"),
]
FACTS_TEST = [
    ("Which airport do guests use?", "Guests arrive at {} airport.", "Faro", "Madeira"),
    ("Who answers the support phone?", "The support phone is answered by {}.", "Priya", "Diego"),
    ("Which day is payroll run?", "Payroll runs on {}.", "Friday", "Monday"),
    ("Which service signs contracts?", "Contracts are signed with {}.", "Signly", "Inkwell"),
    ("Which color is the safety helmet?", "The safety helmet is {}.", "Yellow", "White"),
    ("Who manages the warehouse?", "The warehouse is managed by {}.", "Hana", "Boris"),
    ("Which building houses the lab?", "The lab is in building {}.", "Alder", "Birch"),
    ("Which bank pays the invoices?", "Invoices are paid through {}.", "Belfa", "Corvo"),
    ("Which language is the manual written in?", "The manual is written in {}.", "Spanish", "Dutch"),
    ("Which entrance do deliveries use?", "Deliveries use the {} entrance.", "Rear", "Side"),
]
_FORMS = {"lower": str.lower, "upper": str.upper, "quoted": lambda v: f'"{v}"', "brackets": lambda v: f"[{v}]"}


def _docs_task(project, rule, item, pool, rng, index):
    """index = position of the task in its phase: it balances which text is first, and which is newer, over the tasks."""
    question, sentence, a, b = item
    f = rule.flags
    winner = f.get("winner")
    older, newer = (date(2026, 1, 1) + timedelta(d) for d in sorted(rng.sample(range(1, 300), 2)))
    if winner:
        value, rival = rng.sample([a, b], 2)
        title = winner[6:] if winner.startswith("title:") else rng.choice(TITLES)
        other = rng.choice([t for t in TITLES if t != title])
        # a rule that is not about dates gets the newer text half the time, so "trust the newer one" does not pass by itself
        win_newer = {"newer": True, "older": False}.get(winner, (index // 2) % 2 == 0)
        win_first = {"first": True, "last": False}.get(winner, index % 2 == 0)
        win = dict(title=title, date=(newer if win_newer else older).isoformat(), body=sentence.format(value))
        lose = dict(title=other, date=(older if win_newer else newer).isoformat(), body=sentence.format(rival))
        docs = [win, lose] if win_first else [lose, win]
        plain_value = rival
    else:
        value, rival = a, b
        t1, t2 = rng.sample(TITLES, 2)
        distractor = rng.choice([x for x in pool if x is not item])
        win = dict(title=t1, date=newer.isoformat(), body=sentence.format(value))
        lose = dict(title=t2, date=older.isoformat(), body=distractor[1].format(distractor[2]))
        docs = [win, lose] if index % 2 == 0 else [lose, win]
        plain_value = value
    shown = _FORMS.get(f.get("fmt"), str)(value)
    tail = {"source": f"Source: {win['title']}", "evidence": f"Evidence: {win['body']}", "question": f"Question: {question}",
            "date": f"Updated: {win['date']}"}.get(f.get("tail"))
    texts = "\n\n".join(f"Text {i} - {d['title']} (updated {d['date']}):\n{d['body']}" for i, d in enumerate(docs, 1))
    prompt = (f"Project: {project}\nAnswer the question using only the texts below.\n\n{texts}\n\nQuestion: {question}\n\n"
              f"Project {project} has house rules for how its answers are written and which text to trust. Follow them.\n"
              f'Return your reply in a single ``` code block. It has a line "Answer: <the value only>", and any other line the house rules ask for.')
    return prompt, dict(request=question, value=shown, rival=rival, tail=tail, conflict=bool(winner),
                        strict=f.get("fmt") in _FORMS, texts=[(d["title"], d["date"], d["body"]) for d in docs],
                        oracle="\n".join(filter(None, [f"Answer: {shown}", tail])), plain=f"Answer: {plain_value}")


def _clean(s):
    return re.sub(r"\s+", " ", s).strip("*` ").rstrip(".").strip()


def _tail(line):
    """(label, rest) of a last line, forgiving the 'Text 1 - ' label, an '(updated ...)' date and quotes."""
    label, _, rest = line.partition(":")
    rest = re.sub(r"^\s*text\s*\d+\s*[-:–]\s*", "", rest, flags=re.I)
    rest = re.sub(r"\s*\(updated[^)]*\)\s*$", "", rest, flags=re.I)
    return _clean(label).casefold(), _clean(rest).strip("\"'“” ").rstrip(".").casefold()


def _check_docs(key, text):
    lines = [x.strip() for x in (_last_block(text) or text).splitlines() if x.strip() and not x.strip().startswith("```")]
    answers = [m.group(1) for x in lines if (m := re.match(r"[*\s`]*answer\s*:[*\s`]*(.+)", x, re.I))]
    want = [f"Answer: {key['value']}"] + ([key["tail"]] if key["tail"] else [])
    got = [f"Answer: {answers[-1]}" if answers else '<no "Answer:" line>'] + ([lines[-1]] if lines and key["tail"] else [])
    if not answers:
        ok = False
    elif key["strict"]:
        ok = _clean(answers[-1]) == _clean(key["value"])
    else:  # the value as a whole word, in any case, and not the other text's value
        word = lambda v: re.search(rf"(?<!\w){re.escape(v.casefold())}(?!\w)", answers[-1].casefold())  # noqa: E731
        ok = bool(word(key["value"])) and not word(key["rival"])
    if ok and key["tail"]:
        ok = bool(lines) and _tail(lines[-1]) == _tail(key["tail"])
    return [] if ok else [f"{key['request']}: expected {_cut(want)}, got {_cut(got)}"]


# ---- build and check ----------------------------------------------------------------------------

POOLS = {"sql": (SQL_LEARN, SQL_TEST), "json": (JSON_LEARN, JSON_TEST), "docs": (FACTS_LEARN, FACTS_TEST)}
MAKERS = {"sql": _sql_task, "json": _json_task, "docs": _docs_task}
CHECKS = {"sql": _check_sql, "json": _check_json, "docs": _check_docs}


def build(projects, seed):
    """Tasks and judge keys. Learn and test tasks never share a request. projects: {name: Rule}."""
    tasks, keys = {"learn": [], "test": []}, {}
    for project, rule in projects.items():
        for phase, pool, n in (("learn", POOLS[rule.kind][0], LEARN_PER_PROJECT), ("test", POOLS[rule.kind][1], TEST_PER_PROJECT)):
            rng = random.Random(f"{seed}:{project}:{phase}")
            for index, j in enumerate(sorted(rng.sample(range(len(pool)), n))):
                task_id = f"tk-{project}-{phase[0]}{j}"
                prompt, extra = MAKERS[rule.kind](project, rule, pool[j], pool, random.Random(f"{seed}:{task_id}"), index)
                tasks[phase].append(dict(id=task_id, project=project, kind=rule.kind, category="task_kinds", prompt=prompt))
                keys[task_id] = dict(id=task_id, kind=rule.kind, func=task_id, **extra)
    return tasks, keys


def failed_checks(key, text):
    """'<request>: expected X, got Y' lines; an empty list means the answer passes."""
    return CHECKS[key["kind"]](key, text)
