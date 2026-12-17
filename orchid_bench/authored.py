"""Independently authored exact-format and constrained-planning problems."""

FORMAT_CASES = [
    ("json-types", 'Output only JSON with keys name="Orchid", active=true, retries=0, notes=null. Use the specified JSON types.', {"name": "Orchid", "active": True, "retries": 0, "notes": None}),
    ("nested-json", 'Encode the path /tmp/a and the two tags blue and red as JSON: keys path and tags, tags in that order. Output only JSON.', {"path": "/tmp/a", "tags": ["blue", "red"]}),
    ("json-escape", 'Output only a JSON object with one key, message. Its value is the 5 characters hello, then a newline, then the 7 characters "world" with its two double-quote characters included.', {"message": 'hello\n"world"'}),
    ("csv-quote", 'Return exactly two CSV lines. Header: name,note. Data: name is Ada and note is hello, world. Use RFC 4180 quoting and no other text.', 'name,note\nAda,"hello, world"'),
    ("tsv", 'Output a TSV table with header key then value, and rows alpha then 7 and beta then 9. Use actual tab characters, not spaces. No extra text.', 'key\tvalue\nalpha\t7\nbeta\t9'),
    ("xml-escape", 'Output exactly one XML element named note containing the text A & B < C. Escape XML special characters. No attributes or extra text.', '<note>A &amp; B &lt; C</note>'),
    ("ordered-labels", 'Sort these labels by numeric suffix ascending, not lexicographically: job-12, job-2, job-1. Output one label per line, no bullets.', 'job-1\njob-2\njob-12'),
    ("unicode", 'Normalize the text cafe\u0301 to Unicode NFC and output only that word. Do not remove accents.', 'caf\u00e9'),
    ("markdown-table", 'Output exactly this two-column Markdown table with names A and B, counts 2 and 5, and headers Name and Count. Use rows | Name | Count |, | --- | --- |, and the same spacing for the data rows.', '| Name | Count |\n| --- | --- |\n| A | 2 |\n| B | 5 |'),
    ("no-prose", 'Classify 91 as prime or composite. Output only the uppercase word PRIME or COMPOSITE, with no punctuation.', 'COMPOSITE'),
    ("json-projection", 'Given {"id":17,"secret":"omit","enabled":false}, output only JSON retaining id and enabled without converting their types.', {"id": 17, "enabled": False}),
    ("line-protocol", 'Produce exactly three lines: BEGIN, the lowercase hexadecimal representation of decimal 255 without a prefix, END. No blank lines or fences.', 'BEGIN\nff\nEND'),
]

PLANNING_CASES = [
    ("release-dependencies", 'A release has steps build, test, sign, publish. Test requires build; sign requires test; publish requires sign. Return the only valid ordering as a JSON array.', ["build", "test", "sign", "publish"]),
    ("single-machine-deadlines", 'One machine starts at minute 0. Job A takes 4 minutes and is due by 9; B takes 2 and is due by 3; C takes 3 and is due by 6. Jobs cannot overlap or be interrupted. Return the only order meeting every deadline as a JSON array of job letters.', ["B", "C", "A"]),
    ("timezone-meeting", 'On 2025-01-15, London is UTC+0 and Tokyo UTC+9. London can meet 08:00-10:00 local; Tokyo 18:00-20:00 local. Return the overlap in UTC as JSON keys start and end in HH:MM.', {"start": "09:00", "end": "10:00"}),
    ("rollback-order", 'Deployment actions completed in order: create_table, copy_rows, switch_reads. A failure now requires undoing all actions in reverse dependency order. Each undo is named undo_ followed by its action. Return the rollback list as JSON.', ["undo_switch_reads", "undo_copy_rows", "undo_create_table"]),
    ("route-cost", 'Undirected routes cost: A-B 4, A-C 1, C-B 2, B-D 1, C-D 7. Start at A and reach D at minimum cost. Return JSON with keys route as an array of vertices and cost as an integer.', {"route": ["A", "C", "B", "D"], "cost": 4}),
    ("interval-bookings", 'A room is free all day. Requests are A [09:00,10:30), B [10:00,11:00), C [10:30,11:00), D [11:00,12:00). Choose the unique maximum-cardinality compatible subset and return its labels in time order as a JSON array.', ["A", "C", "D"]),
    ("inventory-recipe", 'Make 3 kits. Each kit needs 2 bolts and 1 panel. Stock has 4 bolts and 5 panels. Buy only what is missing. Return JSON with bolts and panels as nonnegative purchase counts.', {"bolts": 2, "panels": 0}),
    ("two-worker-dag", 'Two identical workers start at minute 0. Tasks A and B take 3 and 5 minutes. C takes 4 minutes and requires A. D takes 2 minutes and requires B and C. No other constraints. Return the earliest completion time as JSON {"minutes": integer}.', {"minutes": 9}),
    ("batch-sizing", 'A factory needs exactly 17 units. It may run batches of 4 units costing 5 dollars or batches of 3 units costing 4 dollars. Minimize total cost, with no excess production. Return JSON with keys batches_of_4, batches_of_3, and cost.', {"batches_of_4": 2, "batches_of_3": 3, "cost": 22}),
    ("incident-selection", 'Only one incident can be addressed now. Policy: confirmed data loss outranks outage, which outranks degraded latency; within a class choose the oldest. Tickets: X latency opened 08:00, Y outage 09:00, Z data loss 09:30. Return JSON with selected ticket and policy class using keys ticket and class.', {"ticket": "Z", "class": "data loss"}),
    ("load-balancing", 'Assign indivisible jobs lasting 8, 7, 6, 5 minutes to two identical machines to minimize the finishing time. Return JSON with makespan and machines, putting each machine list in descending order and the list beginning with 8 first.', {"makespan": 13, "machines": [[8, 5], [7, 6]]}),
    ("constraint-menu", 'Choose exactly two different dishes. Soup costs 4 and is vegan, salad costs 6 and is vegan, pasta costs 7 and is vegetarian only. Budget is 11 and at least one dish must be vegan. Maximize total cost. Return the alphabetically sorted chosen dish names as a JSON array.', ["pasta", "soup"]),
]


def tasks():
    rows = []
    for name, prompt, expected in FORMAT_CASES:
        rows.append(dict(id="ob-format-" + name, category="format", kind="json" if isinstance(expected, (dict, list)) else "exact", prompt=prompt, expected=expected, group="format-contracts", source="independent-author"))
    for name, prompt, expected in PLANNING_CASES:
        rows.append(dict(id="ob-plan-" + name, category="planning", kind="json", prompt=prompt + " Output only JSON, no code fences or explanation.", expected=expected, group="constrained-planning", source="independent-author"))
    return rows
