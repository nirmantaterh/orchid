"""Properties of the Tracer and AgentState across random multi-iteration runs.

A random script of spans (success, handled failure, token counts, confidences)
is replayed through ``Tracer`` and mirrored in ``AgentState``. The tests check
that trace totals add up, errors are redacted when asked, every export format
round-trips, and state transitions never lose history or leave a bad value.
"""

import json
import sqlite3

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from core.state import AgentState
from goal_interpreter.schema import GoalInterpretation
from tracing.tracer import Tracer

AGENTS = ["planner", "executor", "critic", "reflection", "controller"]
SETTINGS = settings(max_examples=120, deadline=None, suppress_health_check=list(HealthCheck))
span_plan = st.lists(
    st.tuples(
        st.integers(0, 3), st.sampled_from(AGENTS), st.booleans(),
        st.floats(0, 1), st.integers(0, 500), st.text("ab SECRET-9", max_size=30),
    ),
    max_size=14,
)


def _replay(plan, *, redact):
    tracer = Tracer(run_id="run-prop", redact_errors=redact)
    for iteration, agent, ok, confidence, tokens, summary in plan:
        try:
            with tracer.agent_span(agent, summary, iteration) as span:
                span.confidence = confidence
                span.token_usage = tokens
                span.output_summary = summary
                if not ok:
                    raise ValueError(f"boom SECRET-9 {summary}")
        except ValueError:
            pass
    for iteration in sorted({p[0] for p in plan}):
        tracer.close_iteration(iteration, [p[1] for p in plan if p[0] == iteration], "continue")
    tracer.finish("succeeded", [])
    return tracer


@SETTINGS
@given(plan=span_plan, redact=st.booleans())
def test_trace_totals_redaction_and_exports_agree(plan, redact, tmp_path_factory):
    tracer = _replay(plan, redact=redact)
    trace = tracer.build(goal="g")
    entries = [e for it in trace.iterations for e in it.entries]

    assert trace.total_iterations == len({p[0] for p in plan})
    assert len(entries) == len(plan)
    if all(p[4] > 0 for p in plan):  # explicit counts are summed exactly, never estimated
        assert trace.total_tokens == sum(p[4] for p in plan)
    for it in trace.iterations:
        assert 0.0 <= it.overall_confidence <= 1.0
        assert it.confidence_variance >= 0.0
        assert all(e.iteration == it.iteration for e in it.entries)
    failed = [e for e in entries if not e.success]
    assert len(failed) == sum(1 for p in plan if not p[2])
    if redact:
        assert all("SECRET-9" not in (e.error or "") for e in failed)
        assert all(e.error == "ValueError" for e in failed)

    out = tmp_path_factory.mktemp("trace")
    tracer.save_json(out / "t.json")
    loaded = json.loads((out / "t.json").read_text(encoding="utf-8"))
    assert loaded["run_id"] == "run-prop"
    assert len(loaded["iterations"]) == trace.total_iterations
    tracer.save_sqlite(out / "t.sqlite")
    con = sqlite3.connect(out / "t.sqlite")
    try:
        names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert names, "sqlite export created no tables"
        assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        con.close()


actions = st.lists(
    st.one_of(
        st.tuples(st.just("conf"), st.sampled_from(AGENTS), st.floats(0, 1)),
        st.tuples(st.just("save"), st.sampled_from(["", "continue", "replan"]), st.just(0.0)),
        st.tuples(st.just("next"), st.booleans(), st.just(0.0)),
        st.tuples(st.just("trace"), st.text(max_size=400), st.just(0.0)),
    ),
    max_size=30,
)


@SETTINGS
@given(script=actions, bad=st.sampled_from([-0.1, 1.1, float("nan"), float("inf")]))
def test_state_never_loses_history_or_accepts_bad_confidence(script, bad):
    state = AgentState.initial("goal", GoalInterpretation(goal="goal"), 50)
    saved_iterations: list[int] = []
    for kind, a, b in script:
        before = state
        if kind == "conf":
            state = state.record_confidence(a, b)
            assert state.confidence_history[state.iteration][a] == b
        elif kind == "save":
            state = state.save_iteration(a)
            saved_iterations.append(state.iteration)
        elif kind == "next":
            state = state.next_iteration(keep_plan=a)
            assert state.iteration == before.iteration + 1
            assert state.execution_result is None and state.critique is None
            assert (state.current_plan is None) == (not a) or before.current_plan is None
        else:
            state = state.add_trace("planner", a)
            assert len(state.trace[-1].summary) <= 300
        assert before.history == state.history[: len(before.history)] or kind == "save"
        assert state.iteration >= before.iteration
    assert {r.iteration for r in state.history} == set(saved_iterations)
    assert len(state.history) == len(set(saved_iterations))  # one record per iteration
    with pytest.raises(ValueError):
        state.record_confidence("planner", bad)
