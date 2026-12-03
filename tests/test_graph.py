import sqlite3

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from runway_sentinel.graph import Ctx, build_graph, facts_for_brief, template_brief, ungrounded_numbers


def _start(g, tid, scenario="late_whale", ctx=None):
    cfg = {"configurable": {"thread_id": tid}}
    out = g.invoke({"scenario": scenario, "question": "cash outlook?"}, cfg, context=ctx or Ctx())
    return cfg, out


def test_pauses_for_human_approval():
    g = build_graph(InMemorySaver())
    cfg, out = _start(g, "t1")
    assert out["__interrupt__"][0].value["type"] == "approve_cash_plan"
    assert "brief" not in g.get_state(cfg).values
    assert g.get_state(cfg).next == ("human_approval",)


def test_approve_writes_brief():
    g = build_graph(InMemorySaver())
    cfg, _ = _start(g, "t2")
    out = g.invoke(Command(resume={"decision": "approve", "approver": "CEO"}), cfg, context=Ctx())
    assert out["status"] == "done" and "Northwind Retail" in out["brief"]


def test_reject_ends_without_brief():
    g = build_graph(InMemorySaver())
    cfg, _ = _start(g, "t3")
    out = g.invoke(Command(resume={"decision": "reject", "approver": "CEO"}), cfg, context=Ctx())
    assert out["status"] == "rejected" and "brief" not in out


def test_revise_replans_then_waits_again():
    g = build_graph(InMemorySaver())
    cfg, _ = _start(g, "t4")
    out = g.invoke(Command(resume={"decision": "revise", "exclude": ["chase:Northwind Retail"]}), cfg, context=Ctx())
    assert "__interrupt__" in out
    ids = [a["id"] for a in g.get_state(cfg).values["actions"]["recommended"]]
    assert "chase:Northwind Retail" not in ids


def test_checkpoint_survives_process_restart(tmp_path):
    db = tmp_path / "cp.sqlite"
    g1 = build_graph(SqliteSaver(sqlite3.connect(db, check_same_thread=False)))
    cfg, _ = _start(g1, "persist")
    # brand-new graph + connection, as after a server restart
    g2 = build_graph(SqliteSaver(sqlite3.connect(db, check_same_thread=False)))
    out = g2.invoke(Command(resume={"decision": "approve", "approver": "CFO"}), cfg, context=Ctx())
    assert out["status"] == "done"


def test_planner_routes_by_question():
    g = build_graph(InMemorySaver())
    cfg = {"configurable": {"thread_id": "route"}}
    g.invoke({"scenario": "burn_cliff", "question": "Can we afford the hiring plan?"}, cfg, context=Ctx())
    s = g.get_state(cfg).values
    assert s["plan"]["specialists"] == ["workforce"]
    assert set(s["findings"]) == {"workforce"}
    assert s["risk"]["top_driver"] == "Planned hires"


def test_llm_brief_used_when_grounded_and_rejected_when_not():
    g = build_graph(InMemorySaver())
    cfg, _ = _start(g, "fx")
    fx = facts_for_brief(g.get_state(cfg).values | {"approval": {"approver": "CEO"}})
    good = "Cash breaches in week 3; lowest balance $860,000. Northwind Retail owes $840,000."
    bad = "Cash breaches in week 3; we are short $4,200,000."
    assert ungrounded_numbers(good, fx) == []
    assert ungrounded_numbers(bad, fx) == ["$4,200,000"]

    for text, expect_llm in ((good, True), (bad, False)):
        g = build_graph(InMemorySaver())
        llm = FakeListChatModel(responses=[text])  # planner's structured call fails -> keyword fallback
        cfg, _ = _start(g, f"llm-{expect_llm}", ctx=Ctx(llm=llm))
        out = g.invoke(Command(resume={"decision": "approve"}), cfg, context=Ctx(llm=FakeListChatModel(responses=[text])))
        assert (out["brief"] == text) is expect_llm
        if not expect_llm:
            assert out["brief"] == template_brief(facts_for_brief(out))


@pytest.mark.parametrize("scenario", ["healthy", "late_whale", "ap_cluster", "burn_cliff"])
def test_template_brief_is_always_grounded(scenario):
    g = build_graph(InMemorySaver())
    cfg, _ = _start(g, scenario, scenario)
    out = g.invoke(Command(resume={"decision": "approve"}), cfg, context=Ctx())
    assert ungrounded_numbers(out["brief"], facts_for_brief(out)) == []
