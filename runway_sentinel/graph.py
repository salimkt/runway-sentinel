"""The LangGraph multi-agent graph.

    START -> planner -> forecaster -> [receivables | payables | workforce] (parallel, via Send)
          -> risk_assessor -> action_planner -> human_approval (interrupt)
          -> approve: brief_writer -> END
          -> revise:  action_planner (with rejected actions excluded)
          -> reject:  END

The chat model travels in the *runtime context*, not in state, so the client's
API key is never serialised into a checkpoint.
"""

from __future__ import annotations

import json
import operator
import re
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, Send, interrupt
from pydantic import BaseModel, Field

from .tools import SPECIALIST_TOOLS, action_plan, cash_forecast

SPECIALISTS = tuple(SPECIALIST_TOOLS)


# ---------------------------------------------------------------- state & context


def merge(a: dict, b: dict) -> dict:
    return {**(a or {}), **(b or {})}


class State(TypedDict, total=False):
    scenario: str
    question: str
    plan: dict
    forecast: dict
    company: dict
    findings: Annotated[dict, merge]
    risk: dict
    actions: dict
    excluded: list[str]
    approval: dict
    brief: str
    status: str
    llm: dict  # provider + model id only; never the key
    trace: Annotated[list[dict], operator.add]


@dataclass
class Ctx:
    llm: BaseChatModel | None = None  # None -> offline deterministic mode


def _log(node: str, msg: str, **extra: Any) -> list[dict]:
    return [{"node": node, "msg": msg, **extra}]


def _money(x: float) -> str:
    return f"-${-x:,.0f}" if x < 0 else f"${x:,.0f}"


# ------------------------------------------------------------------------ planner


class RoutePlan(BaseModel):
    """Which specialist analysts to run for this question."""

    specialists: list[Literal["receivables", "payables", "workforce"]] = Field(
        description="Specialists whose analysis is needed. Pick all three when unsure.")
    focus: str = Field(description="One sentence on what the CEO actually needs to know.")


PLANNER_SYS = (
    "You are the chief of staff routing a CEO's cash question to finance specialists. "
    "receivables = customer collections and late payers; payables = vendor bills, renewals, taxes; "
    "workforce = payroll and hiring plan. Runway questions usually need all three."
)


def _keyword_route(q: str) -> list[str]:
    q = q.lower()
    picks = [s for s, words in {
        "receivables": ("customer", "collect", "receivable", "invoice", "late pay"),
        "payables": ("vendor", "bill", "payable", "renewal", "tax", "supplier"),
        "workforce": ("hire", "hiring", "payroll", "headcount", "salary"),
    }.items() if any(w in q for w in words)]
    return picks or list(SPECIALISTS)


def planner(state: State, runtime: Runtime[Ctx]) -> dict:
    q = state.get("question") or "What is our 13-week cash outlook and what should we do?"
    llm = runtime.context.llm if runtime.context else None
    if llm is not None:
        try:
            plan = llm.with_structured_output(RoutePlan).invoke(
                [SystemMessage(PLANNER_SYS), HumanMessage(q)])
            specs = sorted(set(plan.specialists)) or list(SPECIALISTS)
            return {"plan": {"specialists": specs, "focus": plan.focus, "by": "llm"},
                    "trace": _log("planner", f"LLM routed to {specs}")}
        except Exception as e:  # degrade gracefully, never fail the run on routing
            fallback = _keyword_route(q)
            return {"plan": {"specialists": fallback, "focus": q, "by": "keywords"},
                    "trace": _log("planner", f"LLM routing failed ({type(e).__name__}); keyword fallback")}
    specs = _keyword_route(q)
    return {"plan": {"specialists": specs, "focus": q, "by": "keywords"},
            "trace": _log("planner", f"routed to {specs}")}


# ---------------------------------------------------------------- specialist nodes


def forecaster(state: State) -> dict:
    out = cash_forecast.invoke({"scenario": state["scenario"]})
    fc = out["forecast"]
    return {"forecast": fc, "company": out["company"],
            "trace": _log("forecaster", f"13-week forecast built; low point {_money(fc['min_balance'])} "
                                        f"in week {fc['min_week']}")}


def fan_out(state: State) -> list[Send]:
    return [Send(s, {"scenario": state["scenario"]}) for s in state["plan"]["specialists"]]


def _specialist(name: str):
    tool_fn = SPECIALIST_TOOLS[name]

    def node(state: State) -> dict:
        res = tool_fn.invoke({"scenario": state["scenario"]})
        return {"findings": {name: res}, "trace": _log(name, f"{tool_fn.name} complete")}

    node.__name__ = name
    return node


# --------------------------------------------------------------------------- risk


def risk_assessor(state: State) -> dict:
    fc, co, f = state["forecast"], state["company"], state.get("findings", {})
    drivers = (f.get("receivables", {}).get("late_payment_drivers", [])
               + f.get("payables", {}).get("one_off_drivers", [])
               + f.get("workforce", {}).get("hiring_drivers", []))
    drivers = sorted(drivers, key=lambda d: -d["impact"])
    breach = fc["breach_week"]
    if breach is None:
        level = "green"
    elif breach <= 4 or fc["zero_cash_week"] is not None:
        level = "red"
    else:
        level = "amber"
    risk = {
        "level": level,
        "breach_week": breach,
        "min_balance": fc["min_balance"],
        "min_week": fc["min_week"],
        "min_cash": co["min_cash"],
        "zero_cash_week": fc["zero_cash_week"],
        "runway_weeks": fc["runway_weeks"],
        "drivers": drivers,
        "top_driver": drivers[0]["name"] if drivers and breach else None,
    }
    msg = (f"{level.upper()}: covenant breach in week {breach}" if breach else "GREEN: no covenant breach")
    return {"risk": risk, "trace": _log("risk_assessor", msg)}


# ------------------------------------------------------------------------ actions


def action_planner(state: State) -> dict:
    excluded = state.get("excluded", [])
    res = action_plan.invoke({"scenario": state["scenario"], "exclude": excluded})
    n = len(res["recommended"])
    return {"actions": res, "status": "awaiting_approval",
            "trace": _log("action_planner", f"{n} action(s) recommended; resolves breach: {res['resolved']}",
                          excluded=excluded)}


# ------------------------------------------------------------------ human in loop


def human_approval(state: State) -> Command[Literal["brief_writer", "action_planner", "__end__"]]:
    decision = interrupt({
        "type": "approve_cash_plan",
        "risk_level": state["risk"]["level"],
        "breach_week": state["risk"]["breach_week"],
        "recommended": [{"id": a["id"], "title": a["title"]} for a in state["actions"]["recommended"]],
        "instructions": "Resume with {'decision': 'approve'|'revise'|'reject', 'approver': str, "
                        "'note': str, 'exclude': [action ids]}",
    })
    d = (decision or {}).get("decision", "reject")
    approval = {"decision": d, "approver": decision.get("approver", "unknown"), "note": decision.get("note", "")}
    if d == "approve":
        return Command(goto="brief_writer", update={"approval": approval, "status": "approved",
                                                    "trace": _log("human_approval", f"approved by {approval['approver']}")})
    if d == "revise":
        excl = sorted(set(state.get("excluded", [])) | set(decision.get("exclude", [])))
        return Command(goto="action_planner", update={"approval": approval, "excluded": excl,
                                                      "trace": _log("human_approval", f"revise; excluding {excl}")})
    return Command(goto=END, update={"approval": approval, "status": "rejected",
                                     "trace": _log("human_approval", "plan rejected")})


# -------------------------------------------------------------------------- brief


def facts_for_brief(state: State) -> dict:
    r, a, co = state["risk"], state["actions"], state["company"]
    return {
        "company": co["name"],
        "as_of": co["as_of"],
        "opening_balance": co["opening_balance"],
        "min_cash_covenant": co["min_cash"],
        "risk_level": r["level"],
        "breach_week": r["breach_week"],
        "lowest_balance": r["min_balance"],
        "lowest_balance_week": r["min_week"],
        "runway_weeks": r["runway_weeks"],
        "drivers": [{"name": d["name"], "kind": d["kind"], "impact": d["impact"]} for d in r["drivers"][:3]],
        "approved_actions": [{"title": x["title"], "detail": x["detail"]} for x in a["recommended"]],
        "lowest_balance_after_actions": a["forecast_after"]["min_balance"],
        "ending_balance_after_actions": a["forecast_after"]["ending_balance"],
        "approver": state.get("approval", {}).get("approver"),
    }


BRIEF_SYS = (
    "You write a weekly cash brief for a CEO. Be crisp: a headline sentence, 'Why', 'Approved plan', "
    "'After the plan' sections in Markdown, under 220 words. Use ONLY the numbers in the JSON facts, "
    "formatted like $1,234,567. Never invent figures, dates or names."
)


def template_brief(fx: dict) -> str:
    if fx["breach_week"] is None:
        head = (f"**{fx['company']}: cash is GREEN.** Lowest projected balance is {_money(fx['lowest_balance'])} "
                f"in week {fx['lowest_balance_week']}, above the {_money(fx['min_cash_covenant'])} covenant.")
    else:
        head = (f"**{fx['company']}: cash is {fx['risk_level'].upper()}.** Without action, cash falls below the "
                f"{_money(fx['min_cash_covenant'])} covenant in week {fx['breach_week']} and bottoms at "
                f"{_money(fx['lowest_balance'])} in week {fx['lowest_balance_week']}.")
    why = "\n".join(f"- {d['name']}: {_money(d['impact'])}" for d in fx["drivers"]) or "- No material drivers."
    plan = "\n".join(f"- {x['title']}. {x['detail']}" for x in fx["approved_actions"]) or "- No action needed."
    after = (f"Lowest balance after the plan: {_money(fx['lowest_balance_after_actions'])}; "
             f"13-week ending balance: {_money(fx['ending_balance_after_actions'])}.")
    return f"{head}\n\n### Why\n{why}\n\n### Approved plan\n{plan}\n\n### After the plan\n{after}\n"


def brief_writer(state: State, runtime: Runtime[Ctx]) -> dict:
    fx = facts_for_brief(state)
    llm = runtime.context.llm if runtime.context else None
    if llm is not None:
        try:
            msg = llm.invoke([SystemMessage(BRIEF_SYS), HumanMessage(json.dumps(fx, default=str))])
            text = msg.text if isinstance(getattr(msg, "text", None), str) else str(msg.content)
            ungrounded = ungrounded_numbers(text, fx)
            if not ungrounded:
                return {"brief": text, "status": "done", "trace": _log("brief_writer", "LLM brief (grounded)")}
            note = f"LLM brief had ungrounded figures {ungrounded[:3]}; used template"
        except Exception as e:
            note = f"LLM brief failed ({type(e).__name__}); used template"
        return {"brief": template_brief(fx), "status": "done", "trace": _log("brief_writer", note)}
    return {"brief": template_brief(fx), "status": "done", "trace": _log("brief_writer", "template brief")}


# --------------------------------------------------------------------- grounding

_NUM = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)\s*([kKmM])?")


def _all_numbers(obj: Any) -> list[float]:
    if isinstance(obj, bool) or obj is None:
        return []
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, dict):
        return [n for v in obj.values() for n in _all_numbers(v)]
    if isinstance(obj, list):
        return [n for v in obj for n in _all_numbers(v)]
    if isinstance(obj, str):
        return [_parse(m) for m in _NUM.finditer(obj)]
    return []


def _parse(m: re.Match) -> float:
    v = float(m.group(1).replace(",", ""))
    return v * {"k": 1e3, "m": 1e6}.get((m.group(2) or "").lower(), 1)


def ungrounded_numbers(text: str, facts: dict, tol: float = 0.01) -> list[str]:
    """Dollar figures in ``text`` that are not within 1% of some fact (allows $1.2M style rounding)."""
    allowed = [abs(x) for x in _all_numbers(facts)]
    bad = []
    for m in _NUM.finditer(text):
        v = _parse(m)
        if not any(abs(v - a) <= max(tol * a, 1.0) or (m.group(2) and abs(v - a) <= 0.05 * a) for a in allowed):
            bad.append(m.group(0))
    return bad


# ------------------------------------------------------------------------- build


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    g = StateGraph(State, context_schema=Ctx)
    g.add_node("planner", planner)
    g.add_node("forecaster", forecaster)
    for s in SPECIALISTS:
        g.add_node(s, _specialist(s))
    g.add_node("risk_assessor", risk_assessor)
    g.add_node("action_planner", action_planner)
    g.add_node("human_approval", human_approval)
    g.add_node("brief_writer", brief_writer)

    g.add_edge(START, "planner")
    g.add_edge("planner", "forecaster")
    g.add_conditional_edges("forecaster", fan_out, list(SPECIALISTS))
    for s in SPECIALISTS:
        g.add_edge(s, "risk_assessor")
    g.add_edge("risk_assessor", "action_planner")
    g.add_edge("action_planner", "human_approval")
    g.add_edge("brief_writer", END)
    return g.compile(checkpointer=checkpointer)
