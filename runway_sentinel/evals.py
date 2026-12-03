"""Eval harness + CI gate.

Scenario cases run the full graph (including the approval interrupt and an
optional CEO "revise") and score exact, deterministic checks plus brief
grounding. Routing cases score the planner. Offline mode must score 100%;
LLM modes are gated at ``--threshold`` (default 0.9).

    python -m runway_sentinel.evals                       # offline, CI gate
    GEMINI_API_KEY=... python -m runway_sentinel.evals --provider gemini
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from .graph import Ctx, build_graph, facts_for_brief, planner, ungrounded_numbers
from .llm import LLMChoice, make_llm

CASES = Path(__file__).resolve().parent.parent / "evals" / "cases.json"
KEY_ENV = {"gemini": "GEMINI_API_KEY", "claude": "ANTHROPIC_API_KEY"}


class _Rt:  # minimal stand-in for langgraph Runtime when calling a node directly
    def __init__(self, ctx: Ctx):
        self.context = ctx


def run_case(graph, case: dict, ctx: Ctx) -> dict:
    cfg = {"configurable": {"thread_id": uuid.uuid4().hex}}
    graph.invoke({"scenario": case["scenario"], "question": case["question"]}, cfg, context=ctx)
    if case.get("revise_exclude"):
        graph.invoke(Command(resume={"decision": "revise", "approver": "eval", "exclude": case["revise_exclude"]}),
                     cfg, context=ctx)
    graph.invoke(Command(resume={"decision": "approve", "approver": "eval"}), cfg, context=ctx)
    s = graph.get_state(cfg).values
    e = case["expect"]
    kinds = [a["kind"] for a in s["actions"]["recommended"]]
    checks = {
        "risk_level": s["risk"]["level"] == e["risk_level"],
        "breach_week": s["risk"]["breach_week"] == e["breach_week"],
        "top_driver": s["risk"]["top_driver"] == e["top_driver"],
        "required_actions": all(k in kinds for k in e.get("required_action_kinds", [])),
        "forbidden_actions": not any(k in kinds for k in e.get("forbidden_action_kinds", [])),
        "resolved": s["actions"]["resolved"] == e["resolved"],
        "status_done": s.get("status") == "done",
        "brief_grounded": not ungrounded_numbers(s["brief"], facts_for_brief(s)),
    }
    if "max_actions" in e:
        checks["max_actions"] = len(kinds) <= e["max_actions"]
    if e.get("brief_mentions"):
        checks["brief_mentions"] = all(m.lower() in s["brief"].lower() for m in e["brief_mentions"])
    return {"id": case["id"], "checks": checks, "actions": kinds,
            "warnings": [t["msg"] for t in s["trace"] if "failed" in t["msg"] or "ungrounded" in t["msg"]]}


def run_routing(case: dict, ctx: Ctx) -> dict:
    out = planner({"question": case["question"]}, _Rt(ctx))
    got = out["plan"]["specialists"]
    return {"id": f"route: {case['question']}", "checks": {"routing": all(s in got for s in case["must_include"])},
            "got": got}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="offline")
    ap.add_argument("--model")
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--report", default="evals/report.json")
    a = ap.parse_args(argv)
    threshold = a.threshold if a.threshold is not None else (1.0 if a.provider == "offline" else 0.9)
    ctx = Ctx(llm=make_llm(LLMChoice(a.provider, a.model), os.getenv(KEY_ENV.get(a.provider, ""), None)))
    cases = json.loads(CASES.read_text())
    graph = build_graph(InMemorySaver())
    results = [run_case(graph, c, ctx) for c in cases["scenario_cases"]]
    results += [run_routing(c, ctx) for c in cases["routing_cases"]]
    total = sum(len(r["checks"]) for r in results)
    passed = sum(sum(r["checks"].values()) for r in results)
    score = passed / total
    for r in results:
        bad = [k for k, v in r["checks"].items() if not v]
        print(("PASS " if not bad else "FAIL ") + r["id"] + (f"  failed={bad}" if bad else ""))
        for w in r.get("warnings", []):
            print("     warn:", w)
    print(f"\nscore {passed}/{total} = {score:.1%} (gate {threshold:.0%}, provider {a.provider})")
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps({"provider": a.provider, "score": score, "threshold": threshold,
                                          "results": results}, indent=2))
    return 0 if score >= threshold else 1


if __name__ == "__main__":
    sys.exit(main())
