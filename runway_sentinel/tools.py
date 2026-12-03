"""LangChain tools over the deterministic cash engine.

Specialist nodes call these tools; they are also exposed with ``bind_tools`` so
an LLM planner can see exactly what each specialist is able to compute.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import timedelta

from langchain_core.tools import tool

from .forecast import (
    build_lines,
    find_drivers,
    load_dataset,
    recommend,
    run_forecast,
    week_of,
)


def _ctx(scenario: str):
    ds = load_dataset(scenario)
    lines = build_lines(ds)
    return ds, lines, run_forecast(ds.company, lines)


@tool
def cash_forecast(scenario: str) -> dict:
    """Build the 13-week direct cash forecast for a scenario: weekly opening,
    inflows, outflows, closing balance, covenant breach week and runway."""
    ds, _, fc = _ctx(scenario)
    return {"company": asdict(ds.company) | {"as_of": ds.company.as_of.isoformat()}, "forecast": fc.to_dict()}


@tool
def receivables_review(scenario: str) -> dict:
    """Review accounts receivable: overdue and slow-paying customers, cash that
    lands later than contractual terms, and concentration of the largest payer."""
    ds, lines, fc = _ctx(scenario)
    co = ds.company
    ar = [ln for ln in lines if ln.category == "receivable"]
    total = sum(ln.amount for ln in ar) or 1.0
    by_cust: dict[str, dict] = {}
    for ln in ar:
        c = by_cust.setdefault(ln.customer, {"customer": ln.customer, "open": 0.0, "overdue": 0.0,
                                             "slipped_days": 0, "invoices": 0})
        c["open"] += ln.amount
        c["invoices"] += 1
        if ln.contractual and ln.contractual < co.as_of:
            c["overdue"] += ln.amount
        if ln.contractual:
            c["slipped_days"] = max(c["slipped_days"], (ln.when - ln.contractual).days)
    rows = sorted(by_cust.values(), key=lambda r: -r["open"])
    for r in rows:
        r["share"] = round(r["open"] / total, 3)
    ref = fc.breach_week or fc.min_week
    drivers = [asdict(d) for d in find_drivers(co, lines, ref) if d.kind == "late_payment"]
    return {"customers": rows, "late_payment_drivers": drivers, "total_open": round(total, 2)}


@tool
def payables_review(scenario: str) -> dict:
    """Review accounts payable: weeks where bills cluster, one-off payments and
    which vendor bills could be deferred."""
    ds, lines, fc = _ctx(scenario)
    co = ds.company
    ap = [ln for ln in lines if ln.category == "payable"]
    per_week: dict[int, float] = {}
    for ln in ap:
        w = week_of(ln.when, co.as_of)
        per_week[w] = per_week.get(w, 0.0) - ln.amount
    vals = sorted(per_week.values())
    median = vals[len(vals) // 2] if vals else 0.0
    clusters = [{"week": w, "amount": round(a, 2)} for w, a in sorted(per_week.items()) if a > 2 * median]
    ref = fc.breach_week or fc.min_week
    return {
        "clusters": clusters,
        "one_off_drivers": [asdict(d) for d in find_drivers(co, lines, ref) if d.kind == "one_off_outflow"],
        "deferrable": [{"bill": ln.ref, "vendor": ln.vendor, "amount": -ln.amount,
                        "due": ln.when.isoformat()} for ln in ap if ln.deferrable],
    }


@tool
def workforce_review(scenario: str) -> dict:
    """Review payroll and the hiring plan: current payroll run rate and the cash
    cost of planned hires inside the 13-week horizon."""
    ds, lines, fc = _ctx(scenario)
    co = ds.company
    payroll = -sum(ln.amount for ln in lines if ln.category == "payroll")
    hires = [ln for ln in lines if ln.category == "hire"]
    ref = fc.breach_week or fc.min_week
    roles = sorted({ln.ref for ln in hires})
    first = min((ln.when for ln in hires), default=None)
    return {
        "payroll_13w": round(payroll, 2),
        "planned_hire_cost_13w": round(-sum(ln.amount for ln in hires), 2),
        "planned_roles": roles,
        "first_hire_payroll": first.isoformat() if first else None,
        "hiring_drivers": [asdict(d) for d in find_drivers(co, lines, ref) if d.kind == "hiring_plan"],
        "horizon_end": (co.as_of + timedelta(weeks=13)).isoformat(),
    }


@tool
def action_plan(scenario: str, exclude: list[str] | None = None) -> dict:
    """Simulate every corrective lever (collections, payables deferral,
    discretionary cuts, hiring freeze, revolver) and return the cheapest set that
    clears the cash covenant. ``exclude`` lists action ids the CEO rejected."""
    ds, lines, fc = _ctx(scenario)
    plan = recommend(ds.company, lines, fc, set(exclude or []))
    return {
        "recommended": [asdict(a) for a in plan.recommended],
        "evaluated": [asdict(e) for e in plan.evaluated],
        "forecast_after": plan.forecast_after.to_dict(),
        "resolved": plan.resolved,
    }


SPECIALIST_TOOLS = {
    "receivables": receivables_review,
    "payables": payables_review,
    "workforce": workforce_review,
}
ALL_TOOLS = [cash_forecast, receivables_review, payables_review, workforce_review, action_plan]
