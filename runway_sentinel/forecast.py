"""Deterministic 13-week cash engine.

Everything numeric lives here, never in the LLM: the agents call these
functions through LangChain tools and only *explain* the results. That keeps
figures auditable and makes the eval set exact.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field, replace
from datetime import date, timedelta
from pathlib import Path

from .sample_data import DATA_DIR

HORIZON_WEEKS = 13


# --------------------------------------------------------------------------- data


@dataclass(frozen=True)
class CashLine:
    """One expected cash movement. ``amount`` is signed: + inflow, - outflow."""

    when: date
    amount: float
    category: str  # receivable | pipeline | subscription | payable | payroll | hire | recurring
    label: str
    ref: str = ""
    customer: str = ""
    vendor: str = ""
    contractual: date | None = None  # due date before payment-behaviour adjustment
    deferrable: bool = False
    one_off: bool = False
    discretionary: bool = False


@dataclass
class Company:
    name: str
    currency: str
    as_of: date
    opening_balance: float
    min_cash: float
    credit_line_available: float
    credit_line_rate: float
    description: str = ""


@dataclass
class Dataset:
    scenario: str
    company: Company
    tables: dict[str, list[dict]]


def _bool(v: str | bool) -> bool:
    return v if isinstance(v, bool) else str(v).strip().lower() in {"true", "1", "yes"}


def load_dataset(scenario: str, root: Path = DATA_DIR) -> Dataset:
    base = root / scenario
    if not base.is_dir():
        raise ValueError(f"unknown scenario {scenario!r}")
    c = json.loads((base / "company.json").read_text())
    company = Company(
        name=c["name"],
        currency=c["currency"],
        as_of=date.fromisoformat(c["as_of"]),
        opening_balance=float(c["opening_balance"]),
        min_cash=float(c["min_cash"]),
        credit_line_available=float(c["credit_line_available"]),
        credit_line_rate=float(c["credit_line_rate"]),
        description=c.get("description", ""),
    )
    tables = {}
    for f in sorted(base.glob("*.csv")):
        with f.open() as fh:
            tables[f.stem] = list(csv.DictReader(fh))
    return Dataset(scenario, company, tables)


def list_scenarios(root: Path = DATA_DIR) -> list[str]:
    return sorted(p.name for p in root.iterdir() if (p / "company.json").exists())


# --------------------------------------------------------------------- cash lines


def _add_months(d: date, n: int) -> date:
    m = d.month - 1 + n
    return date(d.year + m // 12, m % 12 + 1, d.day)


def build_lines(ds: Dataset) -> list[CashLine]:
    co, t = ds.company, ds.tables
    end = co.as_of + timedelta(weeks=HORIZON_WEEKS)
    next_week = co.as_of + timedelta(days=7)
    lines: list[CashLine] = []

    lateness = {r["customer"]: int(r["avg_days_late"]) for r in t.get("customers", [])}
    for r in t.get("ar_invoices", []):
        due = date.fromisoformat(r["due_date"])
        expected = due + timedelta(days=lateness.get(r["customer"], 0))
        if expected < co.as_of:  # already late: assume it lands next week at the earliest
            expected = next_week
        lines.append(CashLine(expected, float(r["amount"]), "receivable", f"{r['invoice_id']} {r['customer']}",
                              ref=r["invoice_id"], customer=r["customer"], contractual=due))

    for r in t.get("pipeline", []):
        close = date.fromisoformat(r["expected_close"])
        when = close + timedelta(days=int(r["payment_terms_days"]))
        amt = float(r["amount"]) * float(r["probability"])
        lines.append(CashLine(when, amt, "pipeline", f"{r['deal']} (weighted {float(r['probability']):.0%})",
                              ref=r["deal"], customer=r["customer"]))

    for r in t.get("ap_bills", []):
        due = date.fromisoformat(r["due_date"])
        lines.append(CashLine(max(due, co.as_of), -float(r["amount"]), "payable", f"{r['vendor']} - {r['category']}",
                              ref=r["bill_id"], vendor=r["vendor"], contractual=due,
                              deferrable=_bool(r["deferrable"]), one_off=_bool(r["one_off"])))

    payroll_dates = []
    for r in t.get("payroll", []):
        d = date.fromisoformat(r["run_date"])
        payroll_dates.append(d)
        lines.append(CashLine(d, -float(r["amount"]), "payroll", "Payroll run", ref=r["run_date"]))

    for r in t.get("planned_hires", []):
        start = date.fromisoformat(r["start_date"])
        per_run = float(r["monthly_cost"]) * 12 / 26
        for d in payroll_dates:
            if d >= start:
                lines.append(CashLine(d, -per_run, "hire", f"Planned hire: {r['role']}", ref=r["role"]))

    for r in t.get("recurring", []):
        sign = 1 if r["direction"] == "in" else -1
        first = date(co.as_of.year, co.as_of.month, int(r["day_of_month"]))
        for k in range(5):
            d = _add_months(first, k)
            if co.as_of <= d < end:
                lines.append(CashLine(d, sign * float(r["amount"]),
                                      "subscription" if sign > 0 else "recurring", r["item"], ref=r["item"],
                                      discretionary=_bool(r["discretionary"])))
    return [ln for ln in lines if ln.when < end]


# ------------------------------------------------------------------------ forecast


@dataclass
class Week:
    week: int
    start: str
    opening: float
    inflows: float
    outflows: float
    closing: float


@dataclass
class Forecast:
    weeks: list[Week]
    min_balance: float
    min_week: int
    breach_week: int | None  # first week closing below min_cash
    zero_cash_week: int | None
    runway_weeks: float | None  # None == cash-generative, no runway limit
    ending_balance: float
    shortfall: float  # sum over weeks of (min_cash - closing) where below covenant

    def to_dict(self) -> dict:
        return asdict(self)


def week_of(d: date, as_of: date) -> int:
    return (d - as_of).days // 7 + 1


def run_forecast(company: Company, lines: list[CashLine]) -> Forecast:
    inflow = [0.0] * HORIZON_WEEKS
    outflow = [0.0] * HORIZON_WEEKS
    for ln in lines:
        w = week_of(ln.when, company.as_of)
        if 1 <= w <= HORIZON_WEEKS:
            if ln.amount >= 0:
                inflow[w - 1] += ln.amount
            else:
                outflow[w - 1] += -ln.amount
    weeks, bal = [], company.opening_balance
    for i in range(HORIZON_WEEKS):
        closing = bal + inflow[i] - outflow[i]
        weeks.append(Week(i + 1, (company.as_of + timedelta(weeks=i)).isoformat(), round(bal, 2),
                          round(inflow[i], 2), round(outflow[i], 2), round(closing, 2)))
        bal = closing
    closings = [w.closing for w in weeks]
    min_bal = min(closings)
    min_week = closings.index(min_bal) + 1
    breach = next((w.week for w in weeks if w.closing < company.min_cash), None)
    zero = next((w.week for w in weeks if w.closing < 0), None)
    net_burn = (company.opening_balance - closings[-1]) / HORIZON_WEEKS
    if zero is not None:
        runway: float | None = float(zero)
    elif net_burn > 0:
        runway = round(company.opening_balance / net_burn, 1)
    else:
        runway = None
    shortfall = sum(max(0.0, company.min_cash - c) for c in closings)
    return Forecast(weeks, round(min_bal, 2), min_week, breach, zero, runway, round(closings[-1], 2),
                    round(shortfall, 2))


# ------------------------------------------------------------------------ drivers


@dataclass
class Driver:
    kind: str  # late_payment | one_off_outflow | hiring_plan
    name: str
    impact: float  # cash missing by the reference week (positive number)
    detail: str


def find_drivers(company: Company, lines: list[CashLine], ref_week: int) -> list[Driver]:
    """Rank what pulls cash down by the end of ``ref_week`` (usually the breach week)."""
    by_customer: dict[str, float] = {}
    for ln in lines:
        if ln.category == "receivable" and ln.contractual is not None:
            on_terms_w = max(week_of(ln.contractual, company.as_of), 1)
            if on_terms_w <= ref_week < week_of(ln.when, company.as_of):
                by_customer[ln.customer] = by_customer.get(ln.customer, 0) + ln.amount
    drivers = [Driver("late_payment", c, round(v, 2), f"{c} receipts due by week {ref_week} expected later")
               for c, v in by_customer.items()]

    def in_window(ln: CashLine) -> bool:
        return week_of(ln.when, company.as_of) <= ref_week

    by_vendor: dict[str, float] = {}
    for ln in lines:
        if ln.one_off and in_window(ln):
            by_vendor[ln.vendor] = by_vendor.get(ln.vendor, 0) - ln.amount
    drivers += [Driver("one_off_outflow", v, round(a, 2), f"One-off payments to {v} by week {ref_week}")
                for v, a in by_vendor.items()]

    hires = -sum(ln.amount for ln in lines if ln.category == "hire" and in_window(ln))
    if hires > 0:
        n = len({ln.label for ln in lines if ln.category == "hire"})
        drivers.append(Driver("hiring_plan", "Planned hires", round(hires, 2),
                              f"{n} planned roles add payroll before week {ref_week}"))
    return sorted(drivers, key=lambda d: -d.impact)


# ------------------------------------------------------------------------ actions

ACTION_COST = {  # lower is cheaper / less disruptive
    "chase_receivables": 1,
    "defer_payables": 2,
    "cut_discretionary": 2,
    "freeze_hiring": 3,
    "draw_credit_line": 4,
}


@dataclass
class Action:
    id: str
    kind: str
    title: str
    detail: str
    cost_rank: int
    params: dict = field(default_factory=dict)


def apply_action(company: Company, lines: list[CashLine], action: Action) -> list[CashLine]:
    k, p = action.kind, action.params
    nxt = company.as_of + timedelta(days=7)
    if k == "chase_receivables":
        return [replace(ln, when=max(ln.contractual + timedelta(days=7), nxt))
                if ln.category == "receivable" and ln.customer == p["customer"] and ln.contractual else ln
                for ln in lines]
    if k == "defer_payables":
        ids = set(p["bill_ids"])
        return [replace(ln, when=ln.when + timedelta(days=p.get("days", 28))) if ln.ref in ids else ln
                for ln in lines]
    if k == "cut_discretionary":
        return [ln for ln in lines if not (ln.discretionary and ln.amount < 0)]
    if k == "freeze_hiring":
        return [ln for ln in lines if ln.category != "hire"]
    if k == "draw_credit_line":
        draw_week = max(int(p["week"]) - 1, 1)
        when = company.as_of + timedelta(weeks=draw_week - 1)
        amt = float(p["amount"])
        interest = amt * company.credit_line_rate * HORIZON_WEEKS / 52
        return lines + [
            CashLine(when, amt, "financing", "Revolver draw", ref="revolver"),
            CashLine(company.as_of + timedelta(weeks=HORIZON_WEEKS - 1), -interest, "financing",
                     "Revolver interest (horizon)", ref="revolver-interest"),
        ]
    raise ValueError(k)


def candidate_actions(company: Company, lines: list[CashLine], fc: Forecast) -> list[Action]:
    acts: list[Action] = []
    ref = fc.breach_week or fc.min_week
    late = {}
    for ln in lines:
        if ln.category == "receivable" and ln.contractual and ln.when > ln.contractual + timedelta(days=14):
            late[ln.customer] = late.get(ln.customer, 0) + ln.amount
    for cust, amt in sorted(late.items(), key=lambda x: -x[1]):
        acts.append(Action(f"chase:{cust}", "chase_receivables", f"Escalate collections with {cust}",
                           f"CEO-to-CEO call plus finance follow-up on {_money(amt)} of slow invoices; "
                           "assumes payment within 7 days of due date.", ACTION_COST["chase_receivables"],
                           {"customer": cust}))
    deferrable = [ln for ln in lines if ln.deferrable and week_of(ln.when, company.as_of) <= ref + 2]
    by_vendor: dict[str, list[CashLine]] = {}
    for ln in deferrable:
        by_vendor.setdefault(ln.vendor, []).append(ln)
    for vendor, bills in sorted(by_vendor.items(), key=lambda kv: sum(b.amount for b in kv[1])):
        amt = -sum(b.amount for b in bills)
        acts.append(Action(f"defer:{vendor}", "defer_payables", f"Negotiate 4-week deferral with {vendor}",
                           f"Push {len(bills)} bill(s) totalling {_money(amt)} out by 28 days.",
                           ACTION_COST["defer_payables"], {"bill_ids": [b.ref for b in bills], "days": 28}))
    if any(ln.discretionary and ln.amount < 0 for ln in lines):
        amt = -sum(ln.amount for ln in lines if ln.discretionary and ln.amount < 0)
        acts.append(Action("cut:discretionary", "cut_discretionary", "Pause discretionary spend for the quarter",
                           f"Marketing, software and travel: {_money(amt)} over 13 weeks.",
                           ACTION_COST["cut_discretionary"]))
    if any(ln.category == "hire" for ln in lines):
        amt = -sum(ln.amount for ln in lines if ln.category == "hire")
        acts.append(Action("freeze:hiring", "freeze_hiring", "Freeze the open hiring plan",
                           f"Hold planned roles; saves {_money(amt)} of payroll in the horizon.",
                           ACTION_COST["freeze_hiring"]))
    return acts


def _money(x: float) -> str:
    return f"${x:,.0f}"


@dataclass
class ActionEval:
    action: Action
    min_balance_after: float
    improvement: float  # reduction in covenant shortfall (dollar-weeks below min cash)
    resolves_breach: bool


@dataclass
class Plan:
    recommended: list[Action]
    evaluated: list[ActionEval]
    forecast_after: Forecast
    resolved: bool


def recommend(company: Company, lines: list[CashLine], fc: Forecast, exclude: set[str] = frozenset()) -> Plan:
    """Greedy: cheapest effective levers first, revolver only for the remaining gap."""
    cands = [a for a in candidate_actions(company, lines, fc) if a.id not in exclude]
    evaluated = []
    for a in cands:
        f2 = run_forecast(company, apply_action(company, lines, a))
        evaluated.append(ActionEval(a, f2.min_balance, round(fc.shortfall - f2.shortfall, 2),
                                    f2.breach_week is None))
    if fc.breach_week is None:
        return Plan([], evaluated, fc, True)

    chosen: list[Action] = []
    cur_lines, cur = lines, fc
    order = sorted([e for e in evaluated if e.improvement > 0],
                   key=lambda e: (e.action.cost_rank, -e.improvement))
    for e in order:
        if cur.breach_week is None:
            break
        nl = apply_action(company, cur_lines, e.action)
        nf = run_forecast(company, nl)
        if nf.shortfall < cur.shortfall:
            chosen.append(e.action)
            cur_lines, cur = nl, nf
    if cur.breach_week is not None and "revolver" not in exclude and company.credit_line_available > 0:
        gap = company.min_cash - cur.min_balance
        amt = min(company.credit_line_available, _round_up(gap * 1.1, 50_000))
        a = Action("revolver", "draw_credit_line", f"Draw {_money(amt)} on the revolving credit line",
                   f"Draw before week {cur.breach_week}; costs about "
                   f"{_money(amt * company.credit_line_rate * HORIZON_WEEKS / 52)} interest over 13 weeks.",
                   ACTION_COST["draw_credit_line"], {"amount": amt, "week": cur.breach_week})
        nl = apply_action(company, cur_lines, a)
        chosen.append(a)
        cur_lines, cur = nl, run_forecast(company, nl)
    return Plan(chosen, evaluated, cur, cur.breach_week is None)


def _round_up(x: float, step: int) -> float:
    return float(-(-x // step) * step)
