"""Synthetic, hand-designed sample data for a fictional B2B SaaS company.

Every company, customer and vendor name here is made up. Each scenario is a
small variation on one base company so the cash story is easy to reason about:

* ``healthy``    - steady burn, comfortably above the cash covenant.
* ``late_whale`` - the largest customer habitually pays ~7 weeks late.
* ``ap_cluster`` - annual renewals and a tax payment land in the same week.
* ``burn_cliff`` - a hiring plan pushes burn past what the bank balance supports.

Run ``python -m runway_sentinel.sample_data`` to (re)write ``data/<scenario>/``.
"""

from __future__ import annotations

import csv
import json
from copy import deepcopy
from datetime import date, timedelta
from pathlib import Path

AS_OF = date(2026, 12, 7)  # a Monday; week 1 starts here
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

SCENARIOS = ["healthy", "late_whale", "ap_cluster", "burn_cliff"]


def _monthly(day: int, start: date, months: int) -> list[date]:
    out, y, m = [], start.year, start.month
    for _ in range(months):
        out.append(date(y, m, day))
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def _base() -> dict:
    customers = [
        # customer, avg_days_late, segment, monthly invoice
        ("Brightwater Logistics", 4, "mid-market", 95_000),
        ("Cobalt Health Partners", 6, "enterprise", 140_000),
        ("Fernhill Retail Group", 3, "mid-market", 70_000),
        ("Juniper Energy", 8, "enterprise", 120_000),
        ("Orchid Financial", 2, "mid-market", 60_000),
        ("Tidewater Foods", 5, "smb", 35_000),
    ]
    invoices = []
    n = 1
    for cust, _late, _seg, amt in customers:
        for issue in _monthly(1, date(2026, 11, 1), 4):  # Nov..Feb, net 30
            invoices.append(
                {
                    "invoice_id": f"INV-{n:04d}",
                    "customer": cust,
                    "amount": amt,
                    "issue_date": issue.isoformat(),
                    "due_date": (issue + timedelta(days=30)).isoformat(),
                }
            )
            n += 1
    ap = []
    b = 1
    for due in _monthly(15, date(2026, 12, 1), 3):
        ap.append(dict(bill_id=f"BILL-{b:04d}", vendor="Stratus Cloud", category="infrastructure",
                       amount=120_000, due_date=due.isoformat(), deferrable=False, one_off=False)); b += 1
        ap.append(dict(bill_id=f"BILL-{b:04d}", vendor="Keystone Contractors", category="professional services",
                       amount=45_000, due_date=due.isoformat(), deferrable=True, one_off=False)); b += 1
    payroll = [
        {"run_date": (date(2026, 12, 11) + timedelta(days=14 * i)).isoformat(), "amount": 420_000}
        for i in range(7)
    ]
    recurring = [
        dict(item="Card-paid subscriptions (self-serve)", direction="in", amount=340_000, day_of_month=3, discretionary=False),
        dict(item="Office lease", direction="out", amount=85_000, day_of_month=1, discretionary=False),
        dict(item="Paid marketing", direction="out", amount=90_000, day_of_month=10, discretionary=True),
        dict(item="Software subscriptions", direction="out", amount=40_000, day_of_month=20, discretionary=True),
        dict(item="Events and travel", direction="out", amount=25_000, day_of_month=25, discretionary=True),
    ]
    pipeline = [
        dict(deal="Expansion - Cobalt Health Partners", customer="Cobalt Health Partners", amount=180_000,
             probability=0.7, expected_close="2026-12-22", payment_terms_days=30),
        dict(deal="New logo - Larchmont Insurance", customer="Larchmont Insurance", amount=240_000,
             probability=0.4, expected_close="2027-01-20", payment_terms_days=30),
    ]
    return {
        "company": {
            "name": "Helios Analytics, Inc.",
            "description": "Fictional 60-person B2B SaaS company (sample data).",
            "currency": "USD",
            "as_of": AS_OF.isoformat(),
            "opening_balance": 2_600_000,
            "min_cash": 1_000_000,
            "credit_line_available": 750_000,
            "credit_line_rate": 0.11,
        },
        "customers": [dict(customer=c, avg_days_late=l, segment=s) for c, l, s, _ in customers],
        "ar_invoices": invoices,
        "ap_bills": ap,
        "payroll": payroll,
        "planned_hires": [],
        "recurring": recurring,
        "pipeline": pipeline,
    }


def build_scenario(name: str) -> dict:
    d = deepcopy(_base())
    if name == "healthy":
        pass
    elif name == "late_whale":
        d["company"]["opening_balance"] = 1_500_000
        d["customers"].append(dict(customer="Northwind Retail", avg_days_late=49, segment="enterprise"))
        for i, (issue, amt) in enumerate([(date(2026, 10, 15), 420_000), (date(2026, 11, 15), 420_000),
                                          (date(2026, 12, 15), 420_000)]):
            d["ar_invoices"].append(dict(invoice_id=f"INV-NW{i+1:02d}", customer="Northwind Retail", amount=amt,
                                         issue_date=issue.isoformat(),
                                         due_date=(issue + timedelta(days=30)).isoformat()))
    elif name == "ap_cluster":
        d["company"]["opening_balance"] = 1_900_000
        n = len(d["ap_bills"]) + 1
        for vendor, cat, amt, defer in [
            ("Stratus Cloud", "annual commit true-up", 380_000, True),
            ("Quarry Data Platform", "annual license renewal", 260_000, True),
            ("State tax authority", "estimated tax", 210_000, False),
        ]:
            d["ap_bills"].append(dict(bill_id=f"BILL-{n:04d}", vendor=vendor, category=cat, amount=amt,
                                      due_date="2027-01-20", deferrable=defer, one_off=True)); n += 1
    elif name == "burn_cliff":
        d["company"]["opening_balance"] = 2_000_000
        d["planned_hires"] = [
            dict(role=r, start_date=s, monthly_cost=c)
            for r, s, c in [
                ("Head of Sales", "2026-12-14", 32_000),
                ("Account Executive", "2026-12-14", 21_000),
                ("Account Executive", "2026-12-14", 21_000),
                ("Senior Engineer", "2026-12-14", 24_000),
                ("Senior Engineer", "2026-12-14", 24_000),
                ("Senior Engineer", "2027-01-04", 24_000),
                ("Product Designer", "2027-01-04", 19_000),
                ("Data Engineer", "2027-01-04", 23_000),
                ("Solutions Engineer", "2027-01-04", 22_000),
                ("Marketing Manager", "2027-01-04", 18_000),
            ]
        ]
        d["pipeline"][1]["probability"] = 0.2
    else:
        raise ValueError(f"unknown scenario {name!r}")
    return d


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


FIELDS = {
    "customers": ["customer", "avg_days_late", "segment"],
    "ar_invoices": ["invoice_id", "customer", "amount", "issue_date", "due_date"],
    "ap_bills": ["bill_id", "vendor", "category", "amount", "due_date", "deferrable", "one_off"],
    "payroll": ["run_date", "amount"],
    "planned_hires": ["role", "start_date", "monthly_cost"],
    "recurring": ["item", "direction", "amount", "day_of_month", "discretionary"],
    "pipeline": ["deal", "customer", "amount", "probability", "expected_close", "payment_terms_days"],
}


def write_all(root: Path = DATA_DIR) -> None:
    for name in SCENARIOS:
        d = build_scenario(name)
        out = root / name
        out.mkdir(parents=True, exist_ok=True)
        (out / "company.json").write_text(json.dumps(d["company"], indent=2) + "\n")
        for table, fields in FIELDS.items():
            _write_csv(out / f"{table}.csv", d[table], fields)


if __name__ == "__main__":
    write_all()
    print(f"wrote {len(SCENARIOS)} scenarios to {DATA_DIR}")
