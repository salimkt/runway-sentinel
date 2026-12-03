from runway_sentinel.forecast import (
    HORIZON_WEEKS, build_lines, find_drivers, list_scenarios, load_dataset, recommend, run_forecast,
)


def _fc(s):
    ds = load_dataset(s)
    lines = build_lines(ds)
    return ds, lines, run_forecast(ds.company, lines)


def test_scenarios_present():
    assert set(list_scenarios()) == {"healthy", "late_whale", "ap_cluster", "burn_cliff"}


def test_balance_rolls_forward():
    ds, _, fc = _fc("late_whale")
    assert len(fc.weeks) == HORIZON_WEEKS
    assert fc.weeks[0].opening == ds.company.opening_balance
    for prev, nxt in zip(fc.weeks, fc.weeks[1:]):
        assert nxt.opening == prev.closing
    for w in fc.weeks:
        assert round(w.opening + w.inflows - w.outflows, 2) == w.closing


def test_healthy_has_no_breach_or_actions():
    ds, lines, fc = _fc("healthy")
    assert fc.breach_week is None and fc.shortfall == 0
    assert recommend(ds.company, lines, fc).recommended == []


def test_late_payer_is_top_driver():
    ds, lines, fc = _fc("late_whale")
    assert fc.breach_week == 3
    top = find_drivers(ds.company, lines, fc.breach_week)[0]
    assert (top.kind, top.name) == ("late_payment", "Northwind Retail")


def test_plan_clears_covenant_for_every_breach_scenario():
    for s in ("late_whale", "ap_cluster", "burn_cliff"):
        ds, lines, fc = _fc(s)
        plan = recommend(ds.company, lines, fc)
        assert plan.resolved, s
        assert plan.forecast_after.min_balance >= ds.company.min_cash, s


def test_cheapest_levers_first_and_revolver_last():
    ds, lines, fc = _fc("ap_cluster")
    kinds = [a.kind for a in recommend(ds.company, lines, fc).recommended]
    assert "defer_payables" in kinds
    if "draw_credit_line" in kinds:
        assert kinds[-1] == "draw_credit_line"


def test_excluded_actions_are_respected():
    ds, lines, fc = _fc("late_whale")
    plan = recommend(ds.company, lines, fc, exclude={"chase:Northwind Retail"})
    assert all(a.id != "chase:Northwind Retail" for a in plan.recommended)
    assert plan.resolved
