"""
scenario.py - the single scenario engine.

ONE function, compute(), turns a full set of assumptions into the whole cascade:
    forecast (regression)  ->  churn/expansion overlay on revenue  ->
    linked 3-statement  ->  SaaS unit economics.

Both the live app (the sliders) and the Level-2 agent (the `run_scenario` tool)
call this exact function, so what the agent simulates and what the sliders show
can never drift apart. That's the point: one source of truth for the numbers.

Churn now feeds revenue. The regression forecasts the base trajectory; on top of
it we apply a COMPOUNDING net-retention overlay, anchored so that the slider
DEFAULTS reproduce the pure regression forecast exactly (multiplier = 1.0). Every
extra point of monthly net churn (gross $ churn minus expansion) then compounds
against the revenue base over the horizon. It is a first-order overlay on total
revenue, not a bottoms-up cohort rebuild - stated plainly so nobody oversells it.
"""

import numpy as np

import model as M
import financials as F

# Anchor = the SaaS slider defaults, so default churn/expansion => multiplier 1.0
# and the baseline app is byte-for-byte the pure regression forecast.
BASE_REV_CHURN = 0.010   # 1.0% / month gross $ churn
BASE_EXPANSION = 0.015   # 1.5% / month expansion

# name -> (min, max, default) in MODEL units (decimals for rates/shares, $ for cash).
# Drives slider bounds, agent-tool validation, and clamping of agent inputs.
LEVERS = {
    "horizon":         (3,      24,       12),
    "marketing_spend": (30_000, 90_000,   60_000),
    "price":           (44.0,   62.0,     55.0),
    "gross_margin":    (0.50,   0.90,     0.76),
    "opex_pct":        (0.40,   1.40,     0.92),
    "starting_cash":   (0,      50_000_000, 2_000_000),
    "tax_rate":        (0.0,    0.40,     0.21),
    "collect_c0":      (0.0,    1.0,      0.25),
    "collect_c1":      (0.0,    1.0,      0.35),
    "collect_c2":      (0.0,    1.0,      0.25),
    "logo_churn_m":    (0.0,    0.05,     0.015),
    "rev_churn_m":     (0.0,    0.05,     0.010),
    "expansion_m":     (0.0,    0.05,     0.015),
}


def clamp(name, value):
    """Keep an assumption inside its slider range (the agent can propose anything)."""
    lo, hi, _ = LEVERS[name]
    return max(lo, min(hi, value))


def defaults():
    """The baseline assumption set (every lever at its default)."""
    return {k: v[2] for k, v in LEVERS.items()}


def churn_multiplier(rev_churn_m, expansion_m, horizon):
    """Compounding net-retention overlay on the forecast revenue path.

    Anchored at the slider defaults: default churn/expansion -> all 1.0 (no change).
    Returns an array of length `horizon`.
    """
    f_new = 1.0 - rev_churn_m + expansion_m
    f_base = 1.0 - BASE_REV_CHURN + BASE_EXPANSION
    ratio = f_new / f_base
    return np.array([ratio ** (i + 1) for i in range(int(horizon))])


def compute(mdl, df, assumptions):
    """Run the full cascade for one assumption set.

    mdl, df: the fitted model and synthetic history (from the app's load_and_fit).
    assumptions: a dict with the LEVERS keys (missing keys fall back to defaults).

    Returns a dict: fc (adjusted forecast df), inc/bal/cf statement dfs,
    fin (3-statement metrics), cust (customers df), sm (SaaS metrics).
    """
    a = defaults()
    a.update({k: v for k, v in assumptions.items() if k in LEVERS and v is not None})
    for k in a:
        a[k] = clamp(k, a[k])
    horizon = int(a["horizon"])

    # 1) base regression forecast at the chosen marketing/price path
    fc = M.forecast(mdl, horizon,
                    np.full(horizon, a["marketing_spend"]),
                    np.full(horizon, a["price"]))

    # 2) churn/expansion now feed revenue (compounding, anchored at defaults)
    mult = churn_multiplier(a["rev_churn_m"], a["expansion_m"], horizon)
    fc["forecast_revenue"] = (fc["forecast_revenue"].astype(float) * mult).round(0).astype(int)

    # 3) linked 3-statement off the (adjusted) revenue
    hist_rev = df["revenue"].astype(float).values
    inc, bal, cf, fin = F.three_statement(
        fc, hist_rev, a["gross_margin"], a["opex_pct"], a["starting_cash"],
        collect_curve=(a["collect_c0"], a["collect_c1"], a["collect_c2"]),
        tax_rate=a["tax_rate"],
    )

    # 4) SaaS unit economics off the same revenue
    start_rev = float(df["revenue"].iloc[-1])
    start_prc = float(df["avg_price"].iloc[-1])
    cust, sm = F.saas_metrics(
        fc, a["gross_margin"], a["logo_churn_m"], a["rev_churn_m"], a["expansion_m"],
        start_rev, start_prc,
    )

    return {"fc": fc, "inc": inc, "bal": bal, "cf": cf, "fin": fin, "cust": cust, "sm": sm,
            "assumptions": a}


_DOCS = {
    "horizon": "Forecast horizon in months (3-24).",
    "marketing_spend": "Monthly marketing spend, USD (30000-90000). Drives new-business revenue with a 1-month lag.",
    "price": "Average price / ARPU, USD (44-62).",
    "gross_margin": "Gross margin as a decimal (0.50-0.90).",
    "opex_pct": "Operating expense as a decimal share of revenue (0.40-1.40).",
    "starting_cash": "Starting cash, USD (0-50000000).",
    "tax_rate": "Tax rate as a decimal (0-0.40).",
    "collect_c0": "Share of a month's billings collected in-month, decimal (0-1).",
    "collect_c1": "Share collected the next month, decimal (0-1).",
    "collect_c2": "Share collected two months later, decimal (0-1); the remainder lands in month +3.",
    "logo_churn_m": "Monthly logo (customer) churn, decimal (0-0.05).",
    "rev_churn_m": "Monthly gross dollar churn on the existing base, decimal (0-0.05). Higher churn LOWERS the revenue forecast.",
    "expansion_m": "Monthly expansion/upsell on the existing base, decimal (0-0.05). Higher expansion RAISES the revenue forecast.",
}


def tool_schema():
    """The Anthropic tool definition for run_scenario, built from LEVERS so the lever
    list, bounds, and docs stay in one place."""
    props = {}
    for name, (lo, hi, _d) in LEVERS.items():
        props[name] = {
            "type": "number",
            "description": f"{_DOCS[name]} Omit to hold at the current baseline.",
        }
    return {
        "name": "run_scenario",
        "description": (
            "Simulate a what-if by overriding any subset of the model's levers. Every lever "
            "you omit holds at the current baseline. Returns the resulting revenue forecast, "
            "linked 3-statement, and SaaS metrics. READ-ONLY: it computes a scenario; it does "
            "not change the app's live state. Call it as often as needed to compare scenarios."
        ),
        "input_schema": {"type": "object", "properties": props},
    }


def summary(res):
    """A compact, JSON-safe bundle of the headline numbers - what the agent reads back."""
    fc, fin, sm = res["fc"], res["fin"], res["sm"]
    end_mrr = int(fc["forecast_revenue"].iloc[-1])
    return {
        "horizon_months": int(len(fc)),
        "ending_mrr": end_mrr,
        "ending_arr": end_mrr * 12,
        "operating_margin_pct": round(fin["op_margin"] * 100, 1),
        "net_income_final_month": int(fin["net_income"]),
        "ending_accounts_receivable": int(fin["ending_ar"]),
        "implied_dso_days": round(fin["ending_dso"], 0),
        "cash_runway_months": fin["runway"],          # None = not burning
        "min_cash_over_horizon": int(fin["min_cash"]),
        "nrr_annual_pct": round(sm["nrr"] * 100, 1),
        "logo_retention_annual_pct": round(sm["logo_retention"] * 100, 1),
        "cac_payback_months": round(sm["avg_payback"], 1) if sm["avg_payback"] is not None else None,
        "ending_customers": sm["ending_customers"],
        "balance_sheet_ties": fin["balanced"],
    }
