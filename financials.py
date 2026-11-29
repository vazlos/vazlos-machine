"""
financials.py - Turn the revenue forecast into a simple P&L, a cash path, and the
headline SaaS metrics. Driven by the forecast plus a few tunable assumptions you own:

    gross_margin  : share of revenue left after cost of revenue (hosting, support)
    opex_pct      : operating expense (sales, R&D, G&A) as a share of revenue
    starting_cash : cash in the bank at the start of the forecast

From those we derive the monthly P&L, the running cash balance, and the metrics an
FP&A partner actually reports. Nothing hidden, so the logic is yours to walk.
"""
import numpy as np
import pandas as pd


def build(fc_df, gross_margin, opex_pct, starting_cash):
    """fc_df needs columns: month, forecast_revenue. Returns (pl_df, metrics dict)."""
    rev = fc_df["forecast_revenue"].astype(float).values

    pl = pd.DataFrame({"month": fc_df["month"].values})
    pl["revenue"] = rev.round(0).astype(int)
    pl["cogs"] = (rev * (1 - gross_margin)).round(0).astype(int)
    pl["gross_profit"] = (rev * gross_margin).round(0).astype(int)
    pl["opex"] = (rev * opex_pct).round(0).astype(int)
    pl["operating_income"] = (pl["gross_profit"] - pl["opex"]).astype(int)
    pl["cash"] = (starting_cash + pl["operating_income"].cumsum()).astype(int)

    end_rev = float(rev[-1])
    oi = pl["operating_income"].values
    avg_oi = oi.mean()
    avg_burn = -avg_oi if avg_oi < 0 else 0
    runway = int(starting_cash / avg_burn) if avg_burn > 0 else None

    metrics = {
        "ending_arr": int(end_rev * 12),
        "gross_margin": gross_margin,
        "op_margin": (oi[-1] / end_rev) if end_rev else 0.0,
        "monthly_oi": int(oi[-1]),
        "burn": int(avg_burn),
        "runway": runway,
        "min_cash": int(pl["cash"].min()),
    }
    return pl, metrics


def saas_metrics(fc_df, gross_margin, logo_churn_m, rev_churn_m, expansion_m,
                 start_revenue, start_price):
    """SaaS unit economics derived from the forecast plus retention assumptions you own.

    fc_df needs: month, forecast_revenue, marketing_spend, avg_price.
    All monthly assumptions are decimals (0.015 = 1.5%/month):
        logo_churn_m  : share of CUSTOMERS lost per month
        rev_churn_m   : gross DOLLAR churn per month on the existing base
        expansion_m   : upsell/expansion dollars per month on the existing base
        start_*       : the last actual MRR and ARPU, to seed the customer count

    Returns (customers_df, metrics dict). Every step is explicit so it's walkable.
    """
    rev = fc_df["forecast_revenue"].astype(float).values
    price = fc_df["avg_price"].astype(float).values
    mkt = fc_df["marketing_spend"].astype(float).values

    # Customer count each month = MRR / ARPU. Seed the prior month from the last actual.
    customers = rev / price
    prior = start_revenue / start_price

    new_logos, cac, payback = [], [], []
    for i in range(len(rev)):
        c = customers[i]
        churned = prior * logo_churn_m                 # logos lost this month
        gross_new = max(c - prior + churned, 0.0)      # net growth + what we replaced
        cac_i = mkt[i] / gross_new if gross_new > 0 else np.nan
        gm_per_cust = price[i] * gross_margin          # gross-margin $ per customer per month
        payback_i = cac_i / gm_per_cust if (gross_new > 0 and gm_per_cust > 0) else np.nan
        new_logos.append(gross_new)
        cac.append(cac_i)
        payback.append(payback_i)
        prior = c

    # Retention: compound the monthly factor over 12 months.
    #   NRR  = existing-base revenue after a year (expansion in, churn out; no new logos)
    #   Logo = share of customers still here after a year
    monthly_net_dollar = 1 - rev_churn_m + expansion_m
    nrr_annual = monthly_net_dollar ** 12
    logo_retention_annual = (1 - logo_churn_m) ** 12

    cust_df = pd.DataFrame({
        "month": fc_df["month"].values,
        "customers": np.round(customers).astype(int),
        "new_logos": np.round(new_logos).astype(int),
    })
    metrics = {
        "nrr": nrr_annual,
        "logo_retention": logo_retention_annual,
        "avg_cac": float(np.nanmean(cac)) if np.any(~np.isnan(cac)) else None,
        "avg_payback": float(np.nanmean(payback)) if np.any(~np.isnan(payback)) else None,
        "ending_customers": int(round(customers[-1])),
        "ending_new_logos": int(round(new_logos[-1])),
    }
    return cust_df, metrics


# ---------------------------------------------------------------------------
# A complete, linked 3-statement model (Income Statement -> Balance Sheet ->
# Cash Flow), driven by the forecast. The star is A/R: revenue is recognized
# when billed, but cash only arrives as it's COLLECTED, and the gap sits in A/R.
# A/R is modeled with a COLLECTION (aging) CURVE - what share of a month's
# billings is collected in-month, +1, +2, +3 - which is the "running average of
# the aging" approach, and it produces an implied DSO. The change in A/R is the
# bridge from net income to operating cash on the cash-flow statement.
#
# It balances BY CONSTRUCTION every month (Assets = Liabilities + Equity):
# cash is the cash-flow plug, retained earnings accumulate net income, and the
# double-entry identities make Delta-Assets = Delta-Equity = net income.
# ---------------------------------------------------------------------------
def three_statement(fc_df, hist_rev, gross_margin, opex_pct, starting_cash,
                    collect_curve, tax_rate,
                    capex_pct=0.03, dep_life_months=36, ppe_open=500_000):
    """fc_df: columns month, forecast_revenue. hist_rev: the last >=3 ACTUAL monthly
    revenues (chronological, most recent last) - seeds A/R and collections.
    collect_curve: (c0, c1, c2) collection shares; c3 (collected in +3) is the
    remainder, clamped so the four sum to 1. Returns (income_df, balance_df,
    cashflow_df, metrics)."""
    rev = fc_df["forecast_revenue"].astype(float).values
    H = len(rev)
    months = fc_df["month"].values

    # --- normalize the collection curve so c0+c1+c2+c3 == 1 ---
    c0, c1, c2 = (max(0.0, float(x)) for x in collect_curve)
    head = c0 + c1 + c2
    if head > 1.0:                      # collects too fast - scale back into 100%
        c0, c1, c2, head = c0 / head, c1 / head, c2 / head, 1.0
    c3 = 1.0 - head                     # the rest lands in month +3
    curve = [c0, c1, c2, c3]

    # prior 3 actual months (oldest..newest) for collecting pre-forecast billings
    pr = list(hist_rev[-3:])
    while len(pr) < 3:
        pr = [pr[0]] + pr               # pad if history is short
    r_m1, r_m2, r_m3 = pr[2], pr[1], pr[0]   # last, 2nd-last, 3rd-last actual

    # opening A/R = the still-uncollected portion of the last 3 actual billings
    ar_open = r_m1 * (1 - c0) + r_m2 * (1 - c0 - c1) + r_m3 * (1 - c0 - c1 - c2)

    # full revenue path with the 3 priors in front, so month i can look back 3
    R = [r_m3, r_m2, r_m1] + list(rev)   # index offset of 3

    paid_in = starting_cash + ar_open + ppe_open   # opening equity = opening assets

    inc, bal, cf = [], [], []
    ar_prev, cash_prev, ppe_prev, re_prev = ar_open, float(starting_cash), float(ppe_open), 0.0
    for i in range(H):
        rv = rev[i]
        # --- income statement ---
        cogs = rv * (1 - gross_margin)
        gross = rv * gross_margin
        cash_opex = rv * opex_pct
        ebitda = gross - cash_opex
        dep = ppe_prev / dep_life_months
        ebit = ebitda - dep
        tax = tax_rate * ebit if ebit > 0 else 0.0
        ni = ebit - tax

        # --- A/R via the collection curve ---
        j = i + 3
        collections = (curve[0] * R[j] + curve[1] * R[j - 1]
                       + curve[2] * R[j - 2] + curve[3] * R[j - 3])
        d_ar = rv - collections          # billings minus collections = change in A/R
        ar = ar_prev + d_ar

        # --- PP&E roll (declining-balance depreciation, no vintage tracking) ---
        capex = capex_pct * rv
        ppe = ppe_prev + capex - dep

        # --- cash flow statement ---
        cfo = ni + dep - d_ar            # add back non-cash dep, less the A/R build
        cfi = -capex
        d_cash = cfo + cfi               # no financing after the opening injection
        cash = cash_prev + d_cash

        # --- balance sheet ---
        re = re_prev + ni
        assets = cash + ar + ppe
        equity = paid_in + re            # no liabilities in v1 (A/P + deferred rev are next)
        check = assets - equity          # ~0 by construction

        dso = ar / rv * (365.0 / 12.0) if rv else 0.0

        inc.append({"month": months[i], "revenue": rv, "cogs": cogs, "gross_profit": gross,
                    "opex": cash_opex, "EBITDA": ebitda, "D&A": dep, "operating_income": ebit,
                    "tax": tax, "net_income": ni})
        bal.append({"month": months[i], "cash": cash, "accounts_receivable": ar, "PP&E": ppe,
                    "total_assets": assets, "paid_in_capital": paid_in, "retained_earnings": re,
                    "total_equity": equity, "balance_check": check})
        cf.append({"month": months[i], "net_income": ni, "D&A": dep, "change_in_AR": -d_ar,
                   "cash_from_ops": cfo, "capex": -capex, "net_change_in_cash": d_cash,
                   "ending_cash": cash})

        ar_prev, cash_prev, ppe_prev, re_prev = ar, cash, ppe, re

    income = pd.DataFrame(inc)
    balance = pd.DataFrame(bal)
    cashflow = pd.DataFrame(cf)

    d_cash_arr = cashflow["net_change_in_cash"].values
    avg_burn = -d_cash_arr.mean() if d_cash_arr.mean() < 0 else 0.0
    runway = int(starting_cash / avg_burn) if avg_burn > 0 else None
    dso_series = balance["accounts_receivable"].values / rev * (365.0 / 12.0)

    metrics = {
        "ending_arr": int(rev[-1] * 12),
        "gross_margin": gross_margin,
        "op_margin": float(income["operating_income"].iloc[-1] / rev[-1]) if rev[-1] else 0.0,
        "monthly_oi": int(income["operating_income"].iloc[-1]),
        "net_income": int(income["net_income"].iloc[-1]),
        "ending_ar": int(balance["accounts_receivable"].iloc[-1]),
        "ending_dso": float(dso_series[-1]),
        "avg_dso": float(dso_series.mean()),
        "curve": [round(x, 3) for x in curve],
        "runway": runway,
        "burn": int(avg_burn),
        "min_cash": int(balance["cash"].min()),
        "max_imbalance": float(np.abs(balance["balance_check"].values).max()),
        "balanced": bool(np.abs(balance["balance_check"].values).max() < 1.0),
    }
    return income, balance, cashflow, metrics
