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
