"""
app.py - Signaver revenue forecast + financials, interactive.

Run locally:   streamlit run app.py

Move the driver sliders in the sidebar and both the forecast and the financials
respond live. Two tabs: Forecast (the model) and Financials (the P&L it implies).
"""
import os

import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

import data_gen
import model as M
import financials as F
import scenario as SC
import ai as AI


def _get_secret(name):
    """Read a secret from Streamlit secrets, falling back to the environment; None if unset."""
    try:
        v = st.secrets.get(name)
        if v:
            return v
    except Exception:
        pass
    return os.environ.get(name)


def _get_api_key():
    return _get_secret("ANTHROPIC_API_KEY")

st.set_page_config(page_title="Signaver Forecast", page_icon="chart_with_upwards_trend", layout="wide")

# ---------------- aesthetic: match vazlos.com (ink / cream / gold, DM Serif + Urbanist) ----------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=Urbanist:wght@300;400;500;600;700&display=swap');

    :root {
        --ink:#0D1B23; --ink2:#11212B; --cream:#ECE5D8;
        --muted:#87929A; --muted2:#5F6D75; --gold:#D8A24E;
    }
    html, body, .stApp, [data-testid="stAppViewContainer"], .stMarkdown, p, label, .stCaption {
        font-family:'Urbanist', system-ui, -apple-system, sans-serif;
    }
    .stApp { background: var(--ink); }

    /* headings + metric values in the editorial serif */
    h1, h2, h3, [data-testid="stMetricValue"] {
        font-family:'DM Serif Display', 'Iowan Old Style', Georgia, serif !important;
        color: var(--cream); font-weight:400;
    }
    [data-testid="stMetricValue"] { font-size:2.1rem; line-height:1.1; }

    /* mono, tracked, uppercase for labels - the vazlos.com signature */
    [data-testid="stMetricLabel"], .stTabs [data-baseweb="tab"] {
        font-family:ui-monospace,'SF Mono','Cascadia Mono',Consolas,monospace !important;
        text-transform:uppercase; letter-spacing:.14em; font-size:.74rem;
    }
    [data-testid="stMetricLabel"] p { color:var(--muted) !important; }
    .stTabs [aria-selected="true"] { color:var(--gold) !important; }

    /* push the last tab (Ask - the AI layer) to the far right, separate from the data tabs */
    .stTabs [role="tablist"] > [role="tab"]:last-child { margin-left:auto; }

    a, a:visited { color:var(--gold); }
    [data-testid="stSidebar"] { background:var(--ink2); border-right:1px solid rgba(236,229,216,.07); }

    /* custom hero header */
    .sig-eyebrow {
        font-family:ui-monospace,Consolas,monospace; text-transform:uppercase;
        letter-spacing:.24em; font-size:.72rem; color:var(--gold); margin-bottom:.55rem;
    }
    .sig-title {
        font-family:'DM Serif Display', Georgia, serif; color:var(--cream);
        font-size:3.3rem; line-height:1.03; margin:0;
    }
    .sig-title i { font-style:italic; color:var(--cream); }
    .sig-sub { color:var(--muted); font-size:1.02rem; margin:.7rem 0 0; max-width:64ch; line-height:1.5; }
    .sig-rule { height:1px; background:linear-gradient(90deg,var(--gold),transparent); margin:1.1rem 0 .4rem; }

    /* accounting-style statement table: pinned line-item column, right-aligned figures */
    .stmt-wrap { overflow-x:auto; border:1px solid rgba(236,229,216,.09); border-radius:6px; max-width:100%; }
    .stmt { border-collapse:separate; border-spacing:0; width:max-content; table-layout:fixed;
            white-space:nowrap; color:var(--cream);
            font-family:ui-monospace,'SF Mono','Cascadia Mono',Consolas,monospace; font-size:.8rem; }
    .stmt thead th { position:sticky; top:0; width:8rem; background:var(--ink2); color:var(--muted); font-weight:500;
            text-transform:uppercase; letter-spacing:.05em; font-size:.66rem; padding:.55rem .85rem;
            text-align:right; border-bottom:1px solid rgba(236,229,216,.14); }
    .stmt th.li { position:sticky; left:0; z-index:3; width:11rem; background:var(--ink2); text-align:left;
            color:var(--cream); font-family:'Urbanist',sans-serif; font-weight:500; font-size:.82rem;
            padding:.45rem 1rem .45rem .9rem; box-shadow:1px 0 0 rgba(236,229,216,.12); }
    .stmt thead th.li-head { z-index:4; }
    .stmt td.num { text-align:right; padding:.45rem .85rem; font-variant-numeric:tabular-nums; }
    .stmt td.neg { color:#D98C8C; }
    /* sticky first-column backgrounds must be OPAQUE or scrolled cells ghost through */
    .stmt tbody tr:nth-child(even) td { background:rgba(236,229,216,.025); }
    .stmt tbody tr:nth-child(even) th.li { background:#15242D; }
    .stmt tbody tr:hover td { background:rgba(216,162,78,.09); }
    .stmt tbody tr:hover th.li { background:#2A2A1E; }
    .stmt tbody tr.total td, .stmt tbody tr.total th.li { border-top:1px solid rgba(236,229,216,.2); font-weight:600; }
    </style>
    """,
    unsafe_allow_html=True,
)


def abbr(x):
    """Abbreviate a dollar amount: thousands as a whole $K, millions as $M to 2 places."""
    x = float(x)
    if abs(x) >= 1_000_000:
        return f"${x / 1_000_000:.2f}M"
    if abs(x) >= 1_000:
        return f"${x / 1_000:.0f}K"
    return f"${x:,.0f}"


def exact(x):
    return f"${float(x):,.0f}"


# Proper line-item labels for the statements (keep acronyms upper-cased).
STMT_LABELS = {
    "revenue": "Revenue", "cogs": "COGS", "gross_profit": "Gross profit",
    "opex": "Operating expense", "EBITDA": "EBITDA", "D&A": "D&A",
    "operating_income": "Operating income", "tax": "Tax", "net_income": "Net income",
    "cash": "Cash", "accounts_receivable": "Accounts receivable", "PP&E": "PP&E",
    "total_assets": "Total assets", "paid_in_capital": "Paid-in capital",
    "retained_earnings": "Retained earnings", "total_equity": "Total equity",
    "balance_check": "Balance check", "change_in_AR": "Change in A/R",
    "cash_from_ops": "Cash from operations", "capex": "Capex",
    "net_change_in_cash": "Net change in cash", "ending_cash": "Ending cash",
}
# Subtotal / total rows get a rule above and bold weight, like a real statement.
STMT_TOTALS = {"gross_profit", "operating_income", "net_income",
               "total_assets", "total_equity", "net_change_in_cash"}


def _acct(v):
    """Accounting format: $1,234 for positives, ($1,234) for negatives, $0 for ~zero."""
    v = float(v)
    if abs(v) < 0.5:
        return "$0"
    s = f"${abs(v):,.0f}"
    return f"({s})" if v < 0 else s


def _statement_html(stmt_df):
    """Render a statement as a pivoted accounting table: line items down the left,
    months across the top, figures right-aligned, negatives in parentheses."""
    t = stmt_df.set_index("month").T
    months = [str(m) for m in t.columns]
    heads = "".join(f"<th>{m}</th>" for m in months)
    rows = ""
    for name, row in t.iterrows():
        label = STMT_LABELS.get(name, name.replace("_", " ").capitalize())
        tr_cls = " class=\"total\"" if name in STMT_TOTALS else ""
        tds = ""
        for m in t.columns:
            v = float(row[m])
            tds += f'<td class="num{" neg" if v < 0 else ""}">{_acct(v)}</td>'
        rows += f'<tr{tr_cls}><th class="li">{label}</th>{tds}</tr>'
    return (f'<div class="stmt-wrap"><table class="stmt">'
            f'<thead><tr><th class="li li-head">&nbsp;</th>{heads}</tr></thead>'
            f'<tbody>{rows}</tbody></table></div>')


# vazlos.com chart palette: cream = truth, gold = model, slate = reference
CREAM, GOLD, SLATE, MUTED = "#ECE5D8", "#D8A24E", "#5F6D75", "#87929A"


def _style(chart):
    """Editorial dark-theme styling for an Altair chart (transparent view, cream/gold/slate)."""
    return (chart
            .configure_view(strokeOpacity=0)
            .configure_axis(labelColor=MUTED, titleColor=CREAM,
                            gridColor="rgba(236,229,216,0.06)", domainColor="rgba(236,229,216,0.16)",
                            tickColor="rgba(236,229,216,0.16)", labelFont="Urbanist", titleFont="Urbanist")
            .configure_legend(labelColor=CREAM, titleColor=CREAM, labelFont="Urbanist"))


@st.cache_resource
def load_and_fit():
    """Generate the current synthetic history, fit the model, and run the out-of-sample
    backtest once per session."""
    df = data_gen.generate()
    mdl, fitted, r2 = M.fit(df)
    bt = M.backtest(df, holdout=6)
    return df, mdl, fitted, r2, bt


df, mdl, fitted, r2, bt = load_and_fit()
hist = df.copy()
hist["month_dt"] = pd.PeriodIndex(hist["month"], freq="M").to_timestamp()

# ---------------- header ----------------
st.markdown(
    """
    <div class="sig-eyebrow">Signaver &nbsp;&middot;&nbsp; a fictional SaaS &nbsp;&middot;&nbsp; FP&amp;A capability demo</div>
    <h1 class="sig-title">Revenue forecast, <i>and the model behind it.</i></h1>
    <div class="sig-sub">Synthetic data, regenerated to the current month &mdash; always a live &lsquo;as of today&rsquo;
    scenario. Move a driver and the forecast, the P&amp;L, and the unit economics all respond together.</div>
    <div class="sig-rule"></div>
    """,
    unsafe_allow_html=True,
)

# ---------------- sidebar: the levers ----------------
st.sidebar.header("Scenario")

DEF_HORIZON = 12
recent_mkt = int(df["marketing_spend"].iloc[-12:].mean())
default_price = round(float(df["avg_price"].iloc[-1]), 1)


def reset_scenario():
    # runs before the widgets re-render, so the sliders pick up these values
    st.session_state["horizon"] = DEF_HORIZON
    st.session_state["mkt"] = recent_mkt
    st.session_state["price"] = default_price
    st.session_state["logo_churn"] = 1.5
    st.session_state["rev_churn"] = 1.0
    st.session_state["expansion"] = 1.5
    st.session_state.baseline = None


horizon = st.sidebar.slider("Forecast horizon (months)", 3, 24, DEF_HORIZON, key="horizon")
mkt = st.sidebar.slider("Monthly marketing spend ($)", 30_000, 90_000, recent_mkt, step=1_000, key="mkt")
price = st.sidebar.slider("Average price / ARPU ($)", 44.0, 62.0, default_price, step=0.5, key="price")

st.sidebar.markdown("**Retention** &nbsp;<span style='color:#87929A;font-size:.8em'>— now feeds revenue</span>",
                    unsafe_allow_html=True)
logo_churn = st.sidebar.slider("Monthly logo churn", 0.0, 5.0, 1.5, step=0.1, key="logo_churn",
                               format="%.1f%%", help="Share of customers that leave each month.") / 100
rev_churn = st.sidebar.slider("Monthly gross $ churn", 0.0, 5.0, 1.0, step=0.1, key="rev_churn",
                              format="%.1f%%",
                              help="Revenue lost each month from the existing base. Now compounds against "
                                   "the revenue forecast, not just the SaaS metrics.") / 100
expansion = st.sidebar.slider("Monthly expansion", 0.0, 5.0, 1.5, step=0.1, key="expansion",
                              format="%.1f%%",
                              help="Upsell / seat growth each month on the existing base. Also feeds revenue.") / 100
st.sidebar.caption("Move a lever; the forecast, the financials, and the unit economics update together. "
                   "Net churn (churn − expansion) compounds against the revenue base over the horizon.")
st.sidebar.button("Reset to clean trend", on_click=reset_scenario, use_container_width=True)

# ---- lock a scenario to compare against ----
if "baseline" not in st.session_state:
    st.session_state.baseline = None
bc1, bc2 = st.sidebar.columns(2)
if bc1.button("Pin as baseline", use_container_width=True):
    st.session_state.baseline = {"mkt": mkt, "price": price}
if bc2.button("Clear", use_container_width=True):
    st.session_state.baseline = None
if st.session_state.baseline:
    _b = st.session_state.baseline
    st.sidebar.caption(
        f"Baseline pinned at marketing ${_b['mkt']:,} and ARPU ${_b['price']:.2f}. "
        "Move a slider to compare against it."
    )

# ---------------- forecasts ----------------
# Churn/expansion now feed revenue: a compounding net-retention overlay on the
# regression forecast, anchored so the slider defaults reproduce it exactly.
_mult = SC.churn_multiplier(rev_churn, expansion, horizon)
fc = M.forecast(mdl, horizon, np.full(horizon, mkt), np.full(horizon, price))
fc["forecast_revenue"] = (fc["forecast_revenue"].astype(float) * _mult).round(0).astype(int)
fc["month_dt"] = pd.PeriodIndex(fc["month"], freq="M").to_timestamp()

base_fc = None
if st.session_state.baseline:
    _b = st.session_state.baseline
    base_fc = M.forecast(mdl, horizon, np.full(horizon, _b["mkt"]), np.full(horizon, _b["price"]))
    base_fc["forecast_revenue"] = (base_fc["forecast_revenue"].astype(float) * _mult).round(0).astype(int)
    base_fc["month_dt"] = pd.PeriodIndex(base_fc["month"], freq="M").to_timestamp()

cur_mrr = int(df["revenue"].iloc[-1])
end_mrr = int(fc["forecast_revenue"].iloc[-1])

tab_fc, tab_fin, tab_saas, tab_ask = st.tabs(["Forecast", "Financials", "SaaS Metrics", "Ask"])

# ================= FORECAST TAB =================
with tab_fc:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current MRR", abbr(cur_mrr), help=f"Exact: {exact(cur_mrr)}")
    c2.metric("Current ARR", abbr(cur_mrr * 12), help=f"Exact: {exact(cur_mrr * 12)}")
    c3.metric(f"Forecast MRR (+{horizon} mo)", abbr(end_mrr), f"{(end_mrr / cur_mrr - 1) * 100:.1f}%",
              help=f"Exact: {exact(end_mrr)}")
    end_arr = end_mrr * 12
    if base_fc is not None:
        base_end_arr = int(base_fc["forecast_revenue"].iloc[-1]) * 12
        d = end_arr - base_end_arr
        c4.metric("Forecast ending ARR", abbr(end_arr),
                  delta=f"{'+' if d >= 0 else '-'}{abbr(abs(d))} vs baseline",
                  help=f"Exact: {exact(end_arr)}  |  baseline {exact(base_end_arr)}")
    else:
        c4.metric("Forecast ending ARR", abbr(end_arr), help=f"Exact: {exact(end_arr)}")

    view = st.radio("View", ["Full history", "YTD", "Last 12 months"],
                    horizontal=True, key="view")
    if view == "YTD":
        cutoff = pd.Timestamp(year=pd.Timestamp.today().year, month=1, day=1)
    elif view == "Last 12 months":
        cutoff = hist["month_dt"].max() - pd.DateOffset(months=11)
    else:
        cutoff = None
    if cutoff is not None:
        cutoff = min(cutoff, hist["month_dt"].max())   # always keep the latest actual visible

    a = hist[["month_dt", "revenue"]].rename(columns={"revenue": "value"})
    a["series"] = "Actual"
    f = fc[["month_dt", "forecast_revenue"]].rename(columns={"forecast_revenue": "value"})
    f["series"] = "Forecast"
    frames = [a, f]
    if base_fc is not None:
        bdf = base_fc[["month_dt", "forecast_revenue"]].rename(columns={"forecast_revenue": "value"})
        bdf["series"] = "Baseline"
        frames.append(bdf)
    chart_df = pd.concat(frames, ignore_index=True)
    if cutoff is not None:
        chart_df = chart_df[chart_df["month_dt"] >= cutoff]

    order = ["Actual", "Baseline", "Forecast"]
    colmap = {"Actual": CREAM, "Baseline": SLATE, "Forecast": GOLD}
    present = [s for s in order if s in set(chart_df["series"])]
    cbase = alt.Chart(chart_df).encode(
        x=alt.X("month_dt:T", title="Month"),
        y=alt.Y("value:Q", title="Revenue", axis=alt.Axis(format="$~s"),
                scale=alt.Scale(zero=(cutoff is None))),
        color=alt.Color("series:N", sort=present,
                        scale=alt.Scale(domain=present, range=[colmap[s] for s in present]),
                        legend=alt.Legend(orient="bottom", title=None, direction="horizontal")),
    )
    line = cbase.mark_line(size=2)
    points = cbase.mark_circle(size=40, opacity=0).encode(
        tooltip=[alt.Tooltip("month_dt:T", title="Month", format="%b %Y"),
                 alt.Tooltip("series:N", title="Series"),
                 alt.Tooltip("value:Q", title="Revenue", format="$,.0f")]
    )

    # held-out backtest predictions as a gold dashed line over the actuals - its own
    # layer, kept out of the color legend so the legend stays to the three real series.
    ho_df = pd.DataFrame({
        "month_dt": pd.PeriodIndex(bt["months"], freq="M").to_timestamp(),
        "value": bt["pred"],
    })
    if cutoff is not None:
        ho_df = ho_df[ho_df["month_dt"] >= cutoff]
    holdout = alt.Chart(ho_df).mark_line(color=GOLD, strokeDash=[6, 4], size=2).encode(
        x="month_dt:T", y="value:Q",
        tooltip=[alt.Tooltip("month_dt:T", title="Month", format="%b %Y"),
                 alt.Tooltip("value:Q", title="Held-out prediction", format="$,.0f")],
    )

    # 95% confidence band around the forward forecast, sized by the out-of-sample
    # backtest error (not a textbook interval): how wrong the model was on unseen data.
    band_half = 1.96 * bt["rmse"]
    band_df = fc[["month_dt", "forecast_revenue"]].copy()
    band_df["lower"] = (band_df["forecast_revenue"] - band_half).clip(lower=0)
    band_df["upper"] = band_df["forecast_revenue"] + band_half
    if cutoff is not None:
        band_df = band_df[band_df["month_dt"] >= cutoff]
    band = alt.Chart(band_df).mark_area(opacity=0.22, color=GOLD).encode(
        x=alt.X("month_dt:T"),
        y=alt.Y("lower:Q", scale=alt.Scale(zero=(cutoff is None))), y2=alt.Y2("upper:Q"),
        tooltip=[alt.Tooltip("month_dt:T", title="Month", format="%b %Y"),
                 alt.Tooltip("lower:Q", title="Low", format="$,.0f"),
                 alt.Tooltip("upper:Q", title="High", format="$,.0f")],
    )
    st.altair_chart(_style(alt.layer(band, line, points, holdout).properties(height=360)),
                    use_container_width=True, theme=None)
    st.caption(
        f"**Validated out-of-sample:** held out the last {bt['holdout']} months, fit on the rest, "
        f"and forecast the hidden months with their real drivers. Typical miss: "
        f"**{bt['mape'] * 100:.1f}% (MAPE), ~{abbr(bt['rmse'])}**. The gold dashed line is those held-out "
        f"predictions laid over the actuals - the model calling months it never saw. The shaded band is that "
        f"error at 95% ({abbr(band_half)} either side)."
    )

    with st.expander("Under the hood - what the model learned"):
        coef = dict(zip(mdl["cols"], mdl["reg"].coef_))
        st.write(f"**Fit quality (R-squared):** {r2:.3f}  (in-sample)")
        st.write(f"**Out-of-sample backtest:** last {bt['holdout']} months held out, MAPE "
                 f"{bt['mape'] * 100:.1f}%, RMSE {exact(bt['rmse'])}. This is the honest accuracy number: "
                 "the model never saw these months when it was fit.")
        st.write(f"**Marketing effect:** about ${coef['mkt_lag']:.2f} of revenue per $1 of spend, one month later.")
        st.write(f"**Price effect:** about ${coef['price']:.0f} of revenue per $1 of ARPU.")
        st.write("Features: a growth trend (t and t-squared), one indicator per calendar month for seasonality, "
                 "a sine/cosine pair for the longer cycle, and the two drivers. A plain multiple linear regression.")
        st.write("_The band is drawn from the backtest error, not a theoretical formula, so it reflects how this "
                 "model actually missed on unseen data. It is held flat across the horizon for now (simple and "
                 "walkable); a rolling-origin backtest that lets the band fan out with distance is the next step up._")

# ================= FINANCIALS TAB =================
with tab_fin:
    st.caption("A complete, linked 3-statement - income statement, balance sheet, and cash flow - "
               "built off the forecast. Revenue is booked when billed but reaches cash only as it's "
               "COLLECTED; the gap sits in Accounts Receivable, modeled from a collection (aging) curve. "
               "Move any assumption and all three statements move together.")

    fa1, fa2, fa3 = st.columns(3)
    gm = fa1.slider("Gross margin", 50, 90, 76, key="gm", format="%d%%") / 100
    opex_pct = fa2.slider("Opex (of revenue)", 40, 140, 92, key="opex", format="%d%%") / 100
    cash0 = fa3.number_input("Starting cash ($)", 0, 50_000_000, 2_000_000, step=250_000, key="cash0")

    st.caption("**Collections & tax** - how fast billed revenue turns into cash (your A/R driver), and the tax rate.")
    wa1, wa2, wa3, wa4 = st.columns(4)
    col0 = wa1.slider("Collected in-month", 0, 100, 25, key="col0", format="%d%%")
    col1 = wa2.slider("Collected +1 month", 0, 100, 35, key="col1", format="%d%%")
    col2 = wa3.slider("Collected +2 months", 0, 100, 25, key="col2", format="%d%%")
    tax_rate = wa4.slider("Tax rate", 0, 40, 21, key="tax", format="%d%%") / 100
    rest = max(0, 100 - col0 - col1 - col2)
    st.caption(f"Remaining **{rest}%** collected in month +3 (auto-balanced to 100%). "
               "Collect slower and more cash sits in A/R, so the implied DSO rises.")

    inc_df, bal_df, cf_df, fin = F.three_statement(
        fc, df["revenue"].values, gm, opex_pct, cash0,
        collect_curve=(col0 / 100, col1 / 100, col2 / 100), tax_rate=tax_rate)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Forecast ending ARR", abbr(fin["ending_arr"]), help=f"Exact: {exact(fin['ending_arr'])}")
    m2.metric("Operating margin", f"{fin['op_margin'] * 100:.0f}%",
              help=f"Ending monthly operating income: {exact(fin['monthly_oi'])}")
    m3.metric("Implied DSO", f"{fin['ending_dso']:.0f} days",
              help=f"Days sales outstanding implied by the collection curve. Ending A/R {exact(fin['ending_ar'])}.")
    if fin["runway"] is not None:
        m4.metric("Cash runway", f"{fin['runway']} mo",
                  help=f"At ~{abbr(fin['burn'])}/mo net cash burn, from {exact(cash0)} starting cash")
    else:
        m4.metric("Cash runway", "Cash-flow +", help="Net cash flow is positive on average; not burning.")

    if fin["balanced"]:
        st.caption(f"**✓ Balance sheet ties out every month** - Assets = Liabilities + Equity "
                   f"(max difference ${fin['max_imbalance']:.2f}).")
    else:
        st.error(f"Balance sheet off by up to ${fin['max_imbalance']:,.0f} - check the model.")

    dt = pd.PeriodIndex(bal_df["month"], freq="M").to_timestamp()
    cash_df = pd.DataFrame({"month_dt": dt, "cash": bal_df["cash"].values})
    ar_df = pd.DataFrame({"month_dt": dt, "ar": bal_df["accounts_receivable"].values,
                          "dso": bal_df["accounts_receivable"].values / inc_df["revenue"].values * (365 / 12)})
    cc1, cc2 = st.columns(2)
    cash_chart = (
        alt.Chart(cash_df).mark_area(opacity=0.30, color=GOLD, line={"color": GOLD})
        .encode(x=alt.X("month_dt:T", title="Month"),
                y=alt.Y("cash:Q", title="Cash balance", axis=alt.Axis(format="$~s")),
                tooltip=[alt.Tooltip("month_dt:T", title="Month", format="%b %Y"),
                         alt.Tooltip("cash:Q", title="Cash", format="$,.0f")])
        .properties(height=240))
    ar_chart = (
        alt.Chart(ar_df).mark_line(color=CREAM, size=2, point=alt.OverlayMarkDef(color=GOLD, size=24))
        .encode(x=alt.X("month_dt:T", title="Month"),
                y=alt.Y("ar:Q", title="Accounts receivable", axis=alt.Axis(format="$~s"),
                        scale=alt.Scale(zero=False)),
                tooltip=[alt.Tooltip("month_dt:T", title="Month", format="%b %Y"),
                         alt.Tooltip("ar:Q", title="A/R", format="$,.0f"),
                         alt.Tooltip("dso:Q", title="Implied DSO (days)", format=".0f")])
        .properties(height=240))
    cc1.altair_chart(_style(cash_chart), use_container_width=True, theme=None)
    cc2.altair_chart(_style(ar_chart), use_container_width=True, theme=None)

    which = st.radio("Statement", ["Income statement", "Balance sheet", "Cash flow"],
                     horizontal=True, key="stmt")
    stmt = {"Income statement": inc_df, "Balance sheet": bal_df, "Cash flow": cf_df}[which]
    st.markdown(_statement_html(stmt), unsafe_allow_html=True)
    st.caption("Line items down the left, months reading left to right — scroll horizontally through time. "
               "The line-item column stays pinned; negatives read in parentheses (accounting style), "
               "figures right-aligned.")

    with st.expander("How A/R and the three statements link"):
        st.write(
            "**A/R (the driver):** revenue is booked when billed, but cash arrives only as it's collected. "
            "The collection curve sets what share of a month's billings lands in-month, +1, +2, +3; whatever "
            "hasn't been collected is the A/R balance. That curve is the 'running average of the aging' - you "
            "re-tune it as real collections come in. The implied **DSO** falls straight out of it."
        )
        st.write(
            "**The link:** on the cash-flow statement the **change in A/R** bridges net income to operating cash "
            "- a growing A/R is revenue you've earned but not yet received, so it's subtracted. Net income also "
            "flows into retained earnings on the balance sheet, and cash is the cash-flow plug - so all three "
            "statements tie out to the penny every month (Assets = Liabilities + Equity)."
        )
        st.caption("v1 simplifications: D&A is declining-balance on a small PP&E base (capex ~3% of revenue, "
                   "36-month life); no debt; other expenses paid in cash. Accounts payable and deferred revenue "
                   "are the next working-capital items to add.")

# ================= SAAS METRICS TAB =================
with tab_saas:
    st.caption("Unit economics and retention, derived from the same forecast. "
               "Customer counts come straight from the forecast (MRR / ARPU). The retention "
               "levers (logo churn, gross $ churn, expansion) now live in the **sidebar** "
               "because they drive the revenue line too, not just these metrics.")

    start_rev = float(df["revenue"].iloc[-1])
    start_prc = float(df["avg_price"].iloc[-1])
    cust_df, sm = F.saas_metrics(fc, gm, logo_churn, rev_churn, expansion, start_rev, start_prc)

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Net revenue retention", f"{sm['nrr'] * 100:.0f}%",
              help="Existing-base revenue after 12 months (expansion in, churn out, no new logos). "
                   "Above 100% means the base grows on its own.")
    s2.metric("Logo retention", f"{sm['logo_retention'] * 100:.0f}%",
              help="Share of today's customers still here in 12 months.")
    if sm["avg_payback"] is not None:
        s3.metric("CAC payback", f"{sm['avg_payback']:.1f} mo",
                  help=f"Months of gross margin to earn back one customer's acquisition cost. "
                       f"Avg CAC ~{abbr(sm['avg_cac'])} over the forecast.")
    else:
        s3.metric("CAC payback", "n/a", help="No net new logos in this scenario.")
    s4.metric("Customers (end)", f"{sm['ending_customers']:,}",
              help=f"Adding ~{sm['ending_new_logos']:,} gross new logos in the final month.")

    cust_df["month_dt"] = pd.PeriodIndex(cust_df["month"], freq="M").to_timestamp()
    cust_chart = (
        alt.Chart(cust_df)
        .mark_line(color=CREAM, size=2, point=alt.OverlayMarkDef(color=GOLD, size=28))
        .encode(
            x=alt.X("month_dt:T", title="Month"),
            y=alt.Y("customers:Q", title="Customers", scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("month_dt:T", title="Month", format="%b %Y"),
                     alt.Tooltip("customers:Q", title="Customers", format=","),
                     alt.Tooltip("new_logos:Q", title="New logos", format=",")],
        )
        .properties(height=260)
    )
    st.altair_chart(_style(cust_chart), use_container_width=True, theme=None)

    with st.expander("How these are built"):
        st.write(
            "**Customers** = forecast MRR / ARPU, month by month. "
            "**New logos** = the net change plus whatever churned off (so we see gross acquisition, not just net). "
            "**CAC** = that month's marketing spend / gross new logos; **payback** divides CAC by the gross-margin "
            "dollars one customer throws off each month. "
            "**NRR** compounds the monthly `1 - gross $ churn + expansion` factor over 12 months; "
            "**logo retention** compounds `1 - logo churn`. "
            "Change a retention slider and the metrics move; change marketing or ARPU on the left and the whole "
            "forecast underneath them moves too."
        )

# ================= ASK TAB (Level 1 grounded Q&A) =================
with tab_ask:
    gate = _get_secret("APP_PASSCODE")
    unlocked = (not gate) or st.session_state.get("ai_unlocked", False)

    # --- passcode gate (only this tab; the rest of the app stays open) ---
    if not unlocked:
        st.caption("This tab is passcode-protected so only people you've shared the code with can use "
                   "the AI assistant (it runs on a paid API key). The rest of the app is open.")
        pw = st.text_input("Passcode", type="password", key="ai_pw")
        if st.button("Unlock"):
            if pw == gate:
                st.session_state["ai_unlocked"] = True
                st.rerun()
            else:
                st.error("Incorrect passcode.")
    else:
        mode = st.radio(
            "Mode", ["What-if agent (Level 2)", "Grounded Q&A (Level 1)"],
            horizontal=True, key="ai_mode",
            help="The agent SIMULATES scenarios with a tool and reports the impact. Grounded Q&A "
                 "only reads the current numbers (cheaper, single call).")
        agent_mode = mode.startswith("What-if")
        if agent_mode:
            st.caption("Ask a **what-if**. The agent calls a `run_scenario` tool - it changes the "
                       "levers you name, re-runs the forecast, the 3-statement, and the unit economics, "
                       "and answers from the numbers it got back. It can run several scenarios to compare. "
                       "Read-only: it simulates, it never touches your live sliders.")
        else:
            st.caption("Ask about the current numbers. **Grounded** - answers only from the live figures "
                       "on the other tabs, and says so when something isn't in the model (Level 1).")

        api_key = _get_api_key()
        if not api_key:
            st.info(
                "**Add an Anthropic API key to turn this on.** Create one at console.anthropic.com, then "
                "add it to `.streamlit/secrets.toml` as `ANTHROPIC_API_KEY = \"sk-ant-...\"` (or set the "
                "`ANTHROPIC_API_KEY` environment variable) and reload. The key is read from secrets - never "
                "stored in the code."
            )

        if agent_mode:
            examples = [
                "What if churn rises 2 points - how far do ARR and NRR fall?",
                "If I cut marketing 20%, what happens to ending ARR and the runway?",
                "Raise ARPU to $60 - does the operating margin turn positive?",
            ]
        else:
            examples = [
                "If my forecast is off by the backtest error, what's the ARR range?",
                "Is the current scenario cash-flow positive, and why?",
                "Which driver moves revenue more, marketing or price?",
            ]
        q = st.text_input("Your question", key="ai_q", placeholder=examples[0])
        st.caption("Try:  " + "   ·   ".join(f"“{e}”" for e in examples))
        asked = st.button("Ask", type="primary", disabled=not api_key)

        if asked and q.strip() and not agent_mode:
            coef = dict(zip(mdl["cols"], mdl["reg"].coef_))
            runway_txt = f"{fin['runway']} months" if fin["runway"] is not None else "cash-flow positive (not burning)"
            payback_txt = f"{sm['avg_payback']:.1f} months" if sm["avg_payback"] is not None else "n/a"
            snapshot = f"""Company: Signaver, a FICTIONAL B2B SaaS. All data is synthetic. History as of {mdl['last_month']}.

Scenario levers (current):
- Forecast horizon: {horizon} months
- Monthly marketing spend: ${mkt:,}
- Average price / ARPU: ${price:,.2f}

Revenue forecast:
- Current MRR: ${cur_mrr:,} (current ARR ${cur_mrr * 12:,})
- Forecast MRR in {horizon} months: ${end_mrr:,} ({(end_mrr / cur_mrr - 1) * 100:.1f}% vs today)
- Forecast ending ARR: ${end_mrr * 12:,}

Model quality:
- In-sample fit R^2: {r2:.3f}
- Out-of-sample backtest (last {bt['holdout']} months held out): MAPE {bt['mape'] * 100:.1f}%, typical miss ${bt['rmse']:,.0f}
- 95% forecast band: +/- ${1.96 * bt['rmse']:,.0f}

Learned drivers:
- Marketing: about ${coef['mkt_lag']:.2f} of revenue per $1 of spend, one month later
- Price: about ${coef['price']:.0f} of revenue per $1 of ARPU

Financials (current assumptions; full linked 3-statement, balances every month):
- Gross margin: {gm * 100:.0f}%
- Opex: {opex_pct * 100:.0f}% of revenue
- Operating margin (final month): {fin['op_margin'] * 100:.0f}%
- Net income (final month): ${fin['net_income']:,}
- Accounts receivable (ending): ${fin['ending_ar']:,}, an implied DSO of {fin['ending_dso']:.0f} days (modeled from a collection/aging curve {fin['curve']} = share collected in-month, +1, +2, +3)
- Cash runway: {runway_txt}
- Starting cash: ${cash0:,}

SaaS metrics (current assumptions):
- Net revenue retention (annual): {sm['nrr'] * 100:.0f}%
- Logo retention (annual): {sm['logo_retention'] * 100:.0f}%
- CAC payback: {payback_txt}
- Ending customers: {sm['ending_customers']:,}"""
            try:
                with st.spinner("Reading the model..."):
                    ans, meta = AI.answer(q.strip(), snapshot, api_key)
                st.session_state["ai_spend"] = st.session_state.get("ai_spend", 0.0) + meta["cost"]
                st.session_state["ai_count"] = st.session_state.get("ai_count", 0) + 1
                st.session_state["ai_last"] = {"q": q.strip(), "a": ans, "err": None, "meta": meta}
            except Exception as e:
                st.session_state["ai_last"] = {"q": q.strip(), "a": None, "err": str(e), "meta": None}

        if asked and q.strip() and agent_mode:
            baseline_assumptions = {
                "horizon": horizon, "marketing_spend": mkt, "price": price,
                "gross_margin": gm, "opex_pct": opex_pct, "starting_cash": cash0,
                "tax_rate": tax_rate,
                "collect_c0": col0 / 100, "collect_c1": col1 / 100, "collect_c2": col2 / 100,
                "logo_churn_m": logo_churn, "rev_churn_m": rev_churn, "expansion_m": expansion,
            }
            bs = SC.summary(SC.compute(mdl, df, baseline_assumptions))
            runway_b = f"{bs['cash_runway_months']} mo" if bs["cash_runway_months"] is not None else "positive (not burning)"
            payback_b = f"{bs['cac_payback_months']} mo" if bs["cac_payback_months"] is not None else "n/a"
            baseline_text = f"""Current assumptions:
- Horizon {horizon} mo; marketing ${mkt:,}/mo; ARPU ${price:.2f}
- Gross margin {gm * 100:.0f}%; opex {opex_pct * 100:.0f}% of revenue; starting cash ${cash0:,}; tax {tax_rate * 100:.0f}%
- Collections {col0}/{col1}/{col2}% (in-month/+1/+2; the rest in +3)
- Logo churn {logo_churn * 100:.1f}%/mo; gross $ churn {rev_churn * 100:.1f}%/mo; expansion {expansion * 100:.1f}%/mo
Current resulting metrics:
- Ending MRR ${bs['ending_mrr']:,}; ending ARR ${bs['ending_arr']:,}
- Operating margin {bs['operating_margin_pct']}%; net income (final month) ${bs['net_income_final_month']:,}
- Ending A/R ${bs['ending_accounts_receivable']:,}; implied DSO {bs['implied_dso_days']:.0f} days
- Cash runway {runway_b}; min cash over horizon ${bs['min_cash_over_horizon']:,}
- NRR {bs['nrr_annual_pct']}%; logo retention {bs['logo_retention_annual_pct']}%; CAC payback {payback_b}; ending customers {bs['ending_customers']:,}
Churn and expansion feed the revenue forecast (a compounding net-retention overlay anchored at the default assumptions)."""

            def run_tool(name, tool_input):
                if name != "run_scenario":
                    return {"error": f"unknown tool: {name}"}
                merged = dict(baseline_assumptions)
                merged.update({k: v for k, v in tool_input.items() if k in SC.LEVERS and v is not None})
                res = SC.compute(mdl, df, merged)
                changed = {k: merged[k] for k in tool_input if k in SC.LEVERS}
                return {"changed_from_baseline": changed, "results": SC.summary(res)}

            try:
                with st.spinner("Simulating scenarios..."):
                    ans, meta, trace = AI.agent_answer(
                        q.strip(), baseline_text, [SC.tool_schema()], run_tool, api_key)
                st.session_state["ai_spend"] = st.session_state.get("ai_spend", 0.0) + meta["cost"]
                st.session_state["ai_count"] = st.session_state.get("ai_count", 0) + 1
                st.session_state["ai_last"] = {"q": q.strip(), "a": ans, "err": None, "meta": meta, "trace": trace}
            except Exception as e:
                st.session_state["ai_last"] = {"q": q.strip(), "a": None, "err": str(e), "meta": None, "trace": None}

        last = st.session_state.get("ai_last")
        if last:
            st.markdown(f"**Q:** {last['q']}")
            if last.get("a"):
                st.markdown(last["a"])
                tr = last.get("trace")
                if tr:
                    with st.expander(f"Scenarios the agent ran ({len(tr)})"):
                        for i, step in enumerate(tr, 1):
                            chg = step.get("input", {})
                            st.markdown(f"**Run {i}** — changed: `{chg}`")
                            res = step.get("result") or {}
                            r = res.get("results") if isinstance(res, dict) else None
                            if r:
                                st.caption(
                                    f"→ ending ARR ${r['ending_arr']:,} · op margin {r['operating_margin_pct']}% · "
                                    f"NRR {r['nrr_annual_pct']}% · runway {r['cash_runway_months']} mo · "
                                    f"DSO {r['implied_dso_days']:.0f}d · customers {r['ending_customers']:,}")
                            elif isinstance(res, dict) and res.get("error"):
                                st.caption(f"→ error: {res['error']}")
                m = last.get("meta")
                if m:
                    st.caption(
                        f"This answer: {m['in']:,} in + {m['out']:,} out tokens · ≈ ${m['cost']:.3f}"
                        f"   |   Session so far: ${st.session_state.get('ai_spend', 0.0):.3f} over "
                        f"{st.session_state.get('ai_count', 0)} question(s). Account is capped at $10/month."
                    )
            elif last.get("err"):
                st.error(f"Couldn't reach the model: {last['err']}")

        with st.expander("How the grounding works"):
            st.write(
                "On each question the app builds a snapshot of its current numbers (scenario, forecast, "
                "backtest, financials, SaaS metrics) and sends it to Claude with a strict instruction: "
                "answer ONLY from these figures, cite the number, and say \"that's not in the model\" "
                "otherwise. That keeps the AI narrating YOUR model instead of inventing finance - the "
                "difference between a useful demo and a liability. That's **Level 1** (read-only). "
                "**Level 2 (the what-if agent)** goes further: it's given a `run_scenario` tool and "
                "actually changes assumptions, re-runs the forecast + 3-statement + unit economics, and "
                "answers from the results - so it can tell you what happens if churn rises 2 points, not "
                "just read today's number. Same deterministic model underneath; the AI just drives it."
            )
            st.caption(f"Model: {AI.MODEL}. Swap to claude-haiku-5-5 in ai.py for a cheaper, faster demo.")
