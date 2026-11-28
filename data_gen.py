"""
data_gen.py - Synthetic monthly revenue history for Signaver, a fictional B2B SaaS.

The point: build a realistic monthly series a regression can actually learn from.

    revenue  =  trend          (compounding underlying growth)
             +  seasonality    (a fixed calendar-month pattern)
             +  cycle          (a slow multi-year swing)
             +  driver effects (marketing spend, average price)
             +  noise          (random month-to-month)

The 'true' driver coefficients (MKT_COEF, PRICE_COEF) are KNOWN here on purpose:
  - model.py can be checked against them (did the regression recover reality?)
  - app.py can let a user flex the drivers and watch the forecast respond.

Everything is parameterized at the top so the company's shape is yours to tune.
Synthetic data only; these are Signaver's own numbers, not tied to any employer's.
"""
import os
import numpy as np
import pandas as pd

# ---------------- Parameters (tune these) ----------------
SEED = 42
# History ends at END (the last month of actuals) and runs back N_MONTHS.
# END = None  ->  the last COMPLETED month before today, so the series is always current.
# Pin it instead by setting a string, e.g. END = "2025-12".
END = None
N_MONTHS = 48              # 4 years of monthly history
BASE_MRR = 180_000         # starting monthly revenue (~$2.2M ARR)
MONTHLY_GROWTH = 0.021     # ~2.1%/month compounding underlying growth -> ~$5.7M ARR by the end

# Additive seasonal dollars by calendar month (B2B SaaS: soft summer, strong Q4)
SEASONALITY = {
    1: -8_000, 2: -4_000, 3: 6_000, 4: 4_000, 5: 0, 6: -10_000,
    7: -12_000, 8: -6_000, 9: 8_000, 10: 12_000, 11: 16_000, 12: 10_000,
}

CYCLE_AMPLITUDE = 20_000   # dollar swing of the slow cycle
CYCLE_PERIOD = 30          # months per full cycle (a ~2.5-year wave)

# Driver effects: how much revenue moves per unit of each driver
MKT_COEF = 1.8             # $ of revenue per $1 of marketing spend (applied with a 1-month lag)
PRICE_COEF = 1_200         # $ of revenue per $1 of average price (ARPU) above its mean
NOISE_SD = 5_000           # standard deviation of the random noise


def generate():
    rng = np.random.default_rng(SEED)
    if END is None:
        end_p = pd.Period(pd.Timestamp.today(), freq="M") - 1   # last completed month
    else:
        end_p = pd.Period(END, freq="M")
    idx = pd.period_range(end=end_p, periods=N_MONTHS, freq="M")
    t = np.arange(N_MONTHS)

    # --- the two drivers, each on its own realistic path ---
    # marketing spend: fluctuates around a level with periodic campaign pushes,
    # kept largely INDEPENDENT of the growth trend so its effect is identifiable
    # (if it just ramped with growth, a regression could not separate the two).
    marketing_spend = rng.normal(55_000, 9_000, N_MONTHS)
    marketing_spend[3::6] += 18_000               # a campaign push roughly every 6 months
    # average price (ARPU): a few discrete repricing events plus small noise,
    # NOT a smooth trend, so it does not collide with the growth term.
    avg_price = np.full(N_MONTHS, 52.0)
    # discrete repricing events in BOTH directions (so price does not drift with growth)
    for mo, delta in {8: +5, 16: -6, 24: +4, 32: -5, 40: +6}.items():
        if mo < N_MONTHS:
            avg_price[mo:] += delta
    avg_price += rng.normal(0, 0.5, N_MONTHS)

    # --- the components that build revenue ---
    trend = BASE_MRR * (1 + MONTHLY_GROWTH) ** t
    month_num = np.array([p.month for p in idx])
    seasonal = np.array([SEASONALITY[m] for m in month_num])
    cycle = CYCLE_AMPLITUDE * np.sin(2 * np.pi * t / CYCLE_PERIOD)

    # marketing is a LEADING driver: last month's spend moves this month's revenue
    mkt_lag = np.concatenate([[marketing_spend[0]], marketing_spend[:-1]])
    mkt_effect = MKT_COEF * (mkt_lag - mkt_lag.mean())
    price_effect = PRICE_COEF * (avg_price - avg_price.mean())

    noise = rng.normal(0, NOISE_SD, N_MONTHS)

    revenue = trend + seasonal + cycle + mkt_effect + price_effect + noise

    return pd.DataFrame({
        "month": idx.astype(str),
        "marketing_spend": marketing_spend.round(0).astype(int),
        "avg_price": avg_price.round(2),
        "revenue": revenue.round(0).astype(int),
    })


if __name__ == "__main__":
    df = generate()
    os.makedirs("data", exist_ok=True)
    out = os.path.join("data", "signaver_monthly.csv")
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} months -> {out}\n")
    print("First 6 months:")
    print(df.head(6).to_string(index=False))
    print("\nLast 6 months:")
    print(df.tail(6).to_string(index=False))
    print(f"\nRevenue range: ${df.revenue.min():,} to ${df.revenue.max():,} per month")
    print(f"Implied ending ARR: ${df.revenue.iloc[-1] * 12:,}")
