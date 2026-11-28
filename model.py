"""
model.py - The regression/forecast engine for Signaver.

What it does:
  1. Loads the monthly history (data_gen.py's CSV).
  2. Explains revenue with a transparent set of features:
       - trend        (t and t^2, to track the compounding growth)
       - seasonality  (one indicator per calendar month)
       - cycle        (a sine/cosine pair for the slow multi-year swing)
       - drivers      (last month's marketing spend, and average price/ARPU)
  3. Fits a plain multiple linear regression (sklearn), the same family as
     Carlos's real Cox model: multivariate, every coefficient readable.
  4. Checks whether the fitted driver coefficients match the TRUE ones baked
     into data_gen.py (marketing ~1.8, price ~1200). If they line up, the
     model found reality.
  5. Forecasts forward: hand it assumed future marketing + price and it
     projects revenue. That is the 'flex the drivers' lever the app exposes.

Features are built by hand so the logic is yours to walk, nothing hidden.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

CYCLE_PERIOD = 30   # must match data_gen (the longer cyclical swing)


def _feature_frame(months, t, mkt_lag, price, mkt_mean, price_mean):
    """Assemble the regression feature matrix from already-prepared inputs.
    months : array of pd.Period (calendar month)
    t      : integer time index (0 at the first HISTORY month, continues forward)
    mkt_lag: last month's marketing spend, aligned to each row
    price  : average price (ARPU) for each row
    *_mean : centering constants from history (keep coefficients interpretable)
    """
    X = pd.DataFrame(index=range(len(t)))
    X["t"] = t
    X["t2"] = t ** 2
    mon = np.array([m.month for m in months])
    for m in range(2, 13):                      # January is the baseline month
        X[f"mon_{m}"] = (mon == m).astype(int)
    X["cyc_sin"] = np.sin(2 * np.pi * t / CYCLE_PERIOD)
    X["cyc_cos"] = np.cos(2 * np.pi * t / CYCLE_PERIOD)
    X["mkt_lag"] = np.asarray(mkt_lag, float) - mkt_mean
    X["price"] = np.asarray(price, float) - price_mean
    return X


def fit(df):
    """Fit the model on the historical dataframe (month, marketing_spend, avg_price, revenue)."""
    months = pd.PeriodIndex(df["month"], freq="M")
    t = np.arange(len(df))
    mkt = df["marketing_spend"].values
    mkt_lag = np.concatenate([[mkt[0]], mkt[:-1]])          # last month's spend drives this month
    mkt_mean, price_mean = mkt.mean(), df["avg_price"].mean()

    X = _feature_frame(months, t, mkt_lag, df["avg_price"].values, mkt_mean, price_mean)
    y = df["revenue"].values
    reg = LinearRegression().fit(X, y)

    model = {
        "reg": reg, "cols": list(X.columns),
        "mkt_mean": mkt_mean, "price_mean": price_mean,
        "n_hist": len(df), "last_month": months[-1],
        "last_mkt": mkt[-1],
    }
    return model, reg.predict(X), reg.score(X, y)


def forecast(model, horizon, future_marketing, future_price):
    """Project `horizon` months past the history.
    future_marketing, future_price: assumed driver paths for the forecast months (len == horizon).
    """
    n_hist = model["n_hist"]
    fut_months = pd.period_range(model["last_month"] + 1, periods=horizon, freq="M")
    t = np.arange(n_hist, n_hist + horizon)
    mkt = np.asarray(future_marketing, float)
    # first forecast month's lag is the last HISTORY month's marketing
    mkt_lag = np.concatenate([[model["last_mkt"]], mkt[:-1]])

    X = _feature_frame(fut_months, t, mkt_lag, future_price, model["mkt_mean"], model["price_mean"])
    X = X[model["cols"]]
    pred = model["reg"].predict(X)
    return pd.DataFrame({
        "month": fut_months.astype(str),
        "marketing_spend": mkt.astype(int),
        "avg_price": np.round(future_price, 2),
        "forecast_revenue": pred.round(0).astype(int),
    })


def backtest(df, holdout=6):
    """Honest out-of-sample check: hide the last `holdout` months, fit on the rest,
    then forecast the hidden months using their ACTUAL drivers (so we measure the
    MODEL's error, not a guess about the future). Returns the predictions vs actuals
    and the error. This is the number that answers 'how do you know it's any good?'.
    """
    train = df.iloc[:-holdout]
    test = df.iloc[-holdout:]
    mdl, _, _ = fit(train)
    fc = forecast(mdl, holdout, test["marketing_spend"].values, test["avg_price"].values)

    pred = fc["forecast_revenue"].values.astype(float)
    actual = test["revenue"].values.astype(float)
    resid = actual - pred
    mape = float(np.mean(np.abs(resid / actual)))      # typical % miss
    rmse = float(np.sqrt(np.mean(resid ** 2)))         # typical $ miss
    return {
        "holdout": holdout,
        "months": test["month"].values,
        "actual": actual,
        "pred": pred,
        "mape": mape,
        "rmse": rmse,
    }


if __name__ == "__main__":
    df = pd.read_csv("data/signaver_monthly.csv")
    model, fitted, r2 = fit(df)
    coef = dict(zip(model["cols"], model["reg"].coef_))

    print(f"Fit R^2: {r2:.4f}")
    print("Recovered driver coefficients (vs the true values baked into data_gen):")
    print(f"  marketing (per $1, lagged):  {coef['mkt_lag']:.2f}   (true 1.80)")
    print(f"  price     (per $1 ARPU):     {coef['price']:.0f}   (true 1200)")

    # a 12-month forecast with drivers held near recent levels
    fut_mkt = np.full(12, df["marketing_spend"].iloc[-12:].mean())
    fut_price = np.full(12, df["avg_price"].iloc[-1])
    fc = forecast(model, 12, fut_mkt, fut_price)
    print("\n12-month forecast (drivers held flat at recent levels):")
    print(fc.to_string(index=False))
    print(f"\nForecast ending ARR: ${fc['forecast_revenue'].iloc[-1] * 12:,}")
