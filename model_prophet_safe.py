import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error

# Prophet import
try:
    from prophet import Prophet
except Exception as e:
    raise RuntimeError(
        "Prophet is not installed. Install with: pip install prophet"
    ) from e

# -----------------------
# Paths
# -----------------------
DATA = r"D:\DevProjects\Thesis\TranForcasting\Dataset\processed\daily_features.csv"
OUT_DIR = r"D:\DevProjects\Thesis\TranForcasting\Dataset\processed"
os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------
# Helpers
# -----------------------
def mape_excl_zero(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = (y_true != 0) & np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0

# -----------------------
# Load & prepare
# -----------------------
df = pd.read_csv(DATA, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

# Target and safe regressors
target = "total_amt"
safe_exog = [
    "dow_sin", "dow_cos",
    "is_weekend", "month",
    "is_month_start", "is_month_end",
    "holiday_flag", "payday_flag",
]
safe_exog = [c for c in safe_exog if c in df.columns]

# Prophet expects ds (date) and y (target)
data = pd.DataFrame({
    "ds": df["date"],
    "y": pd.to_numeric(df[target], errors="coerce")
})
# Attach regressors
X = df[safe_exog].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
# Impute any missing regressor values with median (computed on full history—ok because they’re calendar features)
X = X.fillna(X.median(numeric_only=True))

data = pd.concat([data, X], axis=1)

# -----------------------
# Split (last 30 days for test)
# -----------------------
H = 30
train = data.iloc[:-H].copy()
test  = data.iloc[-H:].copy()

# -----------------------
# Fit Prophet with regressors
# -----------------------
m = Prophet(
    weekly_seasonality=True,
    yearly_seasonality=False,  # period is ~1.5 years; year effects may be weak
    seasonality_mode="multiplicative",
    changepoint_prior_scale=0.5,   # a bit flexible, adjust if over/underfit
)
# add regressors
for col in safe_exog:
    m.add_regressor(col)

m.fit(train[["ds", "y"] + safe_exog])

# -----------------------
# Make future DataFrame for exactly the test window
# -----------------------
future = test[["ds"] + safe_exog].copy()
forecast = m.predict(future)

# -----------------------
# Evaluate on test window
# -----------------------
y_true = test["y"].to_numpy(float)
y_pred = forecast["yhat"].to_numpy(float)

mae  = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mape = mape_excl_zero(y_true, y_pred)

print("\n===== Prophet (safe exog + weekly) RESULTS (last 30 days) =====")
print(f"MAE:           {mae:.3f}")
print(f"RMSE:          {rmse:.3f}")
print(f"MAPE%(excl0):  {mape:.3f}")

# -----------------------
# Plot & save
# -----------------------
plt.figure(figsize=(12,6))
plt.plot(test["ds"], y_true, label="Actual", color="black", linewidth=2)
plt.plot(test["ds"], y_pred, label="Prophet (safe exog) Forecast", linestyle="--", color="tab:green")
plt.title("Prophet (safe exog + weekly) Forecast vs Actual (last 30 days)")
plt.xlabel("Date")
plt.ylabel("Total Amount")
plt.legend()
plt.tight_layout()

out_file = os.path.join(OUT_DIR, "prophet_safe_forecast.png")
plt.savefig(out_file, dpi=150)
print(f"✔ Saved Prophet plot to {out_file}")

# Optional: components plot (trend/weekly)
try:
    comp = m.plot_components(forecast)
    comp_file = os.path.join(OUT_DIR, "prophet_components.png")
    comp.savefig(comp_file, dpi=150, bbox_inches="tight")
    print(f"✔ Saved Prophet components to {comp_file}")
except Exception as e:
    print(f"(Skipping components plot: {e})")
