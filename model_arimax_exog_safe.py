import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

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

def standardize_train_test(X_train, X_test):
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0).replace(0, np.nan)
    X_train_std = (X_train - mean) / std
    X_test_std  = (X_test  - mean) / std
    return X_train_std.fillna(0.0), X_test_std.fillna(0.0)

# -----------------------
# Load & prepare
# -----------------------
df = pd.read_csv(DATA, parse_dates=["date"])
df = df.sort_values("date").set_index("date").asfreq("D")

target = "total_amt"
y = pd.to_numeric(df[target], errors="coerce")

# SAFE exogenous features (known before the day starts)
safe_exog = [
    "dow_sin", "dow_cos",
    "is_weekend", "month",
    "is_month_start", "is_month_end",
    "holiday_flag", "payday_flag",
]
# keep only those that exist
safe_exog = [c for c in safe_exog if c in df.columns]

X = df[safe_exog].copy()
X = X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)

# -----------------------
# Split (last 30 days as test)
# -----------------------
H = 30
y_train, y_test = y.iloc[:-H].copy(), y.iloc[-H:].copy()
X_train, X_test = X.iloc[:-H].copy(), X.iloc[-H:].copy()

# Impute with train medians
med = X_train.median(axis=0)
X_train = X_train.fillna(med)
X_test  = X_test.reindex(columns=X_train.columns).fillna(med)

# Standardize
X_train_std, X_test_std = standardize_train_test(X_train, X_test)

print("\n[Diagnostics] Exog (safe) columns:", list(X_train_std.columns))

# -----------------------
# Fit ARIMAX (no seasonal part here)
# -----------------------
model = SARIMAX(
    y_train,
    exog=X_train_std,
    order=(1, 0, 1),
    seasonal_order=(0, 0, 0, 0),
    enforce_stationarity=True,
    enforce_invertibility=True
)
res = model.fit(disp=False)

# -----------------------
# Forecast last H days
# -----------------------
fc = res.get_forecast(steps=H, exog=X_test_std)
preds = fc.predicted_mean

# -----------------------
# Evaluate
# -----------------------
mae  = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
mape = mape_excl_zero(y_test.values, preds.values)

print("\n===== ARIMAX (SAFE exogenous only) =====")
print(f"MAE:           {mae:.2f}")
print(f"RMSE:          {rmse:.2f}")
print(f"MAPE%(excl0):  {mape:.2f}")

# -----------------------
# Plot
# -----------------------
plt.figure(figsize=(12,5))
plt.plot(y_test.index, y_test.values, label="Actual", color="black", linewidth=2)
plt.plot(y_test.index, preds.values, label="ARIMAX (safe exog) Forecast", color="tab:blue", linestyle="--")
plt.title("ARIMAX (safe-exog) Forecast vs Actual (last 30 days)")
plt.xlabel("Date")
plt.ylabel("Transaction Amount")
plt.legend()
plt.tight_layout()

out_file = os.path.join(OUT_DIR, "arimax_exog_safe_forecast.png")
plt.savefig(out_file, dpi=150)
print(f"✔ Saved ARIMAX (safe exog) plot to {out_file}")
