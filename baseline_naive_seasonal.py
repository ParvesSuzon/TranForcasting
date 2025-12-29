import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
import os

# -----------------------
# Helpers
# -----------------------
def mape_excl_zero(y_true, y_pred):
    """Mean Absolute Percentage Error excluding zero targets"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0

def metrics(y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)   # manual RMSE
    mape = mape_excl_zero(y_true, y_pred)
    return {"MAE": mae, "RMSE": rmse, "MAPE%(excl0)": mape}

# -----------------------
# Load daily_features.csv
# -----------------------
DATA = r"D:\DevProjects\Thesis\TranForcasting\Dataset\processed\daily_features.csv"
OUT_DIR = r"D:\DevProjects\Thesis\TranForcasting\Dataset\processed"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(DATA, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

# Target variable
target = "total_amt"

# Split: train vs last 30 days as test
test_horizon = 30
train = df.iloc[:-test_horizon].copy()
test  = df.iloc[-test_horizon:].copy()

# -----------------------
# Baseline Forecasts
# -----------------------
naive_preds = test[target].shift(1).bfill()
seasonal_naive_preds = test[target].shift(7).bfill()

# -----------------------
# Evaluate
# -----------------------
results = pd.DataFrame({
    "Naive": metrics(test[target], naive_preds),
    "Seasonal-Naive(7)": metrics(test[target], seasonal_naive_preds)
}).T

print("\n================ BASELINE RESULTS (last 30 days) ================\n")
print(results.round(3))

# -----------------------
# Plot Actual vs Forecasts
# -----------------------
plt.figure(figsize=(12,6))
plt.plot(test["date"], test[target], label="Actual", color="black", linewidth=2)
plt.plot(test["date"], naive_preds, label="Naive", linestyle="--", color="red")
plt.plot(test["date"], seasonal_naive_preds, label="Seasonal-Naive(7)", linestyle="--", color="blue")

plt.title("Baseline Forecasts (last 30 days)")
plt.xlabel("Date")
plt.ylabel("Total Amount")
plt.legend()
plt.tight_layout()

# Save instead of show
out_file = os.path.join(OUT_DIR, "baseline_plot.png")
plt.savefig(out_file, dpi=150)
print(f"✔ Saved baseline plot to {out_file}")
