# -*- coding: utf-8 -*-
"""
Hybrid: Prophet + LSTM (residual learning, safe exogs, robust RMSE helper)
- Target auto-detection: tries 'total_amt', 'amount', 'amt', 'y'
- Safe exogs used only if present (ignored otherwise)
- Validation split + test = last 30 days
- Outputs CSV and PNG to Dataset/processed
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import timedelta

# Prophet
from prophet import Prophet

# Sklearn utils
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Keras / TF
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# -----------------------------
# Robust RMSE helper
# -----------------------------
def rmse_score(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def mape_excl_zero(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    mask = y_true != 0
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)

# -----------------------------
# Config
# -----------------------------
DATA_PATH = r"D:\DevProjects\Thesis\TranForcasting\Dataset\processed\daily_features.csv"
OUTPUT_DIR = r"D:\DevProjects\Thesis\TranForcasting\Dataset\processed"
os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET_CANDIDATES = ["total_amt", "amount", "amt", "y"]
SAFE_EXOG = [
    "dow_sin", "dow_cos", "is_weekend", "month",
    "is_month_start", "is_month_end",
    "holiday_flag", "payday_flag"
]

VAL_DAYS = 60
TEST_DAYS = 30
LOOKBACK = 28
BATCH_SIZE = 32
EPOCHS = 120
PATIENCE_ES = 12

# -----------------------------
# Load data
# -----------------------------
df = pd.read_csv(DATA_PATH, parse_dates=["date"])
if "date" not in df.columns:
    raise ValueError("Column 'date' not found.")

df = df.sort_values("date").reset_index(drop=True)

# find target
def find_target_col(frame, candidates):
    for c in candidates:
        if c in frame.columns:
            return c
    raise ValueError(f"None of target candidates {candidates} found.")

target_col = find_target_col(df, TARGET_CANDIDATES)
y = df[target_col].astype(float)

# filter safe exogs
safe_exogs_present = [c for c in SAFE_EXOG if c in df.columns]
print(f"[Diagnostics] Target: {target_col}")
print(f"[Diagnostics] Safe exogs used: {safe_exogs_present}")

# -----------------------------
# Prophet fit
# -----------------------------
prophet_df = df[["date", target_col] + safe_exogs_present].copy()
prophet_df = prophet_df.rename(columns={"date": "ds", target_col: "y"})

m = Prophet(
    yearly_seasonality=False,
    weekly_seasonality=True,
    daily_seasonality=False,
    seasonality_mode="additive"
)

for reg in safe_exogs_present:
    m.add_regressor(reg)

m.fit(prophet_df)

# in-sample forecast
forecast = m.predict(prophet_df)
yhat = forecast["yhat"].values

# residuals
residual = (y.values - yhat).astype(float)

# -----------------------------
# Train/Val/Test split
# -----------------------------
if len(df) < (VAL_DAYS + TEST_DAYS + LOOKBACK + 5):
    raise ValueError("Not enough history.")

test_start_idx = len(df) - TEST_DAYS
val_start_idx = test_start_idx - VAL_DAYS

# -----------------------------
# Build LSTM residual sequences
# -----------------------------
def build_residual_sequences(resid_array, lookback, start_index, end_index):
    X_list, y_list, idx_list = [], [], []
    for i in range(max(lookback, start_index), end_index):
        X_list.append(resid_array[i - lookback:i].reshape(-1, 1))
        y_list.append(resid_array[i])
        idx_list.append(i)
    if not X_list:
        return np.empty((0, lookback, 1)), np.empty((0,)), []
    return np.stack(X_list), np.asarray(y_list), idx_list

# scaling train residuals only
train_end_idx = val_start_idx
scaler = StandardScaler()
resid_train = residual[:train_end_idx].reshape(-1, 1)
scaler.fit(resid_train)

resid_std = scaler.transform(residual.reshape(-1, 1)).ravel()

X_train, y_train, idx_train = build_residual_sequences(resid_std, LOOKBACK, LOOKBACK, val_start_idx)
X_val, y_val, idx_val = build_residual_sequences(resid_std, LOOKBACK, val_start_idx, test_start_idx)
X_test, y_test, idx_test = build_residual_sequences(resid_std, LOOKBACK, test_start_idx, len(df))

print(f"[Diagnostics] X_train: {X_train.shape}, X_val: {X_val.shape}, X_test: {X_test.shape}")

# -----------------------------
# LSTM model
# -----------------------------
tf.keras.utils.set_random_seed(42)

model = Sequential([
    Input(shape=(LOOKBACK, 1)),
    LSTM(64, return_sequences=True),
    Dropout(0.2),
    LSTM(32),
    Dropout(0.2),
    Dense(1)
])

model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")

callbacks = [
    EarlyStopping(monitor="val_loss", patience=PATIENCE_ES, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=1)
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val) if len(X_val) else None,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=2,
    callbacks=callbacks
)

# -----------------------------
# Predict residuals
# -----------------------------
def predict_residuals(model, X, scaler):
    if X.shape[0] == 0:
        return np.array([])
    pred_std = model.predict(X, verbose=0).ravel()
    return pred_std * scaler.scale_[0] + scaler.mean_[0]

res_pred_val = predict_residuals(model, X_val, scaler)
res_pred_test = predict_residuals(model, X_test, scaler)

# align Prophet baseline
yhat_val = yhat[idx_val] if len(idx_val) else np.array([])
yhat_test = yhat[idx_test] if len(idx_test) else np.array([])

y_val_true = y.values[idx_val] if len(idx_val) else np.array([])
y_test_true = y.values[idx_test] if len(idx_test) else np.array([])

# Hybrid prediction
hyb_val = yhat_val + res_pred_val
hyb_test = yhat_test + res_pred_test

# -----------------------------
# Evaluation
# -----------------------------
def print_block(name, yt, yp):
    if len(yt) == 0:
        print(f"{name}: no data")
        return None
    mae = mean_absolute_error(yt, yp)
    rmse = rmse_score(yt, yp)
    mape = mape_excl_zero(yt, yp)
    print(f"{name}  MAE:{mae:10,.2f}  RMSE:{rmse:10,.2f}  MAPE%:{mape:6.2f}")
    return mae, rmse, mape

print("\n===== HYBRID (Prophet + LSTM residual) — VALIDATION =====")
print_block("Prophet (val)", y_val_true, yhat_val)
print_block("Hybrid  (val)", y_val_true, hyb_val)

print("\n===== HYBRID (Prophet + LSTM residual) — TEST =====")
mae_p, rmse_p, mape_p = print_block("Prophet (test)", y_test_true, yhat_test)
mae_h, rmse_h, mape_h = print_block("Hybrid  (test)", y_test_true, hyb_test)

# -----------------------------
# Save CSV (NO blended column)
# -----------------------------
out_csv = os.path.join(OUTPUT_DIR, "hybrid_prophet_lstm_fixed_predictions.csv")
out_df = pd.DataFrame({
    "date": df["date"].iloc[idx_test].dt.strftime("%Y-%m-%d"),
    "y_true": y_test_true,
    "prophet": yhat_test,
    "hybrid": hyb_test
})
out_df.to_csv(out_csv, index=False)

# -----------------------------
# Plot (ONLY 3 lines: Actual, Prophet, Hybrid)
# -----------------------------
plt.figure(figsize=(12, 6))
plt.plot(df["date"].iloc[idx_test], y_test_true, label="Actual", linewidth=2)
plt.plot(df["date"].iloc[idx_test], yhat_test, label="Prophet", linestyle="--")
plt.plot(df["date"].iloc[idx_test], hyb_test, label="Hybrid (Prophet+LSTM)", linewidth=2)

plt.title("Hybrid Prophet+LSTM — last 30 days")
plt.legend()
plt.tight_layout()

out_png = os.path.join(OUTPUT_DIR, "1hybrid_prophet_lstm_fixed_forecast.png")
plt.savefig(out_png, dpi=150)
plt.close()

# -----------------------------
# Final summary
# -----------------------------
print("\n===== HYBRID (Prophet + LSTM) — TEST RESULTS =====")
print(f"Prophet   MAE:{mae_p:10,.2f}  RMSE:{rmse_p:10,.2f}  MAPE%:{mape_p:6.2f}")
print(f"Hybrid    MAE:{mae_h:10,.2f}  RMSE:{rmse_h:10,.2f}  MAPE%:{mape_h:6.2f}")

print(f"\n✔ Saved predictions: {out_csv}")
print(f"✔ Saved plot:        {out_png}")
