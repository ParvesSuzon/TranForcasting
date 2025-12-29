# -*- coding: utf-8 -*-
"""
HYBRID (STD): Prophet + LSTM residuals with standardized % errors
- Safe exog only (added as extra regressors)
- Residual LSTM(32), lookback=14, MAE loss
- Also evaluates linear stack with alpha=0.25
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from prophet import Prophet
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

import tensorflow as tf
from keras import Input, Model
from keras.layers import LSTM, Dropout, Dense

# --------------------
# Config
# --------------------
DATA_PATH = r"D:\DevProjects\Thesis\TranForcasting\Dataset\processed\daily_features.csv"
OUT_DIR   = r"D:\DevProjects\Thesis\TranForcasting\Dataset\processed"
PLOT_PATH = os.path.join(OUT_DIR, "hybrid_prophet_lstm_std_forecast.png")
CSV_PATH  = os.path.join(OUT_DIR, "hybrid_prophet_lstm_std_predictions.csv")

TARGET_COL = "total_amt"
SAFE_EXOG  = ["dow_sin","dow_cos","is_weekend","month","is_month_start","is_month_end","holiday_flag","payday_flag"]
TEST_HORIZON = 30
LOOKBACK = 14
ALPHA_STACK = 0.25

# --------------------
# Utils
# --------------------
def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def rmse(y, yhat):
    return float(np.sqrt(mean_squared_error(y, yhat)))

def mape_excl0(y, yhat):
    y = np.asarray(y).astype(float)
    yhat = np.asarray(yhat).astype(float)
    mask = y != 0
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((yhat[mask] - y[mask]) / y[mask])) * 100)

def make_sequences(X, y, lookback):
    X_seq, y_seq = [], []
    for i in range(lookback, len(X)):
        X_seq.append(X[i-lookback:i])
        y_seq.append(y[i])
    return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.float32)

def build_residual_model(n_feats, lookback):
    inp = Input(shape=(lookback, n_feats))
    x = LSTM(32, return_sequences=False)(inp)
    x = Dropout(0.2)(x)
    out = Dense(1)(x)
    m = Model(inp, out)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mae")
    return m

# --------------------
# Load + prep
# --------------------
df = pd.read_csv(DATA_PATH, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
assert TARGET_COL in df.columns, f"{TARGET_COL} not found in {DATA_PATH}"

use_cols = ["date", TARGET_COL] + [c for c in SAFE_EXOG if c in df.columns]
df = df[use_cols].copy()

train_df = df.iloc[:-TEST_HORIZON].copy()
test_df  = df.iloc[-TEST_HORIZON:].copy()

y_train = train_df[TARGET_COL].astype(float)
y_test  = test_df[TARGET_COL].astype(float)

# Prophet wants ds/y
p_train = pd.DataFrame({"ds": train_df["date"], "y": y_train})
for c in SAFE_EXOG:
    p_train[c] = train_df[c].astype(float)

p_test = pd.DataFrame({"ds": test_df["date"]})
for c in SAFE_EXOG:
    p_test[c] = test_df[c].astype(float)

# --------------------
# Train Prophet backbone (add safe regressors)
# --------------------
m = Prophet(
    yearly_seasonality=False,
    weekly_seasonality=True,
    daily_seasonality=False,
    seasonality_mode="additive"
)
for c in SAFE_EXOG:
    m.add_regressor(c)

m.fit(p_train)

# fitted values on train
f_train = m.predict(p_train)
backbone_fitted = pd.Series(f_train["yhat"].values, index=train_df.index).astype(float)

# forecast on test
f_test = m.predict(p_test)
fc_backbone = pd.Series(f_test["yhat"].values, index=test_df.index).astype(float)

# --------------------
# Residual target: standardized % error
# --------------------
eps = 1e-8
resid_train_pct = ((y_train - backbone_fitted) / (np.abs(y_train) + eps)).astype(float)
mu_res = resid_train_pct.mean()
std_res = resid_train_pct.std(ddof=0)
if std_res == 0 or np.isnan(std_res):
    std_res = 1.0
resid_train_std = (resid_train_pct - mu_res) / std_res

# --------------------
# Residual features: safe exog + backbone level + slope
# --------------------
backbone_train = backbone_fitted.rename("backbone")
backbone_test  = fc_backbone.rename("backbone")

backbone_delta_train = backbone_train.diff().fillna(0.0).rename("backbone_delta")
backbone_delta_test  = backbone_test.diff().fillna(0.0).rename("backbone_delta")

Xr_train = pd.concat([train_df[SAFE_EXOG].astype(float), backbone_train, backbone_delta_train], axis=1)
Xr_test  = pd.concat([test_df[SAFE_EXOG].astype(float),  backbone_test,  backbone_delta_test],  axis=1)

scaler = StandardScaler()
Xr_train_sc = scaler.fit_transform(Xr_train.values)
Xr_test_sc  = scaler.transform(Xr_test.values)

X_seq, y_seq = make_sequences(Xr_train_sc, resid_train_std.values, LOOKBACK)
val_frac = 0.15
n_val = max(1, int(len(X_seq) * val_frac))
X_tr, X_val = X_seq[:-n_val], X_seq[-n_val:]
y_tr, y_val = y_seq[:-n_val], y_seq[-n_val:]

# --------------------
# Train residual LSTM
# --------------------
tf.random.set_seed(123)
n_feats = X_tr.shape[2]
res_model = build_residual_model(n_feats, LOOKBACK)

callbacks = [
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=8, restore_best_weights=True
    )
]

history = res_model.fit(
    X_tr, y_tr,
    validation_data=(X_val, y_val),
    epochs=60, batch_size=32, verbose=2,
    callbacks=callbacks
)

# --------------------
# Predict residuals on TEST
# --------------------
Xr_all_sc = np.vstack([Xr_train_sc, Xr_test_sc])
start = Xr_train_sc.shape[0]

X_test_seq = []
for i in range(TEST_HORIZON):
    idx = start + i
    window = Xr_all_sc[idx-LOOKBACK:idx]
    if window.shape[0] < LOOKBACK:
        pad_rows = LOOKBACK - window.shape[0]
        pad = np.repeat(Xr_all_sc[[0], :], pad_rows, axis=0)
        window = np.vstack([pad, window])
    X_test_seq.append(window)

X_test_seq = np.array(X_test_seq, dtype=np.float32)
resid_hat_std = res_model.predict(X_test_seq, verbose=0).reshape(-1)

pct_hat = resid_hat_std * std_res + mu_res
resid_hat = pct_hat * (np.abs(y_test.values) + eps)
hybrid_pred = fc_backbone.values + resid_hat

stack_pred = (1.0 - ALPHA_STACK) * fc_backbone.values + ALPHA_STACK * hybrid_pred

# --------------------
# Metrics
# --------------------
mae_back  = mean_absolute_error(y_test.values, fc_backbone.values)
rmse_back = rmse(y_test.values, fc_backbone.values)
mape_back = mape_excl0(y_test.values, fc_backbone.values)

mae_hyb  = mean_absolute_error(y_test.values, hybrid_pred)
rmse_hyb = rmse(y_test.values, hybrid_pred)
mape_hyb = mape_excl0(y_test.values, hybrid_pred)

mae_stack  = mean_absolute_error(y_test.values, stack_pred)
rmse_stack = rmse(y_test.values, stack_pred)
mape_stack = mape_excl0(y_test.values, stack_pred)

print("\n===== HYBRID (STD): Prophet + LSTM — last 30 days =====")
print(f"Backbone (Prophet)     MAE: {mae_back:12,.2f}  RMSE: {rmse_back:12,.2f}  MAPE%: {mape_back:6.2f}")
print(f"Hybrid (Prophet+LSTM)  MAE: {mae_hyb:12,.2f}  RMSE: {rmse_hyb:12,.2f}  MAPE%: {mape_hyb:6.2f}")
print(f"Stacked (α={ALPHA_STACK:.2f})     MAE: {mae_stack:12,.2f}  RMSE: {rmse_stack:12,.2f}  MAPE%: {mape_stack:6.2f}")

# --------------------
# Save
# --------------------
ensure_dir(OUT_DIR)
out = pd.DataFrame({
    "date": test_df["date"].values,
    "actual": y_test.values,
    "backbone": fc_backbone.values,
    "hybrid": hybrid_pred,
    f"stack_alpha_{ALPHA_STACK:.2f}": stack_pred
})
out.to_csv(CSV_PATH, index=False)

plt.figure(figsize=(12,5))
plt.plot(df["date"].iloc[-120:], df[TARGET_COL].iloc[-120:], label="Actual", linewidth=2)
plt.plot(test_df["date"], fc_backbone.values, label="Backbone (Prophet)")
plt.plot(test_df["date"], hybrid_pred, label="Hybrid (Prophet+LSTM)")
plt.plot(test_df["date"], stack_pred, label=f"Stacked α={ALPHA_STACK:.2f}")
plt.title("Hybrid: Prophet + LSTM residuals (last window)")
plt.xlabel("Date"); plt.ylabel("Amount")
plt.legend(); plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=150)
plt.close()

print(f"✔ Saved predictions: {CSV_PATH}")
print(f"✔ Saved plot: {PLOT_PATH}")
