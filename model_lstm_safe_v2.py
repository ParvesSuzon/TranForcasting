# model_lstm_safe_v2.py  (Python 3.11, TF 2.15.x + Keras 2.15.x)

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # avoid backend issues on Windows/PyCharm
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout, Input
from keras.callbacks import EarlyStopping, ReduceLROnPlateau

# -----------------------------
# Config
# -----------------------------
DATA_PATH = r"D:\DevProjects\Thesis\TranForcasting\Dataset\processed\daily_features.csv"
OUT_PNG  = r"D:\DevProjects\Thesis\TranForcasting\Dataset\processed\lstm_safe_v2_forecast.png"
OUT_CSV  = r"D:\DevProjects\Thesis\TranForcasting\Dataset\processed\lstm_safe_v2_predictions.csv"

TARGET = "total_amt"
SAFE_EXOG = [
    "dow_sin","dow_cos","is_weekend","month",
    "is_month_start","is_month_end","holiday_flag","payday_flag",
    # Optional safe historical features (uncomment if present in CSV)
    "y_lag_1","y_lag_7","roll_mean_7","roll_std_7"
]
SEQ_LEN = 30       # try 14 or 56 later
TEST_LEN = 30

# -----------------------------
# Load
# -----------------------------
df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

# keep only existing columns
cols = [TARGET] + [c for c in SAFE_EXOG if c in df.columns]
missing = [c for c in [TARGET] if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

X_raw = df[[c for c in cols if c != TARGET]].copy()
y_raw = df[[TARGET]].copy()

# -----------------------------
# Separate scalers (target vs exog)
# -----------------------------
y_scaler = MinMaxScaler()
X_scaler = MinMaxScaler()

y_scaled = y_scaler.fit_transform(y_raw)
X_scaled = X_scaler.fit_transform(X_raw)

scaled_df = pd.DataFrame(
    np.concatenate([y_scaled, X_scaled], axis=1),
    columns=[TARGET] + list(X_raw.columns),
    index=df.index
)

# -----------------------------
# Sequences
# -----------------------------
def make_sequences(frame, seq_len, target):
    X, y = [], []
    feats = frame.columns.tolist()
    n_feat = len(feats)
    for i in range(len(frame) - seq_len):
        X.append(frame.iloc[i:i+seq_len].values)           # [seq_len, n_feat]
        y.append(frame.iloc[i+seq_len][target])            # next-step target (scaled)
    return np.array(X), np.array(y)

X_all, y_all = make_sequences(scaled_df[[TARGET]+list(X_raw.columns)], SEQ_LEN, TARGET)

# Split
X_train, X_test = X_all[:-TEST_LEN], X_all[-TEST_LEN:]
y_train, y_test = y_all[:-TEST_LEN], y_all[-TEST_LEN:]

# -----------------------------
# Model
# -----------------------------
model = Sequential([
    Input(shape=(SEQ_LEN, X_all.shape[-1])),
    LSTM(64, return_sequences=True),
    Dropout(0.10),
    LSTM(32, return_sequences=False),
    Dense(16, activation="relu"),
    Dense(1)
])
model.compile(optimizer="adam", loss="mse")

callbacks = [
    EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=1),
]

history = model.fit(
    X_train, y_train,
    epochs=200,
    batch_size=32,
    validation_split=0.1,
    verbose=1,
    callbacks=callbacks
)

# -----------------------------
# Predict + inverse scale
# -----------------------------
y_pred_scaled = model.predict(X_test).reshape(-1, 1)
y_true = y_scaler.inverse_transform(y_test.reshape(-1,1)).ravel()
y_pred = y_scaler.inverse_transform(y_pred_scaled).ravel()

# -----------------------------
# Metrics
# -----------------------------
mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100

print("\n===== LSTM SAFE v2 (last 30 days) =====")
print(f"MAE:           {mae:,.2f}")
print(f"RMSE:          {rmse:,.2f}")
print(f"MAPE%(excl0):  {mape:,.2f}")

# -----------------------------
# Save plot + CSV
# -----------------------------
dates = df["date"].iloc[-TEST_LEN:].values

plt.figure(figsize=(12,6))
plt.plot(dates, y_true, label="Actual", marker="o")
plt.plot(dates, y_pred, label="LSTM (safe v2)", marker="x")
plt.title(f"LSTM (safe v2, seq={SEQ_LEN}) vs Actual — last {TEST_LEN} days")
plt.xlabel("Date"); plt.ylabel("Total Amount"); plt.grid(True); plt.legend()
plt.tight_layout(); plt.savefig(OUT_PNG, dpi=150, bbox_inches="tight"); plt.close()
print(f"✔ Saved plot: {OUT_PNG}")

out = pd.DataFrame({"date": df["date"].iloc[-TEST_LEN:], "actual": y_true, "lstm_pred": y_pred})
out.to_csv(OUT_CSV, index=False)
print(f"✔ Saved predictions CSV: {OUT_CSV}")
