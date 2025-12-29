# model_hybrid_sarima_lstm_std.py
# Hybrid: SARIMA backbone + LSTM-on-residuals with residual standardization + backbone level as a feature

import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX
warnings.filterwarnings("ignore")

import tensorflow as tf
from keras import Input, Model
from keras.layers import LSTM, Dense, Dropout
from keras.callbacks import EarlyStopping, ReduceLROnPlateau

# -------------------
# Paths & constants
# -------------------
DATA_DIR = r"D:\DevProjects\Thesis\TranForcasting\Dataset\processed"
DATA_PATH = os.path.join(DATA_DIR, "daily_features.csv")
OUT_CSV  = os.path.join(DATA_DIR, "hybrid_sarima_lstm_std_predictions.csv")
OUT_PNG  = os.path.join(DATA_DIR, "hybrid_sarima_lstm_std_forecast.png")

TARGET = "total_amt"
TEST_H = 30
SEASONAL_PERIOD = 7
SARIMA_ORDER  = (1,0,1)
SARIMA_SORDER = (0,1,1,SEASONAL_PERIOD)

LOOKBACK = 28
EPOCHS = 200
BATCH  = 16
VAL_SPLIT = 0.15
SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

SAFE_EXOG = [
    "dow_sin","dow_cos","is_weekend","month",
    "is_month_start","is_month_end","holiday_flag","payday_flag"
]
Y_LAG_ROLL = ["y_lag_1","y_lag_7","y_lag_14","roll_mean_7","roll_std_7","roll_mean_14","roll_std_14"]
OPTIONAL_SAFE = ["wavg_city_pop","merchant_hhi"]

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def make_sequences(resid_series, exog_df, lookback):
    """
    Build (X_seq, y) for residual modeling.
    X_seq: (n_samples, lookback, n_features) where first channel is residual history,
           followed by tiled exog values at time t (including backbone_fc).
    y: residual at time t (standardized if resid_series is standardized).
    """
    res = resid_series.values.astype(np.float32)
    ex  = exog_df.values.astype(np.float32)
    X_list, y_list = [], []
    for t in range(lookback, len(res)):
        win_res = res[t-lookback:t].reshape(-1, 1)   # (lookback,1)
        ex_now  = ex[t]                               # (n_ex,)
        ex_tiled = np.tile(ex_now, (lookback, 1))     # (lookback,n_ex)
        X_list.append(np.concatenate([win_res, ex_tiled], axis=1))
        y_list.append(res[t])
    return np.stack(X_list, axis=0), np.array(y_list, dtype=np.float32)

# -------------------
# Load & prep
# -------------------
df = pd.read_csv(DATA_PATH, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
df = df.set_index("date")

if TARGET not in df.columns:
    raise ValueError(f"'{TARGET}' not found in {DATA_PATH}")

all_feats = SAFE_EXOG + Y_LAG_ROLL + OPTIONAL_SAFE
features = [c for c in all_feats if c in df.columns]
if not features:
    raise ValueError("No residual exogenous features found. Check the pipeline.")

df[features] = df[features].fillna(0.0)

y = df[TARGET].astype(float)
X_exog = df[features].copy()

# Split
y_train, y_test = y.iloc[:-TEST_H], y.iloc[-TEST_H:]
X_train, X_test = X_exog.iloc[:-TEST_H, :], X_exog.iloc[-TEST_H:, :]

# -------------------
# Backbone: SARIMA (no exog)
# -------------------
sar = SARIMAX(y_train, order=SARIMA_ORDER, seasonal_order=SARIMA_SORDER,
              enforce_stationarity=False, enforce_invertibility=False)
sar_fit = sar.fit(disp=False)

fitted_train = sar_fit.get_prediction(start=y_train.index[0], end=y_train.index[-1]).predicted_mean
fc_backbone  = sar_fit.forecast(steps=TEST_H)
fc_backbone.index = y_test.index

# Backbone level feature (train: fitted, test: forecast)
backbone_train = pd.Series(fitted_train.values, index=y_train.index, name="backbone_fc")
backbone_test  = pd.Series(fc_backbone.values,  index=y_test.index,  name="backbone_fc")

# Append backbone level to exog
X_train_aug = pd.concat([X_train.copy(), backbone_train], axis=1)
X_test_aug  = pd.concat([X_test.copy(),  backbone_test],  axis=1)

# -------------------
# Residuals and standardization
# -------------------
resid_train = (y_train - fitted_train).astype(float)
mu_res  = resid_train.mean()
std_res = resid_train.std(ddof=0) if resid_train.std(ddof=0) > 0 else 1.0

resid_train_std = (resid_train - mu_res) / std_res

# -------------------
# Scale exog (train only)
# -------------------
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(
    scaler.fit_transform(X_train_aug),
    index=X_train_aug.index, columns=X_train_aug.columns
)
X_test_scaled = pd.DataFrame(
    scaler.transform(X_test_aug),
    index=X_test_aug.index, columns=X_test_aug.columns
)

# Build sequences (standardized residuals!)
X_seq_train, y_res_train = make_sequences(resid_train_std, X_train_scaled, LOOKBACK)

# -------------------
# Residual LSTM (robust)
# -------------------
n_feats = X_seq_train.shape[2]
inp = Input(shape=(LOOKBACK, n_feats))
x = LSTM(64, return_sequences=True)(inp)
x = Dropout(0.2)(x)
x = LSTM(32)(x)
x = Dropout(0.2)(x)
out = Dense(1)(x)

res_model = Model(inp, out)
res_model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=tf.keras.losses.Huber())

callbacks = [
    EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, min_lr=1e-5, verbose=1)
]

res_model.fit(
    X_seq_train, y_res_train,
    epochs=EPOCHS,
    batch_size=BATCH,
    validation_split=VAL_SPLIT,
    callbacks=callbacks,
    verbose=2
)

# -------------------
# Iterative residual forecasting (standardized → de-standardize)
# -------------------
# Seed with last LOOKBACK standardized residuals from train
resid_train_std_values = resid_train_std.values.astype(np.float32)
if len(resid_train_std_values) < LOOKBACK:
    raise ValueError("Not enough history for LOOKBACK. Reduce LOOKBACK or extend training span.")

win_res_std = resid_train_std_values[-LOOKBACK:].copy()

hybrid_preds, resid_pred_list = [], []

for i, dt in enumerate(y_test.index):
    ex_now = X_test_scaled.loc[dt].values.astype(np.float32)
    ex_tiled = np.tile(ex_now, (LOOKBACK, 1))
    win_res = win_res_std.reshape(-1, 1)  # standardized residuals
    X_one = np.concatenate([win_res, ex_tiled], axis=1)[np.newaxis, ...]
    resid_hat_std = res_model.predict(X_one, verbose=0).ravel()[0]

    # de-standardize to original residual scale
    resid_hat = resid_hat_std * std_res + mu_res
    resid_pred_list.append(resid_hat)

    # Final hybrid
    hybrid_hat = float(fc_backbone.iloc[i]) + float(resid_hat)
    hybrid_preds.append(hybrid_hat)

    # roll window with predicted *standardized* residual
    win_res_std = np.roll(win_res_std, -1)
    win_res_std[-1] = resid_hat_std

hybrid_preds = np.array(hybrid_preds)

# -------------------
# Metrics & save
# -------------------
def mape(y_true, y_pred):
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100 if mask.any() else np.nan

mae_back = mean_absolute_error(y_test.values, fc_backbone.values)
rmse_back = rmse(y_test.values, fc_backbone.values)
mape_back = mape(y_test.values, fc_backbone.values)

mae_hyb = mean_absolute_error(y_test.values, hybrid_preds)
rmse_hyb = rmse(y_test.values, hybrid_preds)
mape_hyb = mape(y_test.values, hybrid_preds)

print("\n===== HYBRID (STD): SARIMA + LSTM — last 30 days =====")
print(f"Backbone (SARIMA)     MAE: {mae_back:12,.2f}  RMSE: {rmse_back:12,.2f}  MAPE%: {mape_back:6.2f}")
print(f"Hybrid (SARIMA+LSTM)  MAE: {mae_hyb:12,.2f}  RMSE: {rmse_hyb:12,.2f}  MAPE%: {mape_hyb:6.2f}")

out = pd.DataFrame({
    "date": y_test.index,
    "actual": y_test.values,
    "sarima_pred": fc_backbone.values,
    "resid_lstm_pred": resid_pred_list,
    "hybrid_pred": hybrid_preds
})
out.to_csv(OUT_CSV, index=False)
print(f"✔ Saved predictions: {OUT_CSV}")

plt.figure(figsize=(12,6))
plt.plot(y_test.index, y_test.values, label="Actual", linewidth=2)
plt.plot(y_test.index, fc_backbone.values, label="SARIMA forecast", linestyle="--")
plt.plot(y_test.index, hybrid_preds, label="Hybrid (SARIMA+LSTM std+backbone)", linewidth=2)
plt.title("Hybrid SARIMA + LSTM (std residuals + backbone feature) — Last 30 Days")
plt.xlabel("Date"); plt.ylabel("Total Amount")
plt.legend()
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=150)
print(f"✔ Saved plot: {OUT_PNG}")
