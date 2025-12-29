import os
import re
import numpy as np
import pandas as pd

# ==============================
# CONFIG
# ==============================
INPUT_FILE = r"D:\DevProjects\Thesis\TranForcasting\Dataset\transactions.csv"
OUTPUT_DIR = r"D:\DevProjects\Thesis\TranForcasting\Dataset\processed"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CITIES_TOPN = 5      # keep top-N cities then "other"
CATS_TOPN   = None   # keep all categories as-is (set to int to collapse rare into "other")

# ==============================
# HELPERS
# ==============================

def drop_unnamed(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[:, ~df.columns.str.startswith("Unnamed:")]

def clean_merchant(name: str) -> str:
    if not isinstance(name, str):
        return "unknown"
    return re.sub(r'^\s*fraud_', '', name).strip() or "unknown"

# ---- job title -> job family (buckets) ----
JOB_FAMILIES = {
    "finance_business": [
        "accountant","auditor","bank","finance","financial","economist","insurer","insurance",
        "broker","trader","actuary","advisor","consultant","analyst","business","marketing",
        "sales","purchasing","procurement","hr ","human resources","payroll","bookkeeper","controller"
    ],
    "medical": [
        "doctor","physician","nurse","surgeon","dentist","pathologist","psychologist","psychiatrist",
        "pharmacist","therapist","radiologist","midwife","paramedic","optician","ophthalmologist","dermatologist"
    ],
    "education": [
        "teacher","lecturer","professor","educator","instructor","tutor","headmaster","school","principal","dean"
    ],
    "legal": ["lawyer","attorney","barrister","solicitor","paralegal","judge","magistrate","prosecutor"],
    "it_tech": [
        "software","developer","programmer","engineer","it ","devops","sysadmin","data ","scientist",
        "ml ","ai ","cloud","network","security","qa ","tester","architect"
    ],
    "construction_engineering": [
        "civil","mechanical","electrical","electronics","plumber","carpenter","welder","builder",
        "construction","technician","surveyor","architect","mechanic"
    ],
    "service_retail": [
        "cashier","waiter","barista","chef","cook","receptionist","shop","store","retail","clerk",
        "hairdresser","beautician","driver","cleaner"
    ],
    "public_service": [
        "police","firefighter","civil servant","postman","postal","government","army","military","soldier","social worker"
    ],
    "creative_media": [
        "artist","designer","writer","journalist","photographer","musician","actor","actress","editor","producer","videographer"
    ],
}

def normalize_job(job: str) -> str:
    if not isinstance(job, str) or not job.strip():
        return "other_unknown"
    j = job.lower().replace("/", " ").replace(",", " ")
    for family, keywords in JOB_FAMILIES.items():
        if any(k in j for k in keywords):
            return family
    return "other_unknown"

def bucket_age(a):
    if pd.isna(a):
        return "unknown"
    a = float(a)
    if a < 18: return "below18"
    if a < 26: return "18_25"
    if a < 41: return "26_40"
    if a < 61: return "41_60"
    return "60_plus"

def pct_spend(df, key_col, prefix, topn=None):
    """
    % of daily spend by a categorical column -> wide table with columns prefix<value>
    """
    tmp = df.groupby(["date", key_col])["amt"].sum().reset_index()
    totals = df.groupby("date")["amt"].sum().reset_index(name="day_total")
    tmp = tmp.merge(totals, on="date", how="left")
    tmp["pct"] = np.where(tmp["day_total"] > 0, tmp["amt"] / tmp["day_total"], 0.0)

    wide = tmp.pivot(index="date", columns=key_col, values="pct").fillna(0)

    if topn:
        keep = wide.mean().sort_values(ascending=False).head(topn).index
        wide["other"] = wide.drop(columns=keep, errors="ignore").sum(axis=1)
        cols = list(keep) + (["other"] if "other" in wide.columns else [])
        wide = wide.reindex(columns=cols, fill_value=0)

    # clean names
    clean_cols = []
    for c in wide.columns:
        c2 = str(c).strip().lower().replace(" ", "_").replace("-", "_")
        c2 = re.sub(r"[^a-z0-9_]+", "_", c2)
        clean_cols.append(prefix + c2)
    wide.columns = clean_cols
    return wide.reset_index()

# ==============================
# LOAD & BASIC CLEAN
# ==============================
print(f"Using preferred file: {INPUT_FILE}")
df = pd.read_csv(INPUT_FILE, low_memory=False)
df = drop_unnamed(df)

# Parse timestamp -> date
df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"], errors="coerce")
df["date"] = pd.to_datetime(df["trans_date_trans_time"].dt.date)

# Required columns/defaults
for col, default in [("category","unknown"), ("gender","U"), ("city","unknown"),
                     ("state","unknown"), ("is_fraud",0), ("cc_num",-1)]:
    if col not in df.columns: df[col] = default
if "amt" not in df.columns:
    raise ValueError("Missing 'amt' column.")

# Merchant cleanup
df["merchant"] = df.get("merchant", "unknown").astype(str).apply(clean_merchant)

# Age & age_group from dob
df["dob"] = pd.to_datetime(df.get("dob", pd.NaT), errors="coerce")
df["age"] = ((df["date"] - df["dob"]).dt.days / 365.25).astype("float")
df["age_group"] = df["age"].apply(bucket_age)

# Job normalization
df["job_type"] = df.get("job", "other_unknown").astype(str).apply(normalize_job)

# Save cleaned transactions (PII/extra cols removed)
clean_cols = ["date","amt","merchant","category","gender","city","state",
              "is_fraud","cc_num","age","age_group","job_type"]
if "city_pop" in df.columns: clean_cols.append("city_pop")
clean_file = os.path.join(OUTPUT_DIR, "transactions_clean.csv")
df[clean_cols].to_csv(clean_file, index=False)
print(f"✔ Saved cleaned transactions: {clean_file}")

# ==============================
# DAILY AGGREGATION (TARGET + STRUCTURE)
# ==============================
daily = (df.groupby("date", as_index=False)
           .agg(total_amt=("amt","sum"),
                n_txn=("amt","size"),
                avg_txn_amt=("amt","mean"),
                median_txn_amt=("amt","median"),
                p90_txn_amt=("amt", lambda x: np.percentile(x, 90)),
                fraud_cnt=("is_fraud","sum")))

daily["pct_fraud"] = np.where(daily["n_txn"] > 0, daily["fraud_cnt"]/daily["n_txn"], 0.0)

# Unique cards + per-card intensities
unique_cards = df.groupby("date")["cc_num"].nunique().reset_index(name="unique_cards")
daily = daily.merge(unique_cards, on="date", how="left")
daily["avg_txn_per_card"] = np.where(daily["unique_cards"] > 0, daily["n_txn"]/daily["unique_cards"], 0.0)
daily["avg_amt_per_card"] = np.where(daily["unique_cards"] > 0, daily["total_amt"]/daily["unique_cards"], 0.0)

# Weighted avg city population (vectorized)
if "city_pop" in df.columns:
    tmp = df[["date","city_pop","amt"]].copy()
    tmp["amt_citypop"] = tmp["amt"] * tmp["city_pop"]
    agg = tmp.groupby("date", as_index=False).agg(
        total_amt_weight=("amt","sum"),
        weighted_citypop_sum=("amt_citypop","sum"),
    )
    agg["wavg_city_pop"] = np.where(
        agg["total_amt_weight"] > 0,
        agg["weighted_citypop_sum"] / agg["total_amt_weight"],
        np.nan
    )
    daily = daily.merge(agg[["date","wavg_city_pop"]], on="date", how="left")
else:
    daily["wavg_city_pop"] = 0.0

# ==============================
# CALENDAR FEATURES
# ==============================
daily["dow"] = daily["date"].dt.weekday
daily["is_weekend"] = daily["dow"].isin([5,6]).astype(int)
daily["month"] = daily["date"].dt.month
daily["is_month_start"] = daily["date"].dt.is_month_start.astype(int)
daily["is_month_end"]   = daily["date"].dt.is_month_end.astype(int)
daily["holiday_flag"]   = 0
daily["payday_flag"]    = daily["date"].dt.day.isin([1, 15]).astype(int)
daily["dow_sin"] = np.sin(2*np.pi*daily["dow"]/7.0)
daily["dow_cos"] = np.cos(2*np.pi*daily["dow"]/7.0)

# ==============================
# MIX FEATURES (CATEGORY / GENDER / JOB / AGE / CITY)
# ==============================
cat_pct    = pct_spend(df, "category",  "pct_category_",  topn=CATS_TOPN)
gender_pct = pct_spend(df, "gender",    "pct_gender_",    topn=None)
job_pct    = pct_spend(df, "job_type",  "pct_job_",       topn=None)  # normalized jobs
age_pct    = pct_spend(df, "age_group", "pct_age_",       topn=None)
city_pct   = pct_spend(df, "city",      "pct_city_",      topn=CITIES_TOPN)

for feat in [cat_pct, gender_pct, job_pct, age_pct, city_pct]:
    daily = daily.merge(feat, on="date", how="left")

# ==============================
# MERCHANT HHI (vectorized; no apply)
# ==============================
merch = df.groupby(["date","merchant"], as_index=False)["amt"].sum()
merch["date_total_amt"] = merch.groupby("date")["amt"].transform("sum")
merch["share_sq"] = (merch["amt"] / merch["date_total_amt"]) ** 2
hhi = merch.groupby("date", as_index=False)["share_sq"].sum().rename(columns={"share_sq":"merchant_hhi"})
daily = daily.merge(hhi, on="date", how="left")

# ==============================
# LAGS & ROLLING STATS
# ==============================
daily = daily.sort_values("date")
for L in (1, 7, 14):
    daily[f"y_lag_{L}"] = daily["total_amt"].shift(L)
for W in (7, 14):
    daily[f"roll_mean_{W}"] = daily["total_amt"].rolling(W, min_periods=W).mean()
    daily[f"roll_std_{W}"]  = daily["total_amt"].rolling(W, min_periods=W).std()

# Drop head rows with NaNs due to lags/rollings
daily = daily.dropna().reset_index(drop=True)

# ==============================
# SAVE DAILY FEATURES
# ==============================
daily_file = os.path.join(OUTPUT_DIR, "daily_features.csv")
daily.to_csv(daily_file, index=False)
print(f"✔ Saved daily features: {daily_file}")
print(f"Rows: {len(daily)} | Columns: {daily.shape[1]}")
