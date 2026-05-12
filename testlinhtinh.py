import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

# ===================== LOAD DATA =====================
df = pd.read_csv("filegopchoml_fix.csv")

features = ["ROA", "DE", "BV", "PB"]
target = "EPS"

df = df.dropna(subset=features + [target, "industry"]).reset_index(drop=True)

print("Số mã hợp lệ:", len(df))

# ===================== CONTAINER KẾT QUẢ =====================
df["Score_raw"] = np.nan

# ===================== TRAIN RF THEO TỪNG NGÀNH =====================
for industry, df_ind in df.groupby("industry"):

    # Bỏ ngành quá ít mẫu
    if len(df_ind) < 10:
        print(f"Bỏ ngành {industry} vì chỉ có {len(df_ind)} mẫu")
        continue

    X = df_ind[features]
    y = df_ind[target]

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestRegressor(
            n_estimators=300,
            max_depth=6,
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X, y)

    # EPS ước lượng nội ngành
    df.loc[df_ind.index, "Score_raw"] = model.predict(X)

# ===================== LOẠI NGÀNH KHÔNG TRAIN ĐƯỢC =====================
df = df.dropna(subset=["Score_raw"]).reset_index(drop=True)

print("Số mã sau khi loại ngành ít mẫu:", len(df))

# ===================== CHUẨN HÓA ĐIỂM THEO NGÀNH =====================
def minmax_safe(x):
    if x.max() == x.min():
        return pd.Series([0.5] * len(x), index=x.index)
    return (x - x.min()) / (x.max() - x.min())

df["Score_industry"] = (
    df.groupby("industry")["Score_raw"]
      .transform(minmax_safe)
)

# ===================== XẾP HẠNG THEO NGÀNH =====================
df = df.sort_values(
    ["industry", "Score_industry"],
    ascending=[True, False]
).reset_index(drop=True)

df["Rank_in_Industry"] = (
    df.groupby("industry")["Score_industry"]
      .rank(method="first", ascending=False)
      .astype(int)
)

# ===================== RENAME CỘT MARKET CAP =====================
if "MarketCap_BnVND" in df.columns:
    df = df.rename(columns={
        "MarketCap_BnVND": "Market_Cap"
    })
# ===================== ĐỔI ĐƠN VỊ BV (tỷ -> đồng) =====================
if "BV" in df.columns:
    df["BV"] = df["BV"] * 1_000_000_000

# ===================== EXPORT =====================
cols = [
    "ticker",
    "industry",
    "Rank_in_Industry",
    "Score_industry",
    "ROA", "DE", "BV", "PB", "EPS"
]

# Nếu có Market_Cap thì thêm vào
if "Market_Cap" in df.columns:
    cols.append("Market_Cap")

df[cols].to_csv(
    "ket_qua_ranking_co_phieu_ml_industry_rf.csv",
    index=False,
    encoding="utf-8-sig"
)

print("✅ Đã lưu: ket_qua_ranking_co_phieu_ml_industry_rf.csv")