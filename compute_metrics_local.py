import pandas as pd

tx = pd.read_csv("transactions.csv")
dl = pd.read_csv("dealers.csv")

tx["txn_date"] = pd.to_datetime(tx["txn_date"])
ref_date = tx["txn_date"].max() + pd.Timedelta(days=1)

# RFM (90d)
last_txn = tx.groupby("dealer_id")["txn_date"].max()
recency_days = (ref_date - last_txn).dt.days

cut_90 = ref_date - pd.Timedelta(days=90)
tx_90 = tx[tx["txn_date"] >= cut_90]
frequency_90d = tx_90.groupby("dealer_id")["txn_id"].nunique()
monetary_90d = tx_90.groupby("dealer_id")["amount"].sum()

# Health: last 60 vs prev 90 (61-150)
cut_60 = ref_date - pd.Timedelta(days=60)
cut_150 = ref_date - pd.Timedelta(days=150)

spend_last_60 = tx[tx["txn_date"] >= cut_60].groupby("dealer_id")["amount"].sum()
spend_prev_90 = tx[(tx["txn_date"] >= cut_150) & (tx["txn_date"] < cut_60)].groupby("dealer_id")["amount"].sum()

prev_60_equiv = (spend_prev_90 / 90.0) * 60.0
drop_pct = (prev_60_equiv - spend_last_60) / prev_60_equiv
drop_pct = drop_pct.replace([float("inf"), -float("inf")], pd.NA)

def health_label(r, d):
    if pd.isna(d):
        return "Green" if r <= 45 else "Red"
    if r > 45 or d >= 0.35:
        return "Red"
    if d >= 0.15:
        return "Amber"
    return "Green"

# Tier: simple demo rule
m = monetary_90d.fillna(0)
q80 = m.quantile(0.8)

def tier_label(r, m90):
    if m90 >= q80 and r < 30:
        return "Strategic"
    if r < 30 and m90 < q80:
        return "Growth"
    return "Core"

df = pd.DataFrame({"dealer_id": dl["dealer_id"].unique()})
df["recency_days"] = df["dealer_id"].map(recency_days).fillna(999).astype(int)
df["frequency_90d"] = df["dealer_id"].map(frequency_90d).fillna(0).astype(int)
df["monetary_90d"] = df["dealer_id"].map(monetary_90d).fillna(0.0).round(2)
df["drop_pct"] = df["dealer_id"].map(drop_pct).round(4)
df["health"] = [health_label(r, d) for r, d in zip(df["recency_days"], df["drop_pct"])]
df["tier"] = [tier_label(r, m90) for r, m90 in zip(df["recency_days"], df["monetary_90d"])]
df["last_purchase_date"] = df["dealer_id"].map(last_txn).dt.date.astype(str)
df["ref_date"] = str(ref_date.date())

df.to_csv("dealer_metrics.csv", index=False)
print("✅ Saved dealer_metrics.csv | rows =", len(df))