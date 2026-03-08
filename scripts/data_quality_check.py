import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"


def main():
    tx = pd.read_csv(DATA / "transactions.csv")
    dm = pd.read_csv(DATA / "dealer_map.csv")
    metrics = pd.read_csv(DATA / "dealer_metrics.csv")

    duplicate_names = int(dm["client_name"].duplicated().sum())
    null_sku = int(tx["sku"].isna().sum()) if "sku" in tx.columns else -1
    bad_dates = int(pd.to_datetime(tx["txn_date"], errors="coerce").isna().sum()) if "txn_date" in tx.columns else -1

    print("=== Data Quality Quick Check ===")
    print(f"Duplicate dealer names: {duplicate_names}")
    print(f"Transactions with null SKU: {null_sku}")
    print(f"Transactions with invalid txn_date: {bad_dates}")

    required_metric_cols = [
        "late_payment_count_90d",
        "credit_limit_utilization",
        "lost_quote_count_90d",
        "price_gap_pct",
        "visit_frequency_30d",
    ]
    missing = [c for c in required_metric_cols if c not in metrics.columns]
    print(f"Missing v2 metric columns: {missing if missing else 'None'}")


if __name__ == "__main__":
    main()
