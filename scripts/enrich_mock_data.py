import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"


def _write(df: pd.DataFrame, path: Path):
    df.to_csv(path, index=False)


def main():
    rng = np.random.default_rng(20260307)

    tx_path = DATA / "transactions.csv"
    eng_path = DATA / "engagements.csv"
    tasks_path = DATA / "engagement_tasks.csv"
    metrics_path = DATA / "dealer_metrics.csv"

    tx = pd.read_csv(tx_path)
    eng = pd.read_csv(eng_path)
    tasks = pd.read_csv(tasks_path)
    metrics = pd.read_csv(metrics_path)

    # Transaction enrichment
    if "discount_pct" not in tx.columns:
        tx["discount_pct"] = rng.uniform(0.00, 0.14, len(tx)).round(4)
    if "gross_margin_pct" not in tx.columns:
        base_margin = tx["sku"].astype(str).str[:3].map({
            "CEM": 0.14,
            "STL": 0.09,
            "WIR": 0.16,
            "SAN": 0.18,
            "TIL": 0.2,
            "PAI": 0.22,
        }).fillna(0.15)
        noise = rng.uniform(-0.03, 0.03, len(tx))
        tx["gross_margin_pct"] = (base_margin + noise).clip(0.05, 0.35).round(4)
    if "cost_amount" not in tx.columns:
        tx["cost_amount"] = (tx["amount"] * (1 - tx["gross_margin_pct"]))
    if "profit_amount" not in tx.columns:
        tx["profit_amount"] = (tx["amount"] - tx["cost_amount"])
    if "project_type" not in tx.columns:
        tx["project_type"] = rng.choice(
            ["Residential", "Commercial", "Infrastructure", "Renovation"],
            len(tx),
            p=[0.42, 0.31, 0.17, 0.10],
        )
    if "holiday_period" not in tx.columns:
        tx_dates = pd.to_datetime(tx["txn_date"], errors="coerce")
        tx["holiday_period"] = tx_dates.dt.month.isin([1, 2, 12]).astype(int)

    # Engagement enrichment
    if "response_time_hours" not in eng.columns:
        eng["response_time_hours"] = rng.integers(1, 72, len(eng))
    if "sentiment_score" not in eng.columns:
        mapping = {
            "positive": 0.75,
            "neutral": 0.0,
            "needs follow-up": -0.45,
            "negative": -0.8,
        }
        base = eng["outcome"].astype(str).str.lower().map(mapping).fillna(0.0)
        eng["sentiment_score"] = (base + rng.normal(0, 0.12, len(eng))).clip(-1, 1).round(3)
    if "campaign_name" not in eng.columns:
        eng["campaign_name"] = rng.choice(
            ["Monthly Promo", "VIP Nurture", "Project Push", "Loyalty Follow-up"],
            len(eng),
        )
    if "promo_redeemed" not in eng.columns:
        eng["promo_redeemed"] = rng.choice([0, 1], len(eng), p=[0.72, 0.28])

    # Task enrichment
    if "priority" not in tasks.columns:
        tasks["priority"] = rng.choice(["Low", "Medium", "High"], len(tasks), p=[0.28, 0.5, 0.22])
    if "owner" not in tasks.columns:
        tasks["owner"] = rng.choice(["KAM-A", "KAM-B", "KAM-C", "KAM-D"], len(tasks))
    if "sla_days" not in tasks.columns:
        tasks["sla_days"] = rng.integers(3, 21, len(tasks))

    # Dealer metrics enrichment
    if "late_payment_count_90d" not in metrics.columns:
        metrics["late_payment_count_90d"] = rng.integers(0, 7, len(metrics))
    if "credit_limit_utilization" not in metrics.columns:
        metrics["credit_limit_utilization"] = rng.uniform(0.2, 1.15, len(metrics)).round(3)
    if "lost_quote_count_90d" not in metrics.columns:
        metrics["lost_quote_count_90d"] = rng.integers(0, 6, len(metrics))
    if "price_gap_pct" not in metrics.columns:
        metrics["price_gap_pct"] = rng.uniform(-0.08, 0.22, len(metrics)).round(3)
    if "visit_frequency_30d" not in metrics.columns:
        metrics["visit_frequency_30d"] = rng.integers(0, 8, len(metrics))

    _write(tx, tx_path)
    _write(eng, eng_path)
    _write(tasks, tasks_path)
    _write(metrics, metrics_path)

    print("Enrichment complete")


if __name__ == "__main__":
    main()
