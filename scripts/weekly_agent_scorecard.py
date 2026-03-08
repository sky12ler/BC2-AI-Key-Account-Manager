import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"


def pct(n, d):
    return 0.0 if d == 0 else round((n / d) * 100, 2)


def main():
    fb_path = DATA / "action_feedback.csv"
    metrics_path = DATA / "dealer_metrics.csv"

    if not fb_path.exists():
        print("No feedback file found")
        return

    fb = pd.read_csv(fb_path)
    metrics = pd.read_csv(metrics_path)

    if fb.empty:
        print("No feedback rows yet")
        return

    at_risk = set(metrics.loc[metrics["health"].astype(str).str.lower() == "red", "dealer_id"].tolist())

    total = len(fb)
    accepted = int((fb["decision"].astype(str).str.lower() == "accepted").sum())
    rejected = int((fb["decision"].astype(str).str.lower() == "rejected").sum())

    risky_fb = fb[fb["dealer_id"].isin(at_risk)]
    risky_total = len(risky_fb)
    risky_accepted = int((risky_fb["decision"].astype(str).str.lower() == "accepted").sum())

    print("=== Weekly AI Agent Scorecard ===")
    print(f"Total actions logged: {total}")
    print(f"Accepted: {accepted} ({pct(accepted, total)}%)")
    print(f"Rejected: {rejected} ({pct(rejected, total)}%)")
    print(f"At-risk actions: {risky_total}")
    print(f"At-risk accepted: {risky_accepted} ({pct(risky_accepted, risky_total)}%)")
    print(f"Adoption rate: {pct(accepted, total)}%")
    print(f"Alert precision proxy: {pct(risky_accepted, risky_total)}%")


if __name__ == "__main__":
    main()
