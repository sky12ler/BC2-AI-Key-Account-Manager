import json
import pandas as pd
import streamlit as st
from datetime import datetime

st.set_page_config(page_title="BC2 KAM MVP", layout="wide")

@st.cache_data
def load_data():
    dealer_map = pd.read_csv("data/dealer_map.csv")
    metrics = pd.read_csv("data/dealer_metrics.csv")
    tx = pd.read_csv("data/transactions.csv")
    engagements = pd.read_csv("data/engagements.csv")
    tasks = pd.read_csv("data/engagement_tasks.csv")
    products = pd.read_csv("data/products.csv")
    # parse dates
    tx["txn_date"] = pd.to_datetime(tx["txn_date"])
    if "date" in engagements.columns:
        engagements["date"] = pd.to_datetime(engagements["date"], errors="coerce")
    if "due_date" in tasks.columns:
        tasks["due_date"] = pd.to_datetime(tasks["due_date"], errors="coerce")
    return dealer_map, metrics, tx, engagements, tasks, products

dealer_map, metrics, tx, engagements, tasks, products = load_data()

st.title("BC2 – AI Key Account Manager (KAM) MVP")

# ----- Helper: build context JSON from CSV -----
def build_context(client_name: str):
    row = dealer_map[dealer_map["client_name"] == client_name].iloc[0]
    mock_id = row["mock_dealer_id"]
    bu = row.get("bu", "")

    m = metrics[metrics["dealer_id"] == mock_id]
    m = m.iloc[0].to_dict() if len(m) else {}

    # recent txns
    tx_d = tx[tx["dealer_id"] == mock_id].sort_values("txn_date", ascending=False)
    recent_tx = tx_d.head(5)[["txn_date","sku","qty","amount"]].copy()
    recent_tx["txn_date"] = recent_tx["txn_date"].dt.strftime("%Y-%m-%d")
    recent_tx = recent_tx.to_dict(orient="records")

    # last 3 engagements
    e_d = engagements[engagements["dealer_id"] == mock_id].copy()
    if "date" in e_d.columns:
        e_d = e_d.sort_values("date", ascending=False)
    recent_eng = e_d.head(3).to_dict(orient="records")

    # open tasks
    t_d = tasks[tasks["dealer_id"] == mock_id].copy()
    if "status" in t_d.columns:
        t_d = t_d[t_d["status"].astype(str).str.lower().isin(["open","pending","todo","in progress"])]
    open_tasks = t_d.head(5).to_dict(orient="records")

    # simple cross-sell gap (optional / placeholder)
    # If products has category, can compute missing categories; if not, leave empty
    cross_sell_gaps = []
    if "category" in products.columns:
        bought = tx_d.merge(products, left_on="sku", right_on="sku", how="left")["category"].dropna().unique().tolist()
        all_cat = products["category"].dropna().unique().tolist()
        missing = [c for c in all_cat if c not in bought]
        cross_sell_gaps = missing[:3]

    context = {
        "client_name": client_name,
        "bu": bu,
        "mock_dealer_id": mock_id,
        "tier": m.get("tier"),
        "health": m.get("health"),
        "recency_days": int(m.get("recency_days")) if m.get("recency_days") == m.get("recency_days") else None,
        "drop_pct": m.get("drop_pct"),
        "monetary_90d": m.get("monetary_90d"),
        "last_purchase_date": m.get("last_purchase_date"),
        "recent_transactions": recent_tx,
        "recent_engagements": recent_eng,
        "open_tasks": open_tasks,
        "cross_sell_gaps": cross_sell_gaps
    }
    return context

# ----- Sidebar: select client -----
clients = dealer_map["client_name"].tolist()
selected_client = st.sidebar.selectbox("Select client", clients)

# ----- Top layout -----
col1, col2 = st.columns([1.2, 1])

with col1:
    st.subheader("Dealer List (SAG demo clients)")
    # join to show tier/health
    view = dealer_map.merge(metrics, left_on="mock_dealer_id", right_on="dealer_id", how="left")
    show_cols = ["bu","client_name","mock_dealer_id","tier","health","recency_days","drop_pct","monetary_90d"]
    for c in show_cols:
        if c not in view.columns:
            view[c] = None
    st.dataframe(view[show_cols], use_container_width=True, height=300)

with col2:
    st.subheader("Dealer Detail")
    ctx = build_context(selected_client)
    st.json({k: ctx[k] for k in ["client_name","mock_dealer_id","tier","health","recency_days","drop_pct","monetary_90d","last_purchase_date"]})

# ----- Trend chart -----
st.subheader("Transaction Trend")
mock_id = ctx["mock_dealer_id"]
tx_d = tx[tx["dealer_id"] == mock_id].copy()
tx_d["month"] = tx_d["txn_date"].dt.to_period("M").astype(str)
trend = tx_d.groupby("month")["amount"].sum().reset_index().sort_values("month")
st.line_chart(trend.set_index("month")["amount"])

# ----- Copilot -----
st.subheader("Copilot (Actions + Drafts)")

context_json = json.dumps(ctx, ensure_ascii=False, indent=2, default=str)
with st.expander("Context JSON (sent to Copilot)"):
    st.code(context_json, language="json")

# Fallback rule-based copilot (works even without endpoint)
def rule_based_copilot(c):
    health = (c.get("health") or "").lower()
    tier = c.get("tier") or "Core"
    drop = c.get("drop_pct")
    rec = c.get("recency_days")

    if health == "red":
        actions = [
            {"what":"Arrange retention visit with decision maker",
             "why":"Red health indicates high churn risk (recency/drop). Address competitor risk and secure next order.",
             "when":"Within 7 days"},
            {"what":"Offer targeted support (rebate/bundle) tied to volume",
             "why":"Stabilize margin concerns and regain share without blanket discounting.",
             "when":"Next discussion / before month end"},
            {"what":"Relationship bonding (lunch/coffee) + confirm quarterly plan",
             "why":f"{tier} account needs proactive engagement to prevent switching.",
             "when":"Within 2 weeks"}
        ]
    else:
        actions = [
            {"what":"Follow up to confirm next purchase schedule",
             "why":"Maintain momentum and prevent slippage in recency.",
             "when":"This week"},
            {"what":"Cross-sell bundle suggestion",
             "why":"Increase basket size using gaps/opportunities from history.",
             "when":"Next order conversation"},
            {"what":"Create/refresh task (birthday/visit/retention)",
             "why":"Keep KAM cadence consistent across team.",
             "when":"Set due date within 14 days"}
        ]

    whatsapp = f"Hi {c['client_name']}, just checking in on your upcoming needs. Can we schedule a quick catch-up this week to align on your next order and support plan?"
    email_subj = f"Support Plan & Next Steps for {c['client_name']}"
    email_body = f"""Dear {c['client_name']},

Hope you are well.

I’d like to arrange a short discussion to align on your upcoming requirements and ensure we can support you with the best plan.
Please share a suitable time this week.

Best regards,
[Your Name]
"""
    return {
        "risk_summary": f"{c['client_name']} tier={tier}, health={c.get('health')} (recency={rec}, drop={drop}).",
        "next_best_actions": actions,
        "draft_whatsapp": whatsapp,
        "draft_email_subject": email_subj,
        "draft_email_body": email_body
    }

st.info("现在先用 rule-based Copilot（不需要 endpoint）。如果你 publish 了 workflow endpoint，我也可以教你改成直接调用 endpoint。")
out = rule_based_copilot(ctx)

st.markdown("### Risk summary")
st.write(out["risk_summary"])

st.markdown("### Next Best Actions (3)")
for i, a in enumerate(out["next_best_actions"], 1):
    st.markdown(f"**{i}. {a['what']}**  \n- Why: {a['why']}  \n- When: {a['when']}")

st.markdown("### WhatsApp draft")
st.code(out["draft_whatsapp"])

st.markdown("### Email draft")
st.write("**Subject:**", out["draft_email_subject"])
st.text(out["draft_email_body"])