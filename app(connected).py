import json
import pandas as pd
import streamlit as st
from openai import OpenAI
from azure.identity import DefaultAzureCredential, get_bearer_token_provider

st.set_page_config(page_title="BC2 KAM MVP", layout="wide")

# =========================
# Foundry config
# =========================
PUBLISHED_AGENT_BASE_URL = (
    "https://bc4-mvp-resource.services.ai.azure.com/"
    "api/projects/bc4-mvp/applications/KAM-Agent/protocols/openai"
)
API_VERSION = "2025-11-15-preview"


@st.cache_resource
def get_foundry_client():
    token_provider = get_bearer_token_provider(
        DefaultAzureCredential(),
        "https://ai.azure.com/.default"
    )
    return OpenAI(
        api_key=token_provider,
        base_url=PUBLISHED_AGENT_BASE_URL,
        default_query={"api-version": API_VERSION},
    )


# =========================
# Load data
# =========================
@st.cache_data
def load_data():
    dealer_map = pd.read_csv("data/dealer_map.csv")
    metrics = pd.read_csv("data/dealer_metrics.csv")
    tx = pd.read_csv("data/transactions.csv")
    engagements = pd.read_csv("data/engagements.csv")
    tasks = pd.read_csv("data/engagement_tasks.csv")
    products = pd.read_csv("data/products.csv")

    if "txn_date" in tx.columns:
        tx["txn_date"] = pd.to_datetime(tx["txn_date"], errors="coerce")

    if "date" in engagements.columns:
        engagements["date"] = pd.to_datetime(engagements["date"], errors="coerce")

    if "due_date" in tasks.columns:
        tasks["due_date"] = pd.to_datetime(tasks["due_date"], errors="coerce")

    return dealer_map, metrics, tx, engagements, tasks, products


dealer_map, metrics, tx, engagements, tasks, products = load_data()

st.title("BC2 – AI Key Account Manager (KAM) MVP")


# =========================
# Helpers
# =========================
def safe_first_row(df):
    if df is None or len(df) == 0:
        return {}
    return df.iloc[0].to_dict()


def parse_model_json(text: str):
    text = text.strip()

    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    try:
        return json.loads(text)
    except Exception:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(text[start:end + 1])

    raise ValueError("Could not parse JSON from model output.")


def build_context(client_name: str):
    row = dealer_map[dealer_map["client_name"] == client_name].iloc[0]
    mock_id = row["mock_dealer_id"]
    bu = row["bu"] if "bu" in row.index else ""

    m = metrics[metrics["dealer_id"] == mock_id]
    m = safe_first_row(m)

    tx_d = tx[tx["dealer_id"] == mock_id].copy()
    if "txn_date" in tx_d.columns:
        tx_d = tx_d.sort_values("txn_date", ascending=False)

    recent_tx_cols = [c for c in ["txn_date", "sku", "qty", "amount"] if c in tx_d.columns]
    recent_tx = tx_d.head(5)[recent_tx_cols].copy() if len(tx_d) else pd.DataFrame(columns=recent_tx_cols)

    if "txn_date" in recent_tx.columns:
        recent_tx["txn_date"] = recent_tx["txn_date"].dt.strftime("%Y-%m-%d")

    recent_tx = recent_tx.to_dict(orient="records")

    e_d = engagements[engagements["dealer_id"] == mock_id].copy()
    if "date" in e_d.columns:
        e_d = e_d.sort_values("date", ascending=False)
    recent_eng = e_d.head(3).to_dict(orient="records")

    t_d = tasks[tasks["dealer_id"] == mock_id].copy()
    if "status" in t_d.columns:
        t_d = t_d[t_d["status"].astype(str).str.lower().isin(["open", "pending", "todo", "in progress"])]
    open_tasks = t_d.head(5).to_dict(orient="records")

    cross_sell_gaps = []
    if "category" in products.columns and "sku" in products.columns and "sku" in tx_d.columns:
        bought = (
            tx_d.merge(products, on="sku", how="left")["category"]
            .dropna()
            .unique()
            .tolist()
        )
        all_cat = products["category"].dropna().unique().tolist()
        missing = [c for c in all_cat if c not in bought]
        cross_sell_gaps = missing[:3]

    recency_days = m.get("recency_days")
    try:
        recency_days = int(recency_days) if pd.notna(recency_days) else None
    except Exception:
        recency_days = None

    context = {
        "client_name": client_name,
        "bu": bu,
        "mock_dealer_id": mock_id,
        "tier": m.get("tier"),
        "health": m.get("health"),
        "recency_days": recency_days,
        "drop_pct": m.get("drop_pct"),
        "monetary_90d": m.get("monetary_90d"),
        "last_purchase_date": m.get("last_purchase_date"),
        "recent_transactions": recent_tx,
        "recent_engagements": recent_eng,
        "open_tasks": open_tasks,
        "cross_sell_gaps": cross_sell_gaps,
    }
    return context


def rule_based_copilot(c):
    health = (c.get("health") or "").lower()
    tier = c.get("tier") or "Core"
    drop = c.get("drop_pct")
    rec = c.get("recency_days")

    if health == "red":
        actions = [
            {
                "what": "Arrange retention visit with decision maker",
                "why": "Red health indicates high churn risk. Direct engagement helps address competitor risk and secure next order.",
                "when": "Within 7 days",
            },
            {
                "what": "Offer targeted support tied to volume",
                "why": "Use a controlled retention offer to stabilize share without giving blanket discounts.",
                "when": "Before month end",
            },
            {
                "what": "Confirm next-quarter purchase plan",
                "why": f"{tier} account needs proactive relationship management to reduce churn risk.",
                "when": "Within 2 weeks",
            },
        ]
    else:
        actions = [
            {
                "what": "Follow up on next purchase schedule",
                "why": "Keep momentum and avoid recency slippage.",
                "when": "This week",
            },
            {
                "what": "Propose cross-sell bundle",
                "why": "Increase basket size using likely product gaps.",
                "when": "Next order discussion",
            },
            {
                "what": "Create or refresh engagement task",
                "why": "Keep account coverage consistent across the KAM team.",
                "when": "Within 14 days",
            },
        ]

    whatsapp = (
        f"Hi {c['client_name']}, just checking in on your upcoming needs. "
        f"Can we schedule a quick catch-up this week to align on your next order and support plan?"
    )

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
        "draft_email_body": email_body,
    }


def foundry_copilot(c):
    client = get_foundry_client()

    prompt = f"""
You are an AI Key Account Manager copilot.

Return ONLY valid JSON with this exact schema:
{{
  "risk_summary": "string",
  "next_best_actions": [
    {{"what": "string", "why": "string", "when": "string"}},
    {{"what": "string", "why": "string", "when": "string"}},
    {{"what": "string", "why": "string", "when": "string"}}
  ],
  "draft_whatsapp": "string",
  "draft_email_subject": "string",
  "draft_email_body": "string"
}}

Rules:
- Be specific to the dealer context.
- Focus on retention, upsell/cross-sell, and next-step execution.
- Keep WhatsApp concise and natural.
- Keep email professional.
- Return JSON only. No markdown fences.
- If test_tag exists, include it inside risk_summary.

Dealer context:
{json.dumps(c, ensure_ascii=False, indent=2, default=str)}
""".strip()

    response = client.responses.create(input=prompt)

    text = response.output_text.strip()
    result = parse_model_json(text)
    result["_response_id"] = getattr(response, "id", None)
    result["_test_tag"] = c.get("test_tag")
    return result


# =========================
# Sidebar
# =========================
clients = dealer_map["client_name"].dropna().tolist()
selected_client = st.sidebar.selectbox("Select client", clients)
use_foundry = st.sidebar.toggle("Use Foundry Copilot", value=True)
test_tag = st.sidebar.text_input("Test tag", value="STREAMLIT_TEST_001")


# =========================
# Top layout
# =========================
col1, col2 = st.columns([1.2, 1])

with col1:
    st.subheader("Dealer List (SAG demo clients)")
    view = dealer_map.merge(metrics, left_on="mock_dealer_id", right_on="dealer_id", how="left")

    show_cols = ["bu", "client_name", "mock_dealer_id", "tier", "health", "recency_days", "drop_pct", "monetary_90d"]
    for c in show_cols:
        if c not in view.columns:
            view[c] = None

    st.dataframe(view[show_cols], use_container_width=True, height=300)

with col2:
    st.subheader("Dealer Detail")
    ctx = build_context(selected_client)
    ctx["test_tag"] = test_tag
    st.json({
        k: ctx.get(k)
        for k in [
            "client_name",
            "mock_dealer_id",
            "tier",
            "health",
            "recency_days",
            "drop_pct",
            "monetary_90d",
            "last_purchase_date",
            "test_tag",
        ]
    })


# =========================
# Trend chart
# =========================
st.subheader("Transaction Trend")
mock_id = ctx["mock_dealer_id"]
tx_d = tx[tx["dealer_id"] == mock_id].copy()

if len(tx_d) and "txn_date" in tx_d.columns and "amount" in tx_d.columns:
    tx_d["month"] = tx_d["txn_date"].dt.to_period("M").astype(str)
    trend = tx_d.groupby("month")["amount"].sum().reset_index().sort_values("month")
    st.line_chart(trend.set_index("month")["amount"])
else:
    st.info("No transaction trend data available.")


# =========================
# Copilot
# =========================
st.subheader("Copilot (Actions + Drafts)")

context_json = json.dumps(ctx, ensure_ascii=False, indent=2, default=str)
with st.expander("Context JSON (sent to Copilot)"):
    st.code(context_json, language="json")

if use_foundry:
    try:
        out = foundry_copilot(ctx)
        st.success("Connected to published KAM-Agent")

        if out.get("_response_id"):
            st.info(f"Foundry Response ID: {out['_response_id']}")
        if out.get("_test_tag"):
            st.caption(f"Test tag: {out['_test_tag']}")

    except Exception as e:
        st.error(f"Foundry call failed: {e}")
        out = rule_based_copilot(ctx)
else:
    st.info("Using rule-based Copilot.")
    out = rule_based_copilot(ctx)

st.markdown("### Risk summary")
st.write(out.get("risk_summary", ""))

st.markdown("### Next Best Actions (3)")
for i, a in enumerate(out.get("next_best_actions", []), 1):
    st.markdown(
        f"**{i}. {a.get('what', '')}**  \n- Why: {a.get('why', '')}  \n- When: {a.get('when', '')}"
    )

st.markdown("### WhatsApp draft")
st.code(out.get("draft_whatsapp", ""))

st.markdown("### Email draft")
st.write("**Subject:**", out.get("draft_email_subject", ""))
st.text(out.get("draft_email_body", ""))