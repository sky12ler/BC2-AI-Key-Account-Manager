import json
import re
import shutil
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import streamlit as st
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from openai import OpenAI

st.set_page_config(page_title="BC2 KAM MVP", layout="wide")
BUILD_MARKER = "DEPLOY_CSV_2026-03-08_05"

APP_DIR = Path(__file__).resolve().parent
PERSISTENT_DATA_DIR = Path("/home/data")
BUNDLED_DATA_CANDIDATES = [
    Path("/home/site/wwwroot/data"),
    APP_DIR / "data",
    Path.cwd() / "data",
]
REQUIRED_DATA_BASENAMES = [
    "dealer_map",
    "dealers",
    "dealer_metrics",
    "transactions",
    "engagements",
    "engagement_tasks",
    "products",
    "sag_kam_client_map",
]
DATA_DIR = PERSISTENT_DATA_DIR
DATA_DIR.mkdir(parents=True, exist_ok=True)
SEED_FILE_PATHS = {}
SEED_MISSING_FILES = []


def dataset_candidates(base_name: str):
    return [f"{base_name}.csv"]


def preferred_dataset_path(base_dir: Path, base_name: str):
    for fn in dataset_candidates(base_name):
        p = base_dir / fn
        if p.exists():
            return p
    return base_dir / f"{base_name}.csv"


def _row_count(path: Path):
    try:
        return len(pd.read_csv(path))
    except Exception:
        return -1


def _is_complete_data_dir(path: Path):
    if not path.exists():
        return False
    for base_name in REQUIRED_DATA_BASENAMES:
        if not preferred_dataset_path(path, base_name).exists():
            return False
    return True


def _build_seed_map_from_dir(path: Path):
    return {base_name: preferred_dataset_path(path, base_name) for base_name in REQUIRED_DATA_BASENAMES}


def _score_data_dir(path: Path):
    if not _is_complete_data_dir(path):
        return None

    score = 0
    row_map = {}
    for base_name in REQUIRED_DATA_BASENAMES:
        fp = preferred_dataset_path(path, base_name)
        rc = _row_count(fp)
        row_map[base_name] = rc
        score += max(rc, 0)

    # Bias toward richer mapping data to avoid tiny stale datasets.
    score += max(row_map.get("dealer_map", 0), 0) * 20
    score += max(row_map.get("sag_kam_client_map", 0), 0) * 20
    return score, row_map


def _pick_best_file_path(paths):
    uniq = []
    seen = set()
    for p in paths:
        try:
            key = str(p.resolve())
        except Exception:
            key = str(p)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(p)
    if not uniq:
        return None

    def key_fn(p: Path):
        rows = _row_count(p)
        try:
            mtime = p.stat().st_mtime
        except Exception:
            mtime = 0
        return (rows, mtime)

    uniq.sort(key=key_fn, reverse=True)
    return uniq[0]


def resolve_seed_file_paths():
    # Gather candidates from packaged/app locations first.
    direct_dirs_packaged = [
        Path("/home/site/wwwroot/data"),
        APP_DIR / "data",
        Path.cwd() / "data",
        Path("/home/site/wwwroot"),
        APP_DIR,
        Path.cwd(),
    ]
    all_candidates = []
    seen = set()

    def add_candidate(path: Path, source_type: str):
        try:
            key = str(path.resolve())
        except Exception:
            key = str(path)
        if key in seen:
            return
        seen.add(key)
        all_candidates.append((path, source_type))

    for d in direct_dirs_packaged:
        if d.exists():
            add_candidate(d, "packaged")

    for root in [Path("/tmp"), Path("/home/site/wwwroot"), APP_DIR, Path.cwd()]:
        if not root.exists():
            continue
        try:
            for d in root.rglob("data"):
                add_candidate(d, "discovered")
        except Exception:
            continue

    if DATA_DIR.exists():
        add_candidate(DATA_DIR, "runtime")

    scored = []
    for path, source_type in all_candidates:
        s = _score_data_dir(path)
        if s is None:
            continue
        score, row_map = s
        scored.append((score, source_type, path, row_map))

    if scored:
        # Choose highest data score; prefer packaged/discovered over runtime on tie.
        source_rank = {"packaged": 2, "discovered": 1, "runtime": 0}
        scored.sort(key=lambda x: (x[0], source_rank.get(x[1], 0)), reverse=True)
        best_score, best_type, best_path, _ = scored[0]
        return _build_seed_map_from_dir(best_path), []

    found = {}
    direct_dirs = direct_dirs_packaged + [DATA_DIR]
    search_roots = [Path("/tmp"), Path("/home/site/wwwroot"), APP_DIR, Path.cwd(), DATA_DIR]
    for base_name in REQUIRED_DATA_BASENAMES:
        candidates = []

        for d in direct_dirs:
            if not d.exists():
                continue
            for fn in dataset_candidates(base_name):
                p = d / fn
                if p.exists():
                    candidates.append(p)

        for root in search_roots:
            if not root.exists():
                continue
            for fn in dataset_candidates(base_name):
                try:
                    for hit in root.rglob(fn):
                        if hit.exists():
                            candidates.append(hit)
                except Exception:
                    continue

        best = _pick_best_file_path(candidates)
        if best is not None:
            found[base_name] = best

    missing = [name for name in REQUIRED_DATA_BASENAMES if name not in found]
    return found, missing


def ensure_default_data_seeded():
    global SEED_FILE_PATHS, SEED_MISSING_FILES
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    seed_files, missing = resolve_seed_file_paths()
    SEED_FILE_PATHS = seed_files
    SEED_MISSING_FILES = missing
    if missing:
        return None

    # Always sync runtime folder from packaged source CSV files.
    # This prevents stale /home/data from keeping older records.
    for base_name in REQUIRED_DATA_BASENAMES:
        src = seed_files[base_name]
        dst = DATA_DIR / f"{base_name}.csv"
        try:
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
        except Exception:
            # Best effort copy; if resolve fails on platform paths, still try copy.
            if src != dst:
                shutil.copy2(src, dst)

    roots = sorted({str(seed_files[name].parent) for name in REQUIRED_DATA_BASENAMES})
    if len(roots) == 1:
        return roots[0]
    return "multi-source: " + " | ".join(roots)


SEED_SOURCE_DIR = ensure_default_data_seeded()
FEEDBACK_FILE = preferred_dataset_path(DATA_DIR, "action_feedback")


# =========================
# Theme
# =========================
def inject_theme():
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;700;800&family=Space+Grotesk:wght@500;700&display=swap');

:root {
  --bg-main: linear-gradient(140deg, #0b1220, #1f2a44);
  --bg-radial-a: rgba(87, 211, 194, 0.22);
  --bg-radial-b: rgba(255, 180, 84, 0.20);
  --text-main: #eaf1ff;
  --sidebar-bg: rgba(4, 10, 24, 0.72);
  --card-bg: rgba(255,255,255,0.08);
  --card-border: rgba(255,255,255,0.22);
  --hero-bg: linear-gradient(130deg, rgba(87, 211, 194, 0.16), rgba(255, 180, 84, 0.12));
}

html, body, [class*="css"] {
  font-family: "Manrope", sans-serif;
  color: var(--text-main);
}

.stApp {
  color: var(--text-main);
  background:
    radial-gradient(1200px 500px at 10% -10%, var(--bg-radial-a), transparent 60%),
    radial-gradient(900px 450px at 90% -15%, var(--bg-radial-b), transparent 60%),
    var(--bg-main);
}

section[data-testid="stSidebar"] {
  background: var(--sidebar-bg);
  backdrop-filter: blur(8px);
}

.hero-wrap {
  padding: 22px 24px;
  border-radius: 20px;
  background: var(--hero-bg);
  border: 1px solid var(--card-border);
  margin-bottom: 14px;
}

.metric-card, .risk-card, .action-card {
  border: 1px solid var(--card-border);
  background: var(--card-bg);
  color: var(--text-main);
}

.metric-card {
  padding: 14px 16px;
  border-radius: 16px;
  min-height: 118px;
}

.risk-card {
  padding: 16px;
  border-radius: 16px;
  margin-bottom: 10px;
}

.action-card {
  padding: 14px;
  border-radius: 14px;
  margin-bottom: 10px;
}

button[data-baseweb="tab"] { border-radius: 999px; }


/* Keep Streamlit settings popup readable (force high contrast) */
[data-baseweb="popover"] {
  background: #0f172a !important;
  border: 1px solid rgba(148,163,184,0.4) !important;
}
[data-baseweb="popover"] *,
[data-baseweb="popover"] button,
[data-baseweb="popover"] [role="menuitem"] {
  color: #e2e8f0 !important;
  opacity: 1 !important;
}
[data-baseweb="popover"] button[disabled],
[data-baseweb="popover"] [aria-disabled="true"] {
  color: #64748b !important;
  opacity: 1 !important;
}

/* Keep Streamlit dialog readable across themes */
[data-testid="stDialog"] [role="dialog"] {
  background: #ffffff !important;
  color: #0f172a !important;
}
[data-testid="stDialog"] [role="dialog"] * {
  color: #0f172a !important;
  opacity: 1 !important;
}
[data-testid="stDialog"] code {
  background: #f1f5f9 !important;
  color: #0f172a !important;
}

/* Cover Streamlit top/header containers to avoid white strip */
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stHeader"],
[data-testid="stToolbar"] {
  background: transparent !important;
}

[data-testid="stHeader"] {
  border-bottom: 1px solid rgba(255,255,255,0.08) !important;
}

.stApp, .stApp p, .stApp li, .stMarkdown, .stText, .stCaption, .stMetricLabel, .stMetricValue,
.stDataFrame, h1, h2, h3, h4 {
  color: var(--text-main) !important;
}

.stButton > button,
.stDownloadButton > button,
.stLinkButton > a {
  background: rgba(15, 23, 42, 0.8) !important;
  color: #f8fafc !important;
  border: 1px solid rgba(148, 163, 184, 0.5) !important;
  border-radius: 10px !important;
}

.stButton > button:disabled,
.stDownloadButton > button:disabled {
  opacity: 0.65 !important;
}

input, textarea, [data-baseweb="select"] span {
  color: #f8fafc !important;
  background: rgba(15, 23, 42, 0.82) !important;
}


@media (prefers-color-scheme: dark) {
  [data-testid="stHeader"] {
    background: #0b1220 !important;
    border-bottom: 1px solid rgba(255,255,255,0.08) !important;
  }
}

/* Full light mode */
@media (prefers-color-scheme: light) {
  :root {
    --bg-main: #ffffff;
    --bg-radial-a: rgba(0, 0, 0, 0);
    --bg-radial-b: rgba(0, 0, 0, 0);
    --text-main: #000000;
    --sidebar-bg: #f5f5f5;
    --card-bg: #ffffff;
    --card-border: rgba(0, 0, 0, 0.18);
    --hero-bg: #ffffff;
  }

  .stApp {
    background: #ffffff !important;
  }

  [data-testid="stHeader"] {
    background: #ffffff !important;
    border-bottom: 1px solid rgba(0,0,0,0.08) !important;
  }

  .stButton > button,
  .stDownloadButton > button,
  .stLinkButton > a {
    background: #ffffff !important;
    color: #000000 !important;
    border: 1px solid rgba(0, 0, 0, 0.35) !important;
  }

  input, textarea, [data-baseweb="select"] span {
    color: #000000 !important;
    background: #ffffff !important;
  }
}

/* Also react when Streamlit toggles theme internally */
html[data-theme="light"], body[data-theme="light"], [data-theme="light"] {
  --bg-main: #ffffff;
  --bg-radial-a: rgba(0, 0, 0, 0);
  --bg-radial-b: rgba(0, 0, 0, 0);
  --text-main: #000000;
  --sidebar-bg: #f5f5f5;
  --card-bg: #ffffff;
  --card-border: rgba(0, 0, 0, 0.18);
  --hero-bg: #ffffff;
}
html[data-theme="light"] .stApp,
body[data-theme="light"] .stApp,
[data-theme="light"] .stApp,
html[data-base-theme="light"] .stApp,
body[data-base-theme="light"] .stApp,
[data-base-theme="light"] .stApp {
  background: #ffffff !important;
}
html[data-theme="light"] section[data-testid="stSidebar"],
body[data-theme="light"] section[data-testid="stSidebar"],
[data-theme="light"] section[data-testid="stSidebar"],
html[data-base-theme="light"] section[data-testid="stSidebar"],
body[data-base-theme="light"] section[data-testid="stSidebar"],
[data-base-theme="light"] section[data-testid="stSidebar"] {
  background: #f5f5f5 !important;
}
</style>
        """,
        unsafe_allow_html=True,
    )


# =========================
# Foundry
# =========================
PUBLISHED_AGENT_BASE_URL = (
    "https://bc4-mvp-resource.services.ai.azure.com/"
    "api/projects/bc4-mvp/applications/KAM-Agent/protocols/openai"
)
API_VERSION = "2025-11-15-preview"


@st.cache_resource
def get_foundry_client():
    token_provider = get_bearer_token_provider(DefaultAzureCredential(), "https://ai.azure.com/.default")
    return OpenAI(
        api_key=token_provider,
        base_url=PUBLISHED_AGENT_BASE_URL,
        default_query={"api-version": API_VERSION},
    )


def get_foundry_client_with_token(access_token: str):
    return OpenAI(
        api_key=access_token,
        base_url=PUBLISHED_AGENT_BASE_URL,
        default_query={"api-version": API_VERSION},
    )


# =========================
# Data
# =========================
def read_csv_or_empty(path: Path, columns=None):
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame(columns=columns or [])


def load_default_data():
    global SEED_SOURCE_DIR
    SEED_SOURCE_DIR = ensure_default_data_seeded()

    if SEED_SOURCE_DIR is None:
        return {
            "dealer_map": pd.DataFrame(columns=["mock_dealer_id", "client_name", "bu"]),
            "dealers": pd.DataFrame(columns=["dealer_id", "dealer_name"]),
            "metrics": pd.DataFrame(
                columns=[
                    "dealer_id", "tier", "health", "recency_days", "drop_pct", "monetary_90d",
                    "last_purchase_date", "late_payment_count_90d", "credit_limit_utilization",
                    "lost_quote_count_90d", "visit_frequency_30d",
                ]
            ),
            "tx": pd.DataFrame(columns=["dealer_id", "txn_date", "sku", "qty", "amount", "gross_margin_pct"]),
            "engagements": pd.DataFrame(columns=["dealer_id", "engagement_date", "channel", "sentiment_score"]),
            "tasks": pd.DataFrame(columns=["dealer_id", "status", "due_date"]),
            "products": pd.DataFrame(columns=["sku", "category"]),
            "kam_map": pd.DataFrame(columns=["bu", "kam_client_name"]),
            "feedback": read_csv_or_empty(FEEDBACK_FILE, ["timestamp", "dealer_id", "action_what", "decision", "comment"]),
        }

    kam_map_path = preferred_dataset_path(DATA_DIR, "sag_kam_client_map")
    data = {
        "dealer_map": read_csv_or_empty(preferred_dataset_path(DATA_DIR, "dealer_map"), ["mock_dealer_id", "client_name", "bu"]),
        "dealers": read_csv_or_empty(preferred_dataset_path(DATA_DIR, "dealers"), ["dealer_id", "dealer_name"]),
        "metrics": read_csv_or_empty(
            preferred_dataset_path(DATA_DIR, "dealer_metrics"),
            [
                "dealer_id", "tier", "health", "recency_days", "drop_pct", "monetary_90d",
                "last_purchase_date", "late_payment_count_90d", "credit_limit_utilization",
                "lost_quote_count_90d", "visit_frequency_30d",
            ],
        ),
        "tx": read_csv_or_empty(preferred_dataset_path(DATA_DIR, "transactions"), ["dealer_id", "txn_date", "sku", "qty", "amount", "gross_margin_pct"]),
        "engagements": read_csv_or_empty(preferred_dataset_path(DATA_DIR, "engagements"), ["dealer_id", "engagement_date", "channel", "sentiment_score"]),
        "tasks": read_csv_or_empty(preferred_dataset_path(DATA_DIR, "engagement_tasks"), ["dealer_id", "status", "due_date"]),
        "products": read_csv_or_empty(preferred_dataset_path(DATA_DIR, "products"), ["sku", "category"]),
        "kam_map": read_csv_or_empty(kam_map_path, ["bu", "kam_client_name"]),
        "feedback": read_csv_or_empty(FEEDBACK_FILE, ["timestamp", "dealer_id", "action_what", "decision", "comment"]),
    }

    return data


def safe_first_row(df):
    return {} if df is None or len(df) == 0 else df.iloc[0].to_dict()


def _safe_float(v, d=0.0):
    try:
        if pd.isna(v):
            return d
        return float(v)
    except Exception:
        return d


def to_datetime_if_exists(df, col):
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")


def parse_model_json(text: str):
    text = (text or "").strip()

    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    candidates = [text]
    s, e = text.find("{"), text.rfind("}")
    if s != -1 and e > s:
        candidates.append(text[s : e + 1])

    for cand in candidates:
        try:
            return json.loads(cand)
        except Exception:
            fixed = re.sub(r",\s*([}\]])", r"\1", cand)
            try:
                return json.loads(fixed)
            except Exception:
                continue

    raise ValueError("Foundry returned non-JSON content")


def calc_risk_score(c):
    recency = _safe_float(c.get("recency_days"))
    drop = _safe_float(c.get("drop_pct"))
    late = _safe_float(c.get("late_payment_count_90d"))
    credit = _safe_float(c.get("credit_limit_utilization"))
    lost = _safe_float(c.get("lost_quote_count_90d"))
    sentiment = _safe_float(c.get("avg_sentiment_score"))

    score = min(recency / 60, 1) * 25
    if drop < 0:
        score += min(abs(drop) / 0.5, 1) * 25
    score += min(late / 6, 1) * 15
    score += min(max(credit - 0.75, 0) / 0.5, 1) * 15
    score += min(lost / 5, 1) * 10
    score += min(max(-sentiment, 0), 1) * 10
    return round(min(score, 100), 2)


def calc_wallet_score(c):
    gap = len(c.get("cross_sell_gaps", []))
    avg_order = _safe_float(c.get("avg_order_value"))
    margin = _safe_float(c.get("avg_margin_pct"), 0.15)
    monetary = _safe_float(c.get("monetary_90d"))
    score = min(gap / 4, 1) * 45 + min(avg_order / 5000, 1) * 25 + min(margin / 0.3, 1) * 15 + min(monetary / 50000, 1) * 15
    return round(min(score, 100), 2)


def calc_support_score(c, weights=None):
    # Higher score = more supportive dealer (buying, engaging, low friction, lower risk).
    default_weights = {
        "recency": 20,
        "monetary": 30,
        "orders": 15,
        "engagements": 10,
        "sentiment": 10,
        "payment": 5,
        "risk": 10,
    }
    w = default_weights.copy()
    if isinstance(weights, dict):
        for k in default_weights:
            w[k] = max(0.0, _safe_float(weights.get(k), default_weights[k]))

    total_weight = sum(w.values())
    if total_weight <= 0:
        w = default_weights.copy()
        total_weight = sum(w.values())

    recency_days = _safe_float(c.get("recency_days"), 999)
    monetary = _safe_float(c.get("monetary_90d"))
    recent_orders = _safe_float(c.get("recent_order_count"))
    recent_engagements = _safe_float(c.get("recent_engagement_count"))
    sentiment = _safe_float(c.get("avg_sentiment_score"))
    late_payments = _safe_float(c.get("late_payment_count_90d"))
    risk_score = _safe_float(c.get("risk_score"))

    normalized = {
        "recency": max(0.0, 1 - min(recency_days / 45, 1)),
        "monetary": min(monetary / 50000, 1),
        "orders": min(recent_orders / 5, 1),
        "engagements": min(recent_engagements / 5, 1),
        "sentiment": min(max((sentiment + 1) / 2, 0), 1),
        "payment": max(0.0, 1 - min(late_payments / 6, 1)),
        "risk": max(0.0, 1 - min(risk_score / 100, 1)),
    }

    weighted_avg = sum(normalized[k] * w[k] for k in normalized) / total_weight
    return round(min(weighted_avg * 100, 100), 2)


def normalize_output(out):
    out = out or {}
    actions = out.get("next_best_actions", [])[:3]
    normalized = []
    for a in actions:
        normalized.append(
            {
                "what": a.get("what", "Review account status"),
                "why": a.get("why", "Maintain account momentum"),
                "when": a.get("when", "This week"),
                "evidence_fields": a.get("evidence_fields", []),
                "action_confidence": float(a.get("action_confidence", 0.65)),
            }
        )
    while len(normalized) < 3:
        normalized.append({"what": "Follow-up", "why": "Maintain engagement", "when": "This week", "evidence_fields": [], "action_confidence": 0.6})

    return {
        "risk_summary": out.get("risk_summary", "No risk summary."),
        "status": out.get("status", "stable"),
        "risk_confidence": float(out.get("risk_confidence", 0.65)),
        "next_best_actions": normalized,
        "draft_whatsapp": out.get("draft_whatsapp", ""),
        "draft_email_subject": out.get("draft_email_subject", ""),
        "draft_email_body": out.get("draft_email_body", ""),
        "guardrail_warnings": out.get("guardrail_warnings", []),
    }


def enforce_language(out, language, client_name):
    lang = (language or "EN").upper()
    if lang == "BM":
        out["draft_whatsapp"] = f"Hi {client_name}, boleh kita bincang pelan pesanan seterusnya minggu ini?"
        out["draft_email_subject"] = f"Pelan Sokongan dan Langkah Seterusnya untuk {client_name}"
        out["draft_email_body"] = (
            f"Dear {client_name},\n\n"
            "Saya ingin menyelaraskan keperluan anda yang akan datang. "
            "Sila kongsikan masa yang sesuai minggu ini.\n\n"
            "Salam,\n[Your Name]"
        )
    elif lang in ["CHI", "ZH"]:
        out["draft_whatsapp"] = f"?? {client_name},?????????????????"
        out["draft_email_subject"] = f"{client_name} ???????????"
        out["draft_email_body"] = (
            f"??? {client_name}:\n\n"
            "????????????????????????????\n\n"
            "??\n[Your Name]"
        )
    else:
        out["draft_whatsapp"] = f"Hi {client_name}, can we align on your next order and support plan this week?"
        out["draft_email_subject"] = f"Support Plan and Next Steps for {client_name}"
        out["draft_email_body"] = (
            f"Dear {client_name},\n\n"
            "I would like to align on your upcoming requirements. "
            "Please share a suitable time this week.\n\n"
            "Best regards,\n[Your Name]"
        )
    return out


def apply_discount_guardrail(out, max_discount_pct):
    warnings = []
    pattern = re.compile(r"(\d+(?:\.\d+)?)\s*%")
    for action in out.get("next_best_actions", []):
        text = f"{action.get('what', '')} {action.get('why', '')}".lower()
        if "discount" not in text and "rebate" not in text:
            continue
        vals = [float(v) for v in pattern.findall(text)]
        if vals and max(vals) > max_discount_pct:
            warnings.append(f"Guardrail: discount {max(vals):.1f}% exceeds {max_discount_pct:.1f}% limit")
    out["guardrail_warnings"] = warnings
    return out


def ensure_discount_action(out, discount_pct=5):
    actions = out.get("next_best_actions", [])
    if not actions:
        return out

    first = actions[0]
    first["what"] = f"Offer {discount_pct}% discount tied to volume commitment"
    why = first.get("why", "")
    if "discount" not in why.lower():
        first["why"] = (why + f" Use a controlled {discount_pct}% discount to secure near-term order.").strip()
    actions[0] = first
    out["next_best_actions"] = actions
    return out


def action_impact_metrics(feedback_df, metrics_df):
    if feedback_df is None or feedback_df.empty:
        return {"total": 0, "accepted": 0, "rejected": 0, "adoption": 0.0, "risk_precision": 0.0}
    fb = feedback_df.copy()
    fb["decision"] = fb["decision"].astype(str).str.lower()
    total = len(fb)
    accepted = int((fb["decision"] == "accepted").sum())
    rejected = int((fb["decision"] == "rejected").sum())
    red_ids = set(metrics_df.loc[metrics_df["health"].astype(str).str.lower() == "red", "dealer_id"].tolist())
    risky = fb[fb["dealer_id"].isin(red_ids)]
    risky_total = len(risky)
    risky_acc = int((risky["decision"] == "accepted").sum())
    return {
        "total": total,
        "accepted": accepted,
        "rejected": rejected,
        "adoption": round((accepted / total) * 100, 2) if total else 0.0,
        "risk_precision": round((risky_acc / risky_total) * 100, 2) if risky_total else 0.0,
    }


def log_action_feedback(dealer_id, action_what, decision, comment):
    if not FEEDBACK_FILE.exists():
        FEEDBACK_FILE.write_text("timestamp,dealer_id,action_what,decision,comment\n", encoding="utf-8")
    row = pd.DataFrame([{"timestamp": datetime.utcnow().isoformat(), "dealer_id": dealer_id, "action_what": action_what, "decision": decision, "comment": comment}])
    row.to_csv(FEEDBACK_FILE, mode="a", header=False, index=False)


def metric_card(title, value, subtitle=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div style="font-size:12px; text-transform:uppercase; letter-spacing:0.08em; opacity:0.75;">{title}</div>
            <div style="font-size:31px; font-weight:800; margin-top:8px; line-height:1.15;">{value}</div>
            <div style="font-size:13px; opacity:0.75; margin-top:10px;">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def action_card(i, a):
    evidence = ", ".join(a.get("evidence_fields", [])) or "-"
    st.markdown(
        f"""
        <div class="action-card">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
                <div><b>Action {i}</b>: {a.get('what','')}</div>
                <div style="padding:4px 10px;border-radius:999px;background:rgba(14,165,233,0.25);font-size:12px;">
                    Confidence {float(a.get('action_confidence',0)):.2f}
                </div>
            </div>
            <div style="margin-top:8px;"><b>Why:</b> {a.get('why','')}</div>
            <div style="margin-top:6px;"><b>When:</b> {a.get('when','')}</div>
            <div style="margin-top:6px;"><b>Evidence:</b> {evidence}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def foundry_ChatGpt(c, language="EN", access_token=None):
    token = (access_token or "").strip()
    client = get_foundry_client_with_token(token) if token else get_foundry_client()
    prompt = f"""
You are an AI Key Account Manager ChatGpt.
Return JSON only with schema:
{{
"risk_summary":"string",
"status":"at_risk|stable|growing",
"risk_confidence":0.0,
"next_best_actions":[
{{"what":"string","why":"string","when":"string","evidence_fields":["string"],"action_confidence":0.0}},
{{"what":"string","why":"string","when":"string","evidence_fields":["string"],"action_confidence":0.0}},
{{"what":"string","why":"string","when":"string","evidence_fields":["string"],"action_confidence":0.0}}
],
"draft_whatsapp":"string",
"draft_email_subject":"string",
"draft_email_body":"string"
}}
Rules:
- Use dealer context as evidence.
- Use evidence_fields from actual keys.
- Keep confidence between 0 and 1.
- Mention both client name and client id in risk_summary.
- Preferred draft language: {language}
- Return JSON only.
Dealer context:
{json.dumps(c, ensure_ascii=False, indent=2, default=str)}
""".strip()

    response = client.responses.create(input=prompt)
    output_text = (response.output_text or "").strip()
    result = parse_model_json(output_text)
    result["_response_id"] = getattr(response, "id", None)
    result["_raw_text"] = output_text
    return result


def rule_based_ChatGpt(c, language="EN"):
    high_risk = c.get("risk_score", 0) >= 70
    if high_risk:
        actions = [
            {"what": "Arrange retention visit with decision maker", "why": "High churn risk detected.", "when": "Within 7 days", "evidence_fields": ["risk_score", "drop_pct", "recency_days"], "action_confidence": 0.82},
            {"what": "Offer targeted support tied to volume", "why": "Stabilize account while protecting margin.", "when": "Before month end", "evidence_fields": ["avg_margin_pct", "wallet_opportunity_score"], "action_confidence": 0.75},
            {"what": "Confirm next-quarter purchase plan", "why": "Keep account commitment visible.", "when": "Within 2 weeks", "evidence_fields": ["tier", "open_task_count"], "action_confidence": 0.72},
        ]
    else:
        actions = [
            {"what": "Follow up on next purchase schedule", "why": "Avoid recency slippage.", "when": "This week", "evidence_fields": ["recency_days", "recent_order_count"], "action_confidence": 0.69},
            {"what": "Propose cross-sell bundle", "why": "Expand share-of-wallet using category gaps.", "when": "Next order discussion", "evidence_fields": ["cross_sell_gaps", "wallet_opportunity_score"], "action_confidence": 0.74},
            {"what": "Refresh engagement task", "why": "Keep consistent coverage.", "when": "Within 14 days", "evidence_fields": ["open_task_count", "visit_frequency_30d"], "action_confidence": 0.67},
        ]

    out = {
        "risk_summary": f"{c['client_name']} (ID: {c['client_id']}) risk_score={c['risk_score']}, health={c.get('health')}, tier={c.get('tier')}",
        "status": "at_risk" if high_risk else ("stable" if c.get("risk_score", 0) >= 40 else "growing"),
        "risk_confidence": 0.72,
        "next_best_actions": actions,
        "draft_whatsapp": "",
        "draft_email_subject": "",
        "draft_email_body": "",
    }
    return enforce_language(out, language, c["client_name"])


def build_context_by_id(dealer_id, dealer_map, dealers, metrics, tx, engagements, tasks, products):
    row = dealer_map[dealer_map["mock_dealer_id"] == dealer_id].iloc[0]
    did = row["mock_dealer_id"]
    drow = dealers[dealers["dealer_id"] == did]
    full_name = drow.iloc[0]["dealer_name"] if len(drow) else row.get("client_name", did)

    m = safe_first_row(metrics[metrics["dealer_id"] == did])

    tx_d = tx[tx["dealer_id"] == did].copy()
    if "txn_date" in tx_d.columns:
        tx_d = tx_d.sort_values("txn_date", ascending=False)

    e_d = engagements[engagements["dealer_id"] == did].copy()
    if "engagement_date" in e_d.columns:
        e_d = e_d.sort_values("engagement_date", ascending=False)

    t_d = tasks[tasks["dealer_id"] == did].copy()
    if "status" in t_d.columns:
        t_d = t_d[t_d["status"].astype(str).str.lower().isin(["open", "pending", "todo", "in progress"])]

    cross_sell_gaps = []
    # Treat cross-sell gaps as "not actively buying" instead of "never bought ever".
    # This avoids empty gaps when historical data contains at least one old order in every category.
    if "sku" in tx_d.columns and "sku" in products.columns and "category" in products.columns:
        all_cat = products["category"].dropna().unique().tolist()
        tx_for_gap = tx_d.copy()
        if "txn_date" in tx_for_gap.columns and tx_for_gap["txn_date"].notna().any():
            ref_date = tx_for_gap["txn_date"].max()
            tx_for_gap = tx_for_gap[tx_for_gap["txn_date"] >= (ref_date - pd.Timedelta(days=180))]

        cat_stats = (
            tx_for_gap.merge(products[["sku", "category"]], on="sku", how="left")
            .groupby("category", dropna=True)["amount"]
            .agg(["count", "sum"])
            .reset_index()
        )
        # Active category threshold: at least 2 orders and RM 1,500 in the recent window.
        active_cats = set(cat_stats[(cat_stats["count"] >= 2) & (cat_stats["sum"] >= 1500)]["category"].tolist())
        cross_sell_gaps = [x for x in all_cat if x not in active_cats][:4]

    avg_sentiment = round(e_d["sentiment_score"].mean(), 3) if "sentiment_score" in e_d.columns and len(e_d) else 0.0

    context = {
        "client_id": did,
        "client_name": full_name,
        "client_alias": row.get("client_name", ""),
        "bu": row.get("bu", ""),
        "tier": m.get("tier"),
        "health": m.get("health"),
        "recency_days": m.get("recency_days"),
        "drop_pct": m.get("drop_pct"),
        "monetary_90d": m.get("monetary_90d"),
        "last_purchase_date": m.get("last_purchase_date"),
        "late_payment_count_90d": m.get("late_payment_count_90d"),
        "credit_limit_utilization": m.get("credit_limit_utilization"),
        "lost_quote_count_90d": m.get("lost_quote_count_90d"),
        "visit_frequency_30d": m.get("visit_frequency_30d"),
        "cross_sell_gaps": cross_sell_gaps,
        "avg_order_value": round(tx_d["amount"].mean(), 2) if len(tx_d) and "amount" in tx_d.columns else None,
        "avg_margin_pct": round(tx_d["gross_margin_pct"].mean(), 4) if "gross_margin_pct" in tx_d.columns and len(tx_d) else 0.15,
        "avg_sentiment_score": avg_sentiment,
        "recent_order_count": int(len(tx_d.head(5))),
        "open_task_count": int(len(t_d)),
        "recent_engagement_count": int(len(e_d.head(5))),
    }
    context["risk_score"] = calc_risk_score(context)
    context["wallet_opportunity_score"] = calc_wallet_score(context)
    return context


def prepare_view(dealer_map, dealers, metrics, kam_map):
    v = dealer_map.merge(metrics, left_on="mock_dealer_id", right_on="dealer_id", how="left")
    v = v.merge(dealers[["dealer_id", "dealer_name"]], left_on="mock_dealer_id", right_on="dealer_id", how="left", suffixes=("", "_d"))
    v["client_alias"] = v["client_name"]
    if len(kam_map):
        km = kam_map[["bu", "kam_client_name"]].copy()
        km["kam_client_name"] = km["kam_client_name"].astype(str).str.strip()
        v["client_name"] = v["client_name"].astype(str).str.strip()
        v = v.merge(km, left_on=["bu", "client_name"], right_on=["bu", "kam_client_name"], how="left")

        # Fallback mapping when dealer_map client_name uses full legal names instead of KAM short names.
        if v["kam_client_name"].isna().any():
            for bu in v["bu"].dropna().unique().tolist():
                km_names = km.loc[km["bu"] == bu, "kam_client_name"].dropna().tolist()
                if not km_names:
                    continue
                missing_idx = v.index[(v["bu"] == bu) & (v["kam_client_name"].isna())].tolist()
                if not missing_idx:
                    continue
                used = set(v.loc[(v["bu"] == bu) & (v["kam_client_name"].notna()), "kam_client_name"].tolist())
                ordered = [x for x in km_names if x not in used] + [x for x in km_names if x in used]
                for idx, name in zip(missing_idx, ordered):
                    v.at[idx, "kam_client_name"] = name
    else:
        v["kam_client_name"] = v["client_alias"]
    v["client_id"] = v["mock_dealer_id"]
    v["client_name"] = v["dealer_name"].fillna(v["client_alias"])
    v["kam_client_name"] = v["kam_client_name"].fillna(v["client_alias"]).fillna(v["client_name"])
    return v


def data_quality_summary(dealers, tx):
    return {
        "duplicate_names": int(dealers["dealer_name"].duplicated().sum()) if "dealer_name" in dealers.columns else 0,
        "null_sku": int(tx["sku"].isna().sum()) if "sku" in tx.columns else 0,
        "invalid_txn_dates": int(tx["txn_date"].isna().sum()) if "txn_date" in tx.columns else 0,
        "latest_txn_date": str(tx["txn_date"].max().date()) if "txn_date" in tx.columns and pd.notna(tx["txn_date"].max()) else "N/A",
    }


def build_risk_radar_insights(q: pd.DataFrame):
    if q is None or q.empty:
        return ["No risk data available."]

    top = q.iloc[0]
    insights = [
        f"Highest risk account: {top['client_name']} ({top['client_id']}) score {top['risk_score']:.2f}.",
    ]

    high = q[q["risk_score"] >= 70]
    med = q[(q["risk_score"] >= 40) & (q["risk_score"] < 70)]
    low = q[q["risk_score"] < 40]
    insights.append(f"Risk mix: High {len(high)}, Medium {len(med)}, Low {len(low)}.")

    by_health = q["health"].astype(str).str.title().value_counts()
    if not by_health.empty:
        insights.append("Health mix: " + ", ".join(f"{k}={v}" for k, v in by_health.items()))

    return insights


def try_read_upload(uploaded_file, fallback_df):
    if uploaded_file is None:
        return fallback_df
    try:
        return pd.read_csv(uploaded_file)
    except Exception:
        return fallback_df


def save_uploaded_file(uploaded_file, path):
    if uploaded_file is None:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(uploaded_file.getbuffer())




I18N = {
    "EN": {
        "controls": "Controls",
        "upload_files": "Upload dataset files",
        "save_upload": "Save uploaded files into local data/ folder",
        "apply_upload": "Apply uploads",
        "filter_client_name": "Filter client name",
        "filter_tier": "Filter tier",
        "filter_health": "Filter health",
        "sort_by": "Sort dealer table by",
        "use_foundry": "Use Foundry ChatGpt",
        "max_discount": "Max no-approval discount (%)",
        "test_tag": "Test tag",
        "no_match": "No dealers match the current filters.",
        "select_client_id": "Select client ID",
        "client": "Client",
        "name_id": "Name + ID",
        "tier": "Tier",
        "account_segment": "Account segment",
        "health": "Health",
        "account_status": "Current account status",
        "risk_score": "Risk Score",
        "risk_weighted": "0-100 weighted",
        "wallet_opp": "Wallet Opp",
        "wallet_potential": "0-100 potential",
        "tab_overview": "Overview",
        "tab_ai": "AI ChatGpt",
        "tab_risk": "Risk Radar",
        "tab_wallet": "Wallet Opportunity",
        "tab_action": "Action Impact",
        "tab_quality": "Data Quality",
        "portfolio_snapshot": "Dealer Portfolio Snapshot",
        "ai_title": "AI ChatGpt Actions + Message Drafts",
        "foundry_connected": "Connected to published KAM-Agent",
        "foundry_invalid": "Foundry response was not valid JSON. Switched to rule-based ChatGpt output.",
        "status": "Status",
        "risk_confidence": "Risk Confidence",
        "next_actions": "Next Best Actions",
        "download_report": "Download Risk+Action Report (JSON)",
        "download_actions": "Download Action Insights (CSV)",
        "reviewed_action": "Reviewed action",
        "decision": "Decision",
        "comment": "Comment",
        "log_outcome": "Log Action Outcome",
        "saved_to": "Saved to",
        "wa_draft": "WhatsApp Draft",
        "email_draft": "Email Draft",
        "open_wa": "Open WhatsApp Web",
        "email_subject": "Email Subject",
        "email_body": "Email Body",
        "open_gmail": "Open Gmail Compose",
        "risk_radar": "Risk Radar",
        "wallet_title": "Wallet Opportunity",
        "action_impact": "Action Impact",
        "total": "Total",
        "accepted": "Accepted",
        "adoption": "Adoption",
        "risk_precision": "At-risk precision",
        "data_quality": "Data Quality",
        "duplicate_names": "Duplicate names",
        "null_sku": "Null SKU tx",
        "invalid_dates": "Invalid tx dates",
        "latest_txn": "Latest tx date",
        "hero_sub": "Dealer health, account insights, and AI-generated next-best actions.",
        "best_supporters_title": "Top 3 Best Supporter Dealers",
        "support_score": "Support Score",
        "support_model_note": "Weighted by recency, sales value, order/engagement activity, sentiment, payment discipline, and risk.",
        "support_weight_panel": "Support Score Weights",
        "weight_recency": "Recency",
        "weight_monetary": "Sales Value",
        "weight_orders": "Orders",
        "weight_engagements": "Engagements",
        "weight_sentiment": "Sentiment",
        "weight_payment": "Payment Discipline",
        "weight_risk": "Low Risk",
        "weight_total": "Total Weight",
        "rank": "Rank",
        "recent_orders": "Recent Orders",
        "recent_engagements": "Recent Engagements",
    },
    "BM": {
        "controls": "Kawalan",
        "upload_files": "Muat naik fail dataset",
        "save_upload": "Simpan fail muat naik ke folder data/ tempatan",
        "apply_upload": "Guna muat naik",
        "filter_client_name": "Tapis nama klien",
        "filter_tier": "Tapis tier",
        "filter_health": "Tapis kesihatan",
        "sort_by": "Susun jadual dealer ikut",
        "use_foundry": "Guna Foundry ChatGpt",
        "max_discount": "Diskaun maks tanpa kelulusan (%)",
        "test_tag": "Tag ujian",
        "no_match": "Tiada dealer sepadan dengan penapis semasa.",
        "select_client_id": "Pilih ID klien",
        "client": "Klien",
        "name_id": "Nama + ID",
        "tier": "Tier",
        "account_segment": "Segmen akaun",
        "health": "Kesihatan",
        "account_status": "Status akaun semasa",
        "risk_score": "Skor Risiko",
        "risk_weighted": "0-100 berwajaran",
        "wallet_opp": "Peluang Wallet",
        "wallet_potential": "0-100 potensi",
        "tab_overview": "Gambaran",
        "tab_ai": "AI ChatGpt",
        "tab_risk": "Radar Risiko",
        "tab_wallet": "Peluang Wallet",
        "tab_action": "Impak Tindakan",
        "tab_quality": "Kualiti Data",
        "portfolio_snapshot": "Snapshot Portfolio Dealer",
        "ai_title": "Tindakan + Draf AI ChatGpt",
        "foundry_connected": "Berjaya sambung ke KAM-Agent",
        "foundry_invalid": "Respons Foundry tidak sah JSON. Ditukar ke output rule-based ChatGpt.",
        "status": "Status",
        "risk_confidence": "Keyakinan Risiko",
        "next_actions": "Tindakan Terbaik Seterusnya",
        "download_report": "Muat turun laporan Risiko+Tindakan (JSON)",
        "download_actions": "Muat turun insight tindakan (CSV)",
        "reviewed_action": "Tindakan disemak",
        "decision": "Keputusan",
        "comment": "Komen",
        "log_outcome": "Simpan hasil tindakan",
        "saved_to": "Disimpan ke",
        "wa_draft": "Draf WhatsApp",
        "email_draft": "Draf Email",
        "open_wa": "Buka WhatsApp Web",
        "email_subject": "Subjek Email",
        "email_body": "Isi Email",
        "open_gmail": "Buka Gmail Compose",
        "risk_radar": "Radar Risiko",
        "wallet_title": "Peluang Wallet",
        "action_impact": "Impak Tindakan",
        "total": "Jumlah",
        "accepted": "Diterima",
        "adoption": "Kadar Adopsi",
        "risk_precision": "Ketepatan at-risk",
        "data_quality": "Kualiti Data",
        "duplicate_names": "Nama duplikasi",
        "null_sku": "Transaksi SKU kosong",
        "invalid_dates": "Tarikh transaksi tidak sah",
        "latest_txn": "Tarikh transaksi terkini",
        "hero_sub": "Kesihatan dealer, insight akaun, dan tindakan terbaik dijana AI.",
        "best_supporters_title": "Top 3 Dealer Penyokong Terbaik",
        "support_score": "Skor Sokongan",
        "support_model_note": "Berwajaran mengikut recency, nilai jualan, aktiviti order/penglibatan, sentimen, disiplin bayaran, dan risiko.",
        "support_weight_panel": "Berat Skor Sokongan",
        "weight_recency": "Recency",
        "weight_monetary": "Nilai Jualan",
        "weight_orders": "Order",
        "weight_engagements": "Penglibatan",
        "weight_sentiment": "Sentimen",
        "weight_payment": "Disiplin Bayaran",
        "weight_risk": "Risiko Rendah",
        "weight_total": "Jumlah Berat",
        "rank": "Kedudukan",
        "recent_orders": "Order Terkini",
        "recent_engagements": "Penglibatan Terkini",
    },
    "CHI": {
        "controls": "\u63a7\u5236",
        "upload_files": "\u4e0a\u4f20\u6570\u636e\u6587\u4ef6",
        "save_upload": "\u5c06\u4e0a\u4f20\u6587\u4ef6\u4fdd\u5b58\u5230\u672c\u5730 data \u6587\u4ef6\u5939",
        "apply_upload": "\u5e94\u7528\u4e0a\u4f20",
        "filter_client_name": "\u7b5b\u9009\u5ba2\u6237\u540d\u79f0",
        "filter_tier": "\u7b5b\u9009\u5c42\u7ea7",
        "filter_health": "\u7b5b\u9009\u5065\u5eb7\u72b6\u6001",
        "sort_by": "\u8868\u683c\u6392\u5e8f\u65b9\u5f0f",
        "use_foundry": "\u4f7f\u7528 Foundry ChatGpt",
        "max_discount": "\u514d\u5ba1\u6279\u6700\u5927\u6298\u6263(%)",
        "test_tag": "\u6d4b\u8bd5\u6807\u7b7e",
        "no_match": "\u5f53\u524d\u7b5b\u9009\u4e0b\u6ca1\u6709\u5339\u914d\u5ba2\u6237\u3002",
        "select_client_id": "\u9009\u62e9\u5ba2\u6237ID",
        "client": "\u5ba2\u6237",
        "name_id": "\u540d\u79f0 + ID",
        "tier": "\u5c42\u7ea7",
        "account_segment": "\u8d26\u6237\u5206\u5c42",
        "health": "\u5065\u5eb7",
        "account_status": "\u5f53\u524d\u8d26\u6237\u72b6\u6001",
        "risk_score": "\u98ce\u9669\u5206\u6570",
        "risk_weighted": "0-100 \u52a0\u6743",
        "wallet_opp": "\u94b1\u5305\u673a\u4f1a",
        "wallet_potential": "0-100 \u6f5c\u529b",
        "tab_overview": "\u6982\u89c8",
        "tab_ai": "AI ChatGpt",
        "tab_risk": "\u98ce\u9669\u96f7\u8fbe",
        "tab_wallet": "\u94b1\u5305\u673a\u4f1a",
        "tab_action": "\u884c\u52a8\u5f71\u54cd",
        "tab_quality": "\u6570\u636e\u8d28\u91cf",
        "portfolio_snapshot": "\u7ecf\u9500\u5546\u7ec4\u5408\u5feb\u7167",
        "ai_title": "AI ChatGpt \u884c\u52a8\u4e0e\u8349\u7a3f",
        "foundry_connected": "\u5df2\u8fde\u63a5\u5230\u53d1\u5e03\u7684 KAM-Agent",
        "foundry_invalid": "Foundry \u8fd4\u56de\u975e JSON\uff0c\u5df2\u5207\u6362\u5230\u89c4\u5219\u7248 ChatGpt \u8f93\u51fa\u3002",
        "status": "\u72b6\u6001",
        "risk_confidence": "\u98ce\u9669\u7f6e\u4fe1\u5ea6",
        "next_actions": "\u4e0b\u4e00\u6b65\u6700\u4f73\u884c\u52a8",
        "download_report": "\u4e0b\u8f7d\u98ce\u9669+\u884c\u52a8\u62a5\u544a (JSON)",
        "download_actions": "\u4e0b\u8f7d\u884c\u52a8\u6d1e\u5bdf (CSV)",
        "reviewed_action": "\u5df2\u5ba1\u9605\u884c\u52a8",
        "decision": "\u51b3\u7b56",
        "comment": "\u5907\u6ce8",
        "log_outcome": "\u8bb0\u5f55\u884c\u52a8\u7ed3\u679c",
        "saved_to": "\u5df2\u4fdd\u5b58\u5230",
        "wa_draft": "WhatsApp \u8349\u7a3f",
        "email_draft": "\u90ae\u4ef6\u8349\u7a3f",
        "open_wa": "\u6253\u5f00 WhatsApp Web",
        "email_subject": "\u90ae\u4ef6\u4e3b\u9898",
        "email_body": "\u90ae\u4ef6\u6b63\u6587",
        "open_gmail": "\u6253\u5f00 Gmail \u5199\u4fe1",
        "risk_radar": "\u98ce\u9669\u96f7\u8fbe",
        "wallet_title": "\u94b1\u5305\u673a\u4f1a",
        "action_impact": "\u884c\u52a8\u5f71\u54cd",
        "total": "\u603b\u6570",
        "accepted": "\u5df2\u63a5\u53d7",
        "adoption": "\u91c7\u7eb3\u7387",
        "risk_precision": "\u9ad8\u98ce\u9669\u547d\u4e2d\u7387",
        "data_quality": "\u6570\u636e\u8d28\u91cf",
        "duplicate_names": "\u91cd\u590d\u540d\u79f0",
        "null_sku": "SKU \u4e3a\u7a7a\u4ea4\u6613",
        "invalid_dates": "\u65e0\u6548\u4ea4\u6613\u65e5\u671f",
        "latest_txn": "\u6700\u65b0\u4ea4\u6613\u65e5\u671f",
        "hero_sub": "\u7ecf\u9500\u5546\u5065\u5eb7\u3001\u8d26\u6237\u6d1e\u5bdf\u4e0e AI \u751f\u6210\u7684\u4e0b\u4e00\u6b65\u884c\u52a8\u3002",
        "best_supporters_title": "Top 3 \u6700\u4f73\u652f\u6301\u5ea6\u5ba2\u6237",
        "support_score": "\u652f\u6301\u5206\u6570",
        "support_model_note": "\u6309\u6d3b\u8dc3\u5ea6\u3001\u9500\u552e\u989d\u3001\u8ba2\u5355/\u4e92\u52a8\u3001\u60c5\u7eea\u3001\u4ed8\u6b3e\u7eaa\u5f8b\u548c\u98ce\u9669\u52a0\u6743\u3002",
        "support_weight_panel": "\u652f\u6301\u5206\u6570\u6743\u91cd",
        "weight_recency": "\u8fd1\u671f\u6d3b\u8dc3",
        "weight_monetary": "\u9500\u552e\u989d",
        "weight_orders": "\u8ba2\u5355",
        "weight_engagements": "\u4e92\u52a8",
        "weight_sentiment": "\u60c5\u7eea",
        "weight_payment": "\u4ed8\u6b3e\u7eaa\u5f8b",
        "weight_risk": "\u4f4e\u98ce\u9669",
        "weight_total": "\u603b\u6743\u91cd",
        "rank": "\u6392\u540d",
        "recent_orders": "\u8fd1\u671f\u8ba2\u5355",
        "recent_engagements": "\u8fd1\u671f\u4e92\u52a8",
    },
}


def tr(lang, key):
    return I18N.get(lang, I18N["EN"]).get(key, I18N["EN"].get(key, key))


def show_token_required_popup():
    st.markdown("### Foundry Access Token Required")
    st.warning("AI Agent is locked until you provide a valid access token.")
    st.markdown(
        """
**Where to open command line:**
- Windows: open **Command Prompt (CMD)** or **PowerShell**
- Mac/Linux: open **Terminal**
- Azure Portal: open **Cloud Shell (Bash)**

**Steps:**
1. Sign in: `az login`
2. Get token: `az account get-access-token --resource https://ai.azure.com`
3. Copy the full value under `accessToken`
4. Paste it into sidebar field **Foundry Access Token (required)**
5. If AI stops working after around 1 hour, repeat Step 2 and paste a new token
        """
    )
    st.code("az account get-access-token --resource https://ai.azure.com", language="bash")
    st.caption("Your token is sensitive. Do not share it in chat, screenshots, or email.")



# =========================
# App
# =========================
inject_theme()

base = load_default_data()
print(
    f"BOOT_DATA_ROWS [{BUILD_MARKER}] "
    f"dealer_map={len(base['dealer_map'])} "
    f"dealers={len(base['dealers'])} "
    f"metrics={len(base['metrics'])} "
    f"data_dir={DATA_DIR} "
    f"seed_source={SEED_SOURCE_DIR}"
)
st.caption(
    f"Build: {BUILD_MARKER} | seed_source={SEED_SOURCE_DIR} | "
    f"runtime_data={DATA_DIR} | seed_files_found={len(SEED_FILE_PATHS)} | "
    f"dealer_map_rows={len(base['dealer_map'])} | kam_map_rows={len(base.get('kam_map', pd.DataFrame()))}"
)
if base["dealer_map"].empty or base["dealers"].empty or base["metrics"].empty:
    missing_txt = ", ".join(SEED_MISSING_FILES) if SEED_MISSING_FILES else "unknown"
    st.warning(
        f"Default packaged CSV source not found (seed_source={SEED_SOURCE_DIR}). "
        f"Runtime data folder is {DATA_DIR}. "
        f"Missing files: {missing_txt}. "
        "No synthetic/minimal fallback is used. Please upload full dataset files from sidebar to continue."
    )
ui_lang = st.sidebar.selectbox("Language", ["EN", "BM", "CHI"], index=0)
manual_foundry_token = st.sidebar.text_input(
    "Foundry Access Token (required)",
    value="",
    type="password",
    help="Run: az account get-access-token --resource https://ai.azure.com and paste accessToken here",
)
if not manual_foundry_token.strip():
    if hasattr(st, "dialog"):
        @st.dialog("Access Token Required")
        def _token_gate_dialog():
            show_token_required_popup()
        _token_gate_dialog()
    else:
        show_token_required_popup()
    st.stop()

st.markdown(
    f"""
    <div class="hero-wrap">
        <div style="font-size:12px; letter-spacing:0.12em; text-transform:uppercase; opacity:0.75;">Portfolio Command Center</div>
        <h1 style="font-family:'Space Grotesk',sans-serif; margin:0;">BC2 Key Account Dashboard</h1>
        <p style="margin:0; opacity:0.85;">{tr(ui_lang, 'hero_sub')}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.header(tr(ui_lang, "controls"))

with st.sidebar.expander(tr(ui_lang, "upload_files"), expanded=False):
    up_dealer_map = st.file_uploader("dealer_map.csv", type=["csv"], key="u_dealer_map")
    up_dealers = st.file_uploader("dealers.csv", type=["csv"], key="u_dealers")
    up_metrics = st.file_uploader("dealer_metrics.csv", type=["csv"], key="u_metrics")
    up_tx = st.file_uploader("transactions.csv", type=["csv"], key="u_tx")
    up_eng = st.file_uploader("engagements.csv", type=["csv"], key="u_eng")
    up_tasks = st.file_uploader("engagement_tasks.csv", type=["csv"], key="u_tasks")
    up_products = st.file_uploader("products.csv", type=["csv"], key="u_products")

    persist = st.checkbox(tr(ui_lang, "save_upload"), value=False)
    if st.button(tr(ui_lang, "apply_upload")):
        st.session_state["apply_uploads"] = True
        st.session_state["persist_uploads"] = persist

apply_uploads = st.session_state.get("apply_uploads", False)
persist_uploads = st.session_state.get("persist_uploads", False)

if apply_uploads:
    dealer_map = try_read_upload(up_dealer_map, base["dealer_map"])
    dealers = try_read_upload(up_dealers, base["dealers"])
    metrics = try_read_upload(up_metrics, base["metrics"])
    tx = try_read_upload(up_tx, base["tx"])
    engagements = try_read_upload(up_eng, base["engagements"])
    tasks = try_read_upload(up_tasks, base["tasks"])
    products = try_read_upload(up_products, base["products"])

    if persist_uploads:
        save_uploaded_file(up_dealer_map, DATA_DIR / "dealer_map.csv")
        save_uploaded_file(up_dealers, DATA_DIR / "dealers.csv")
        save_uploaded_file(up_metrics, DATA_DIR / "dealer_metrics.csv")
        save_uploaded_file(up_tx, DATA_DIR / "transactions.csv")
        save_uploaded_file(up_eng, DATA_DIR / "engagements.csv")
        save_uploaded_file(up_tasks, DATA_DIR / "engagement_tasks.csv")
        save_uploaded_file(up_products, DATA_DIR / "products.csv")
else:
    dealer_map = base["dealer_map"]
    dealers = base["dealers"]
    metrics = base["metrics"]
    tx = base["tx"]
    engagements = base["engagements"]
    tasks = base["tasks"]
    products = base["products"]

feedback = base["feedback"]

to_datetime_if_exists(tx, "txn_date")
to_datetime_if_exists(engagements, "engagement_date")
to_datetime_if_exists(tasks, "due_date")

view = prepare_view(dealer_map, dealers, metrics, base["kam_map"])

client_name_options = ["All"] + sorted([str(x) for x in view["kam_client_name"].fillna(view["client_name"]).dropna().unique().tolist()])
selected_client_name = st.sidebar.selectbox(tr(ui_lang, "filter_client_name"), client_name_options)
selected_tier = st.sidebar.selectbox(tr(ui_lang, "filter_tier"), ["All"] + sorted([str(x) for x in view["tier"].dropna().unique().tolist()]))
selected_health = st.sidebar.selectbox(tr(ui_lang, "filter_health"), ["All"] + sorted([str(x) for x in view["health"].dropna().unique().tolist()]))
sort_by = st.sidebar.selectbox(tr(ui_lang, "sort_by"), ["client_name", "recency_days", "drop_pct", "monetary_90d"])
use_foundry = st.sidebar.toggle(tr(ui_lang, "use_foundry"), value=True)
st.sidebar.caption("Token provided: AI Agent unlocked")
language = ui_lang
max_discount_pct = st.sidebar.slider(tr(ui_lang, "max_discount"), 1, 20, 8)

filtered = view.copy()
if selected_client_name != "All":
    filtered = filtered[filtered["kam_client_name"].fillna(filtered["client_name"]).astype(str) == selected_client_name]
if selected_tier != "All":
    filtered = filtered[filtered["tier"].astype(str) == selected_tier]
if selected_health != "All":
    filtered = filtered[filtered["health"].astype(str) == selected_health]
ascending = sort_by not in ["recency_days", "monetary_90d"]
if sort_by == "drop_pct":
    ascending = True
filtered = filtered.sort_values(by=sort_by, ascending=ascending, na_position="last")
filtered["client_select_label"] = filtered["client_id"].astype(str) + " | " + filtered["client_name"].astype(str) + " | " + filtered["kam_client_name"].fillna("").astype(str)

options = filtered["client_select_label"].dropna().tolist()
if not options:
    st.warning(tr(ui_lang, "no_match"))
    st.stop()

selected_label = st.sidebar.selectbox(tr(ui_lang, "select_client_id"), options)
selected_id = selected_label.split(" | ", 1)[0]

ctx = build_context_by_id(selected_id, dealer_map, dealers, metrics, tx, engagements, tasks, products)

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    metric_card(tr(ui_lang, "client"), f"{ctx.get('client_name')} ({ctx.get('client_id')})", tr(ui_lang, "name_id"))
with c2:
    metric_card(tr(ui_lang, "tier"), ctx.get("tier", "-"), tr(ui_lang, "account_segment"))
with c3:
    metric_card(tr(ui_lang, "health"), ctx.get("health", "-"), tr(ui_lang, "account_status"))
with c4:
    metric_card(tr(ui_lang, "risk_score"), ctx.get("risk_score", "-"), tr(ui_lang, "risk_weighted"))
with c5:
    metric_card(tr(ui_lang, "wallet_opp"), ctx.get("wallet_opportunity_score", "-"), tr(ui_lang, "wallet_potential"))

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([tr(ui_lang, "tab_overview"), tr(ui_lang, "tab_ai"), tr(ui_lang, "tab_risk"), tr(ui_lang, "tab_wallet"), tr(ui_lang, "tab_action"), tr(ui_lang, "tab_quality")])

with tab1:
    st.subheader(tr(ui_lang, "portfolio_snapshot"))
    cols = ["bu", "kam_client_name", "client_name", "client_id", "tier", "health", "recency_days", "drop_pct", "monetary_90d"]
    st.dataframe(filtered[cols], use_container_width=True, height=340)

    st.markdown("### " + tr(ui_lang, "best_supporters_title"))
    st.markdown("**" + tr(ui_lang, "support_weight_panel") + "**")
    w1, w2, w3, w4 = st.columns(4)
    with w1:
        weight_recency = st.slider(tr(ui_lang, "weight_recency"), 0, 60, 20, key="support_w_recency")
        weight_sentiment = st.slider(tr(ui_lang, "weight_sentiment"), 0, 40, 10, key="support_w_sentiment")
    with w2:
        weight_monetary = st.slider(tr(ui_lang, "weight_monetary"), 0, 60, 30, key="support_w_monetary")
        weight_payment = st.slider(tr(ui_lang, "weight_payment"), 0, 40, 5, key="support_w_payment")
    with w3:
        weight_orders = st.slider(tr(ui_lang, "weight_orders"), 0, 40, 15, key="support_w_orders")
    with w4:
        weight_engagements = st.slider(tr(ui_lang, "weight_engagements"), 0, 40, 10, key="support_w_engagements")
        weight_risk = st.slider(tr(ui_lang, "weight_risk"), 0, 40, 10, key="support_w_risk")

    support_weights = {
        "recency": weight_recency,
        "monetary": weight_monetary,
        "orders": weight_orders,
        "engagements": weight_engagements,
        "sentiment": weight_sentiment,
        "payment": weight_payment,
        "risk": weight_risk,
    }
    st.caption(f"{tr(ui_lang, 'weight_total')}: {sum(support_weights.values())}")

    support_rows = []
    for _, r in filtered.iterrows():
        c = build_context_by_id(r["client_id"], dealer_map, dealers, metrics, tx, engagements, tasks, products)
        support_rows.append(
            {
                tr(ui_lang, "client"): c.get("client_name"),
                "client_id": c.get("client_id"),
                tr(ui_lang, "support_score"): calc_support_score(c, support_weights),
                tr(ui_lang, "risk_score"): c.get("risk_score"),
                tr(ui_lang, "recent_orders"): c.get("recent_order_count"),
                tr(ui_lang, "recent_engagements"): c.get("recent_engagement_count"),
                "monetary_90d": c.get("monetary_90d"),
            }
        )

    support_df = pd.DataFrame(support_rows)
    if len(support_df):
        support_df = support_df.sort_values(by=tr(ui_lang, "support_score"), ascending=False).head(3).reset_index(drop=True)
        support_df.insert(0, tr(ui_lang, "rank"), support_df.index + 1)
        st.dataframe(support_df, use_container_width=True, height=180)
        st.caption(tr(ui_lang, "support_model_note"))

with tab2:
    st.subheader(tr(ui_lang, "ai_title"))

    if use_foundry:
        try:
            out = foundry_ChatGpt(ctx, language=language, access_token=manual_foundry_token)
            st.success(tr(ui_lang, "foundry_connected"))
            st.caption(f"Foundry Response ID: {out.get('_response_id')}")
        except Exception:
            st.warning(tr(ui_lang, "foundry_invalid"))
            out = rule_based_ChatGpt(ctx, language=language)
    else:
        out = rule_based_ChatGpt(ctx, language=language)

    out = normalize_output(out)
    out = enforce_language(out, language, ctx.get("client_name", tr(ui_lang, "client")))
    out = ensure_discount_action(out, discount_pct=5)
    out = apply_discount_guardrail(out, max_discount_pct)

    for w in out.get("guardrail_warnings", []):
        st.warning(w)

    st.markdown(
        f"""
        <div class="risk-card">
            <div><b>{tr(ui_lang, "status")}:</b> {out.get('status')}</div>
            <div><b>{tr(ui_lang, "risk_confidence")}:</b> {out.get('risk_confidence', 0):.2f}</div>
            <div style="margin-top:6px;">{out.get('risk_summary', '')}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### " + tr(ui_lang, "next_actions"))
    for i, a in enumerate(out.get("next_best_actions", []), 1):
        action_card(i, a)

    report_payload = {
        "generated_at_utc": datetime.utcnow().isoformat(),
        "client_id": ctx.get("client_id"),
        "client_name": ctx.get("client_name"),
        "status": out.get("status"),
        "risk_confidence": out.get("risk_confidence"),
        "risk_summary": out.get("risk_summary"),
        "actions": out.get("next_best_actions"),
    }
    report_json = json.dumps(report_payload, ensure_ascii=False, indent=2)
    actions_df = pd.DataFrame(out.get("next_best_actions", []))

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(tr(ui_lang, "download_report"), data=report_json, file_name=f"chatgpt_report_{ctx.get('client_id')}.json", mime="application/json")
    with d2:
        st.download_button(
            tr(ui_lang, "download_actions"),
            data=actions_df.to_csv(index=False),
            file_name=f"action_insights_{ctx.get('client_id')}.csv",
            mime="text/csv",
        )

    action_options = [a.get("what", f"Action {i+1}") for i, a in enumerate(out.get("next_best_actions", []))]
    selected_action = st.selectbox(tr(ui_lang, "reviewed_action"), action_options)
    decision = st.radio(tr(ui_lang, "decision"), ["accepted", "rejected"], horizontal=True)
    comment = st.text_input(tr(ui_lang, "comment"))
    if st.button(tr(ui_lang, "log_outcome")):
        log_action_feedback(ctx["client_id"], selected_action, decision, comment)
        st.success(f"{tr(ui_lang, 'saved_to')} {FEEDBACK_FILE}")

    cwa, cem = st.columns(2)
    wa_text = out.get("draft_whatsapp", "")
    em_subject = out.get("draft_email_subject", "")
    em_body = out.get("draft_email_body", "")

    with cwa:
        st.markdown("### " + tr(ui_lang, "wa_draft"))
        st.text_area("WhatsApp", value=wa_text, height=180)
        st.link_button(tr(ui_lang, "open_wa"), f"https://wa.me/?text={quote(wa_text)}")

    with cem:
        st.markdown("### " + tr(ui_lang, "email_draft"))
        st.text_input(tr(ui_lang, "email_subject"), value=em_subject)
        st.text_area(tr(ui_lang, "email_body"), value=em_body, height=180)
        gmail_link = f"https://mail.google.com/mail/?view=cm&fs=1&su={quote(em_subject)}&body={quote(em_body)}"
        st.link_button(tr(ui_lang, "open_gmail"), gmail_link)

with tab3:
    st.subheader(tr(ui_lang, "risk_radar"))
    q_rows = []
    for _, r in filtered.iterrows():
        c = build_context_by_id(r["client_id"], dealer_map, dealers, metrics, tx, engagements, tasks, products)
        q_rows.append({
            "client_name": c["client_name"],
            "client_id": c["client_id"],
            "tier": c.get("tier"),
            "health": c.get("health"),
            "risk_score": c.get("risk_score"),
            "monetary_90d": _safe_float(c.get("monetary_90d")),
        })
    q = pd.DataFrame(q_rows)
    if len(q):
        q = q.sort_values("risk_score", ascending=False)

    st.dataframe(q.head(15), use_container_width=True)

    if len(q):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Top Risk Scores")
            st.bar_chart(q.head(10).set_index("client_name")[["risk_score"]])
        with c2:
            st.markdown("#### Risk by Health")
            health_risk = q.groupby("health", dropna=False)["risk_score"].mean().sort_values(ascending=False)
            st.bar_chart(health_risk)

        c3, c4 = st.columns(2)
        with c3:
            st.markdown("#### Risk by Tier")
            tier_risk = q.groupby("tier", dropna=False)["risk_score"].mean().sort_values(ascending=False)
            st.bar_chart(tier_risk)
        with c4:
            st.markdown("#### Risk vs Revenue")
            scatter = q[["client_name", "risk_score", "monetary_90d"]].set_index("client_name")
            st.scatter_chart(scatter)

        st.markdown("### AI Risk Insights")
        for msg in build_risk_radar_insights(q):
            st.markdown(f"- {msg}")

with tab4:
    st.subheader(tr(ui_lang, "wallet_title"))
    q_rows = []
    for _, r in filtered.iterrows():
        c = build_context_by_id(r["client_id"], dealer_map, dealers, metrics, tx, engagements, tasks, products)
        q_rows.append({
            "client_name": c["client_name"],
            "client_id": c["client_id"],
            "wallet_opportunity_score": c.get("wallet_opportunity_score"),
            "cross_sell_gaps": ", ".join(c.get("cross_sell_gaps", [])),
        })
    oq = pd.DataFrame(q_rows)
    if len(oq):
        oq = oq.sort_values("wallet_opportunity_score", ascending=False)
    st.dataframe(oq.head(15), use_container_width=True)

with tab5:
    st.subheader(tr(ui_lang, "action_impact"))
    fb_live = pd.read_csv(FEEDBACK_FILE) if FEEDBACK_FILE.exists() else pd.DataFrame()
    k = action_impact_metrics(fb_live, metrics)
    x1, x2, x3, x4 = st.columns(4)
    x1.metric(tr(ui_lang, "total"), k["total"])
    x2.metric(tr(ui_lang, "accepted"), k["accepted"])
    x3.metric(tr(ui_lang, "adoption"), f"{k['adoption']:.2f}%")
    x4.metric(tr(ui_lang, "risk_precision"), f"{k['risk_precision']:.2f}%")

    if len(fb_live):
        st.dataframe(fb_live.tail(50), use_container_width=True)

with tab6:
    st.subheader(tr(ui_lang, "data_quality"))
    dq = data_quality_summary(dealers, tx)
    y1, y2, y3, y4 = st.columns(4)
    y1.metric(tr(ui_lang, "duplicate_names"), dq["duplicate_names"])
    y2.metric(tr(ui_lang, "null_sku"), dq["null_sku"])
    y3.metric(tr(ui_lang, "invalid_dates"), dq["invalid_txn_dates"])
    y4.metric(tr(ui_lang, "latest_txn"), dq["latest_txn_date"])

st.caption(f"Feedback records are stored in: {FEEDBACK_FILE}")
