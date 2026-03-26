import json
import html
import re
import shutil
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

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
ACTION_CENTER_FILE = preferred_dataset_path(DATA_DIR, "action_center_queue")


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
  position: relative;
  overflow: hidden;
  padding: 24px 26px 22px 26px;
  border-radius: 22px;
  background: var(--hero-bg);
  border: 1px solid var(--card-border);
  margin-bottom: 16px;
  box-shadow: 0 16px 34px rgba(15, 23, 42, 0.12);
}

.hero-wrap::before {
  content: "";
  position: absolute;
  top: -48px;
  right: -38px;
  width: 260px;
  height: 180px;
  border-radius: 999px;
  background: radial-gradient(circle at center, rgba(56, 189, 248, 0.28), rgba(56, 189, 248, 0));
  pointer-events: none;
}

.hero-topline {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 6px;
}

.hero-kicker {
  font-size: 12px;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  opacity: 0.8;
  font-weight: 700;
}

.hero-chip {
  font-size: 12px;
  padding: 5px 10px;
  border-radius: 999px;
  border: 1px solid rgba(148, 163, 184, 0.44);
  background: rgba(2, 132, 199, 0.16);
  color: #e0f2fe;
  font-weight: 700;
}

.hero-title {
  font-family: "Space Grotesk", sans-serif;
  margin: 0;
  font-size: clamp(34px, 4vw, 54px);
  line-height: 1.08;
  letter-spacing: -0.01em;
}

.hero-sub {
  margin: 8px 0 0 0;
  max-width: 820px;
  font-size: 24px;
  opacity: 0.9;
}

.hero-meta {
  margin-top: 12px;
  font-size: 12px;
  opacity: 0.72;
  line-height: 1.35;
}

.metric-card, .risk-card, .action-card {
  border: 1px solid var(--card-border);
  background: var(--card-bg);
  color: var(--text-main);
}

.metric-card {
  position: relative;
  overflow: hidden;
  padding: 14px 16px;
  border-radius: 16px;
  min-height: 118px;
  box-shadow: 0 10px 20px rgba(15, 23, 42, 0.14);
  border-top-width: 3px;
}

.metric-card::before {
  content: "";
  position: absolute;
  width: 116px;
  height: 116px;
  border-radius: 999px;
  opacity: 0.9;
  pointer-events: none;
}

.metric-card::after {
  content: "";
  position: absolute;
  width: 52px;
  height: 3px;
  border-radius: 999px;
  pointer-events: none;
}

.metric-card.mc-client {
  border-color: rgba(56, 189, 248, 0.48);
  box-shadow: 0 10px 20px rgba(56, 189, 248, 0.14);
}
.metric-card.mc-client::before {
  top: -24px;
  right: -14px;
  background: radial-gradient(circle at center, rgba(56, 189, 248, 0.32), rgba(56, 189, 248, 0));
}
.metric-card.mc-client::after {
  top: 10px;
  right: 12px;
  background: linear-gradient(90deg, rgba(56, 189, 248, 0), rgba(56, 189, 248, 0.92));
}

.metric-card.mc-tier {
  border-color: rgba(251, 191, 36, 0.46);
  box-shadow: 0 10px 20px rgba(251, 191, 36, 0.14);
}
.metric-card.mc-tier::before {
  bottom: -30px;
  right: -18px;
  background: radial-gradient(circle at center, rgba(250, 204, 21, 0.28), rgba(250, 204, 21, 0));
}
.metric-card.mc-tier::after {
  bottom: 10px;
  left: 14px;
  background: linear-gradient(90deg, rgba(251, 191, 36, 0), rgba(251, 191, 36, 0.92));
}

.metric-card.mc-health {
  border-color: rgba(248, 113, 113, 0.5);
  box-shadow: 0 10px 20px rgba(248, 113, 113, 0.16);
}
.metric-card.mc-health::before {
  top: -26px;
  left: -18px;
  background: radial-gradient(circle at center, rgba(248, 113, 113, 0.3), rgba(248, 113, 113, 0));
}
.metric-card.mc-health::after {
  top: 10px;
  left: 12px;
  background: linear-gradient(90deg, rgba(248, 113, 113, 0), rgba(248, 113, 113, 0.92));
}

.metric-card.mc-risk {
  border-color: rgba(129, 140, 248, 0.46);
  box-shadow: 0 10px 20px rgba(129, 140, 248, 0.14);
}
.metric-card.mc-risk::before {
  top: 12px;
  right: -36px;
  background: radial-gradient(circle at center, rgba(129, 140, 248, 0.3), rgba(129, 140, 248, 0));
}
.metric-card.mc-risk::after {
  top: 10px;
  right: 12px;
  background: linear-gradient(90deg, rgba(129, 140, 248, 0), rgba(129, 140, 248, 0.9));
}

.metric-card.mc-wallet {
  border-color: rgba(74, 222, 128, 0.48);
  box-shadow: 0 10px 20px rgba(74, 222, 128, 0.14);
}
.metric-card.mc-wallet::before {
  bottom: -28px;
  left: -16px;
  background: radial-gradient(circle at center, rgba(74, 222, 128, 0.28), rgba(74, 222, 128, 0));
}
.metric-card.mc-wallet::after {
  bottom: 10px;
  right: 12px;
  background: linear-gradient(90deg, rgba(74, 222, 128, 0), rgba(74, 222, 128, 0.9));
  pointer-events: none;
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

div[class*="st-key-accept_btn_shell_"] .stButton > button {
  background: #dcfce7 !important;
  color: #14532d !important;
  border: 1px solid #86efac !important;
}

div[class*="st-key-accept_btn_shell_"] .stButton > button:hover {
  background: #bbf7d0 !important;
  border: 1px solid #4ade80 !important;
}

div[class*="st-key-reject_btn_shell_"] .stButton > button,
.st-key-close_response_shell .stButton > button {
  background: #fee2e2 !important;
  color: #7f1d1d !important;
  border: 1px solid #fca5a5 !important;
}

div[class*="st-key-reject_btn_shell_"] .stButton > button:hover,
.st-key-close_response_shell .stButton > button:hover {
  background: #fecaca !important;
  border: 1px solid #f87171 !important;
}

.st-key-ai_chat_actions div[class*="st-key-accept_btn_shell_"] .stButton > button {
  background: #dcfce7 !important;
  color: #14532d !important;
  border: 1px solid #86efac !important;
  box-shadow: 0 1px 2px rgba(34, 197, 94, 0.15) !important;
}

.st-key-ai_chat_actions div[class*="st-key-reject_btn_shell_"] .stButton > button {
  background: #fee2e2 !important;
  color: #7f1d1d !important;
  border: 1px solid #fca5a5 !important;
  box-shadow: 0 1px 2px rgba(239, 68, 68, 0.14) !important;
}

.st-key-close_response_shell .stButton > button {
  background: #fee2e2 !important;
  color: #7f1d1d !important;
  border: 1px solid #fca5a5 !important;
  box-shadow: 0 1px 2px rgba(239, 68, 68, 0.14) !important;
}

.st-key-manager_focus_shell,
.st-key-ai_chat_shell,
.st-key-action_center_shell,
.st-key-compare_shell {
  border: 1px solid rgba(148, 163, 184, 0.38);
  border-radius: 18px;
  padding: 16px 16px 12px 16px;
  margin: 8px 0 14px 0;
}

.st-key-manager_focus_shell {
  border-color: rgba(56, 189, 248, 0.52);
  border-top: 4px solid rgba(14, 165, 233, 0.95);
  background: linear-gradient(150deg, rgba(8, 47, 73, 0.58), rgba(15, 23, 42, 0.6));
  box-shadow: 0 14px 28px rgba(14, 165, 233, 0.14);
}

.st-key-ai_chat_shell {
  border-color: rgba(96, 165, 250, 0.52);
  border-top: 4px solid rgba(37, 99, 235, 0.95);
  background: linear-gradient(150deg, rgba(30, 58, 138, 0.54), rgba(30, 41, 59, 0.58));
  box-shadow: 0 14px 28px rgba(59, 130, 246, 0.14);
}

.st-key-action_center_shell {
  border-color: rgba(74, 222, 128, 0.5);
  border-top: 4px solid rgba(22, 163, 74, 0.95);
  background: linear-gradient(150deg, rgba(6, 78, 59, 0.5), rgba(15, 23, 42, 0.58));
  box-shadow: 0 14px 28px rgba(34, 197, 94, 0.14);
}

.st-key-compare_shell {
  border-color: rgba(251, 191, 36, 0.55);
  border-top: 4px solid rgba(245, 158, 11, 0.95);
  background: linear-gradient(150deg, rgba(120, 53, 15, 0.45), rgba(15, 23, 42, 0.58));
  box-shadow: 0 14px 28px rgba(251, 191, 36, 0.14);
}

.manager-shell-title,
.action-center-title {
  font-family: "Space Grotesk", sans-serif;
  font-size: 22px;
  font-weight: 700;
  margin: 0 0 8px 0;
}

.chat-shell-title {
  font-family: "Space Grotesk", sans-serif;
  font-size: 22px;
  font-weight: 700;
  margin: 0 0 8px 0;
  letter-spacing: 0.01em;
}

.st-key-manager_focus_shell .manager-shell-title { color: #67e8f9 !important; }
.st-key-ai_chat_shell .chat-shell-title { color: #bfdbfe !important; }
.st-key-action_center_shell .action-center-title { color: #86efac !important; }

.compare-shell {
  border: 1px solid rgba(148, 163, 184, 0.36);
  border-radius: 14px;
  padding: 12px;
  background: #ffffff;
}

.compare-title {
  font-family: "Space Grotesk", sans-serif;
  font-size: 21px;
  font-weight: 700;
  margin-bottom: 4px;
}

.compare-subtitle {
  font-size: 13px;
  opacity: 0.85;
  margin-bottom: 10px;
}

.compare-table-wrap {
  overflow-x: auto;
}

.compare-table {
  width: 100%;
  border-collapse: collapse;
}

.compare-table th,
.compare-table td {
  border: 1px solid rgba(148, 163, 184, 0.34);
  padding: 10px 12px;
  text-align: left;
  vertical-align: top;
  background: #ffffff;
}

.compare-table thead th {
  background: #e8f0fb;
  font-weight: 700;
}

.compare-table tbody tr:nth-child(even) td {
  background: #f8fbff;
}

.manager-inline-shell {
  border: 1px solid rgba(148, 163, 184, 0.34);
  border-radius: 14px;
  padding: 12px;
  margin: 8px 0 12px 0;
  background: #ffffff;
}

.manager-inline-title {
  font-family: "Space Grotesk", sans-serif;
  font-size: 21px;
  font-weight: 700;
  margin-bottom: 4px;
}

.manager-inline-subtitle {
  font-size: 13px;
  opacity: 0.85;
  margin-bottom: 10px;
}

.manager-inline-table-wrap {
  overflow-x: auto;
}

.manager-inline-table {
  width: 100%;
  border-collapse: collapse;
}

.manager-inline-table th,
.manager-inline-table td {
  border: 1px solid rgba(148, 163, 184, 0.34);
  padding: 10px 12px;
  text-align: left;
  vertical-align: top;
  background: #ffffff;
}

.manager-inline-table thead th {
  background: #e8f0fb;
  font-weight: 700;
}

.manager-inline-table tbody tr:nth-child(even) td {
  background: #f8fbff;
}

.portfolio-html-shell {
  border: 1px solid rgba(148, 163, 184, 0.34);
  border-radius: 14px;
  padding: 10px 12px;
  margin: 8px 0 12px 0;
  background: rgba(15, 23, 42, 0.26);
}

.portfolio-html-title {
  font-family: "Space Grotesk", sans-serif;
  font-size: 18px;
  font-weight: 700;
  margin: 0 0 8px 0;
}

.portfolio-html-wrap {
  overflow-x: auto;
}

.portfolio-html-table {
  width: 100%;
  border-collapse: collapse;
}

.portfolio-html-table th,
.portfolio-html-table td {
  border: 1px solid rgba(148, 163, 184, 0.3);
  padding: 8px 10px;
  text-align: left;
  vertical-align: top;
  font-size: 13px;
}

.portfolio-html-table thead th {
  background: rgba(59, 130, 246, 0.16);
  font-weight: 700;
}

.portfolio-html-table tbody tr:nth-child(even) td {
  background: rgba(148, 163, 184, 0.08);
}

.chat-shell-subtitle {
  padding: 12px 14px;
  border-radius: 12px;
  background: rgba(148, 163, 184, 0.17);
  border: 1px solid rgba(148, 163, 184, 0.45);
  font-size: 16px;
  margin-bottom: 8px;
}

.st-key-ai_suggest_grid .stButton > button {
  min-height: 94px;
  border-radius: 14px !important;
  white-space: normal !important;
  line-height: 1.35 !important;
  font-size: 15px !important;
  text-align: left !important;
  justify-content: flex-start !important;
  align-items: flex-start !important;
  padding: 10px 12px !important;
  background: rgba(15, 23, 42, 0.72) !important;
  border: 1px solid rgba(148, 163, 184, 0.55) !important;
}

.st-key-ai_suggest_grid .stButton > button > div,
.st-key-ai_suggest_grid .stButton > button p,
.st-key-ai_suggest_grid .stButton > button span {
  text-align: left !important;
  margin: 0 !important;
}

.st-key-ai_chat_actions .stButton > button {
  border-radius: 12px !important;
  min-height: 46px;
  font-weight: 700 !important;
}

.st-key-ai_prompt_area textarea {
  border-radius: 14px !important;
}

.chat-bubble-user,
.chat-bubble-ai {
  border: 1px solid rgba(148, 163, 184, 0.38);
  border-radius: 12px;
  padding: 10px 12px;
  margin-bottom: 8px;
}

.st-key-ai_chat_transcript {
  margin-top: 10px;
  padding-top: 10px;
  border-top: 1px solid rgba(148, 163, 184, 0.35);
}

.st-key-ai_chat_scroll {
  max-height: 460px;
  overflow-y: auto;
  overflow-x: hidden;
  padding-right: 6px;
}

.st-key-ai_chat_scroll::-webkit-scrollbar {
  width: 8px;
}

.st-key-ai_chat_scroll::-webkit-scrollbar-thumb {
  background: rgba(100, 116, 139, 0.55);
  border-radius: 999px;
}

.chat-bubble-user {
  background: rgba(14, 165, 233, 0.16);
}

.chat-bubble-ai {
  background: rgba(148, 163, 184, 0.13);
}

div[class*="st-key-explainer_safe_card_"] {
  border: 1px solid rgba(148, 163, 184, 0.38);
  border-radius: 12px;
  padding: 10px 12px;
  margin-bottom: 8px;
  background: rgba(148, 163, 184, 0.13);
}

div[class*="st-key-explainer_safe_card_"] pre {
  white-space: pre-wrap !important;
  word-break: break-word !important;
  overflow-x: hidden !important;
  margin: 0 !important;
  font-family: "Manrope", sans-serif !important;
  font-size: 16px !important;
  line-height: 1.55 !important;
}

.queue-card {
  border: 1px solid rgba(148, 163, 184, 0.42);
  border-radius: 14px;
  padding: 12px 14px;
  margin-bottom: 10px;
  background: rgba(15, 23, 42, 0.34);
}

div[class*="st-key-queue_item_shell_"] {
  border: 1px solid rgba(148, 163, 184, 0.42);
  border-radius: 14px;
  padding: 12px 14px;
  margin-bottom: 10px;
  background: rgba(15, 23, 42, 0.34);
}

.queue-title {
  font-weight: 700;
  margin-bottom: 8px;
  line-height: 1.35;
}

.queue-meta {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px 14px;
  font-size: 13px;
}

.queue-meta b {
  opacity: 0.8;
}

.status-pill {
  display: inline-block;
  padding: 2px 10px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 700;
  text-transform: capitalize;
}

.status-open { background: rgba(56, 189, 248, 0.2); border: 1px solid rgba(56, 189, 248, 0.55); }
.status-in_progress { background: rgba(250, 204, 21, 0.2); border: 1px solid rgba(250, 204, 21, 0.55); }
.status-done { background: rgba(34, 197, 94, 0.2); border: 1px solid rgba(34, 197, 94, 0.55); }
.status-cancelled { background: rgba(148, 163, 184, 0.2); border: 1px solid rgba(148, 163, 184, 0.55); }

.confidence-pill {
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 700;
}

.confidence-high {
  background: rgba(34, 197, 94, 0.24);
  border: 1px solid rgba(34, 197, 94, 0.65);
  color: #22c55e;
}

.confidence-mid {
  background: rgba(250, 204, 21, 0.24);
  border: 1px solid rgba(250, 204, 21, 0.65);
  color: #facc15;
}

.confidence-low {
  background: rgba(248, 113, 113, 0.24);
  border: 1px solid rgba(248, 113, 113, 0.65);
  color: #f87171;
}

.st-key-wa_draft_shell,
.st-key-email_draft_shell {
  border: 1px solid rgba(148, 163, 184, 0.34);
  border-radius: 14px;
  padding: 10px 12px 12px 12px;
  background: rgba(15, 23, 42, 0.26);
}

.draft-title {
  display: flex;
  align-items: center;
  gap: 8px;
  font-family: "Space Grotesk", sans-serif;
  font-size: 22px;
  font-weight: 700;
  margin: 0 0 8px 0;
}

.draft-icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 26px;
  height: 26px;
  border-radius: 999px;
  font-size: 14px;
  font-weight: 800;
}

.draft-icon.wa {
  background: rgba(34, 197, 94, 0.2);
  border: 1px solid rgba(34, 197, 94, 0.6);
  color: #22c55e;
}

.draft-icon.gmail {
  background: rgba(239, 68, 68, 0.2);
  border: 1px solid rgba(239, 68, 68, 0.6);
  color: #ef4444;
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
    --bg-main: linear-gradient(180deg, #f5f8fc, #eef3f9);
    --bg-radial-a: rgba(37, 99, 235, 0.08);
    --bg-radial-b: rgba(8, 145, 178, 0.08);
    --text-main: #0f172a;
    --sidebar-bg: #eef2f7;
    --card-bg: #ffffff;
    --card-border: #d8e2ee;
    --hero-bg: linear-gradient(130deg, #ffffff, #f6faff);
  }

  .stApp {
    background:
      radial-gradient(1200px 500px at 10% -10%, var(--bg-radial-a), transparent 60%),
      radial-gradient(900px 450px at 90% -15%, var(--bg-radial-b), transparent 60%),
      var(--bg-main) !important;
  }

  [data-testid="stHeader"] {
    background: #f5f8fc !important;
    border-bottom: 1px solid #dbe5f1 !important;
  }

  .stButton > button,
  .stDownloadButton > button,
  .stLinkButton > a {
    background: #f8fbff !important;
    color: #0f172a !important;
    border: 1px solid #c8d6e6 !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.06) !important;
  }

  .stButton > button:hover,
  .stDownloadButton > button:hover,
  .stLinkButton > a:hover {
    background: #edf4fb !important;
    border-color: #9db7d3 !important;
  }

  .st-key-ai_chat_actions .stButton > button {
    background: linear-gradient(135deg, #1d4ed8, #2563eb) !important;
    color: #ffffff !important;
    border: 1px solid #1d4ed8 !important;
    box-shadow: 0 8px 18px rgba(37, 99, 235, 0.24) !important;
  }

  .st-key-ai_chat_actions .stButton > button:hover {
    background: linear-gradient(135deg, #1e40af, #1d4ed8) !important;
    border-color: #1e40af !important;
  }

  .hero-wrap {
    background: var(--hero-bg) !important;
    border: 1px solid #d8e2ee !important;
    box-shadow: 0 12px 28px rgba(15, 23, 42, 0.08);
  }

  .hero-wrap::before {
    background: radial-gradient(circle at center, rgba(37, 99, 235, 0.2), rgba(37, 99, 235, 0));
  }

  .hero-kicker {
    color: #1e3a8a !important;
  }

  .hero-chip {
    border: 1px solid #bfd2ef !important;
    background: #e8f2ff !important;
    color: #1e3a8a !important;
  }

  .hero-title {
    color: #0b1f44 !important;
  }

  .hero-sub,
  .hero-meta {
    color: #334155 !important;
  }

  .metric-card, .risk-card, .action-card {
    background: #ffffff !important;
    border: 1px solid #d8e2ee !important;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
  }

  .metric-card::before {
    background: radial-gradient(circle at center, rgba(37, 99, 235, 0.18), rgba(37, 99, 235, 0));
  }

  .metric-card::after {
    background: linear-gradient(90deg, rgba(37, 99, 235, 0.0), rgba(37, 99, 235, 0.75));
  }

  .metric-card.mc-client {
    border-color: #9cccf0 !important;
    box-shadow: 0 6px 14px rgba(56, 189, 248, 0.14) !important;
  }
  .metric-card.mc-client::before {
    background: radial-gradient(circle at center, rgba(56, 189, 248, 0.2), rgba(56, 189, 248, 0)) !important;
  }
  .metric-card.mc-client::after {
    background: linear-gradient(90deg, rgba(56, 189, 248, 0), rgba(56, 189, 248, 0.82)) !important;
  }

  .metric-card.mc-tier {
    border-color: #f2cf8e !important;
    box-shadow: 0 6px 14px rgba(251, 191, 36, 0.14) !important;
  }
  .metric-card.mc-tier::before {
    background: radial-gradient(circle at center, rgba(250, 204, 21, 0.2), rgba(250, 204, 21, 0)) !important;
  }
  .metric-card.mc-tier::after {
    background: linear-gradient(90deg, rgba(251, 191, 36, 0), rgba(251, 191, 36, 0.82)) !important;
  }

  .metric-card.mc-health {
    border-color: #efb0b0 !important;
    box-shadow: 0 6px 14px rgba(248, 113, 113, 0.14) !important;
  }
  .metric-card.mc-health::before {
    background: radial-gradient(circle at center, rgba(248, 113, 113, 0.2), rgba(248, 113, 113, 0)) !important;
  }
  .metric-card.mc-health::after {
    background: linear-gradient(90deg, rgba(248, 113, 113, 0), rgba(248, 113, 113, 0.8)) !important;
  }

  .metric-card.mc-risk {
    border-color: #b9c1fb !important;
    box-shadow: 0 6px 14px rgba(129, 140, 248, 0.14) !important;
  }
  .metric-card.mc-risk::before {
    background: radial-gradient(circle at center, rgba(129, 140, 248, 0.2), rgba(129, 140, 248, 0)) !important;
  }
  .metric-card.mc-risk::after {
    background: linear-gradient(90deg, rgba(129, 140, 248, 0), rgba(129, 140, 248, 0.82)) !important;
  }

  .metric-card.mc-wallet {
    border-color: #a7dfbc !important;
    box-shadow: 0 6px 14px rgba(74, 222, 128, 0.14) !important;
  }
  .metric-card.mc-wallet::before {
    background: radial-gradient(circle at center, rgba(74, 222, 128, 0.2), rgba(74, 222, 128, 0)) !important;
  }
  .metric-card.mc-wallet::after {
    background: linear-gradient(90deg, rgba(74, 222, 128, 0), rgba(74, 222, 128, 0.82)) !important;
  }

  .st-key-manager_focus_shell,
  .st-key-ai_chat_shell,
  .st-key-action_center_shell,
  .st-key-compare_shell {
    box-shadow: 0 14px 28px rgba(15, 23, 42, 0.08);
  }

  .st-key-manager_focus_shell {
    background: linear-gradient(180deg, #f7fbff, #eef6ff) !important;
    border: 1px solid #9dc8ea !important;
    border-top: 4px solid #0284c7 !important;
  }

  .st-key-ai_chat_shell {
    background: linear-gradient(180deg, #f8faff, #eef2ff) !important;
    border: 1px solid #b5c8f7 !important;
    border-top: 4px solid #2563eb !important;
  }

  .st-key-action_center_shell {
    background: linear-gradient(180deg, #f6fcf8, #edf9f1) !important;
    border: 1px solid #abd8bc !important;
    border-top: 4px solid #16a34a !important;
  }

  .st-key-compare_shell {
    background: linear-gradient(180deg, #fffaf0, #fff5e6) !important;
    border: 1px solid #f3d8a6 !important;
    border-top: 4px solid #d97706 !important;
  }

  .st-key-manager_focus_shell .manager-shell-title { color: #0c4a6e !important; }
  .st-key-ai_chat_shell .chat-shell-title { color: #1e3a8a !important; }
  .st-key-action_center_shell .action-center-title { color: #166534 !important; }

  .compare-shell {
    background: #ffffff !important;
    border: 1px solid #e6d4b3 !important;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
  }

  .compare-title {
    color: #7c2d12 !important;
  }

  .compare-subtitle {
    color: #475569 !important;
  }

  .compare-table th,
  .compare-table td {
    border: 1px solid #e2d6c2 !important;
    color: #0f172a !important;
  }

  .compare-table thead th {
    background: #ffedd5 !important;
  }

  .compare-table tbody tr:nth-child(even) td {
    background: #fff7ed !important;
  }

  .portfolio-html-shell {
    background: #ffffff !important;
    border: 1px solid #d7e3f0 !important;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
  }

  .portfolio-html-title {
    color: #1e3a8a !important;
  }

  .portfolio-html-table th,
  .portfolio-html-table td {
    border: 1px solid #d9e4ef !important;
    color: #0f172a !important;
  }

  .portfolio-html-table thead th {
    background: #e8f0fb !important;
  }

  .portfolio-html-table tbody tr:nth-child(even) td {
    background: #f8fbff !important;
  }

  .chat-shell-subtitle {
    background: #eef4fb !important;
    border: 1px solid #ceddec !important;
    color: #334155 !important;
  }

  .chat-bubble-user {
    background: #dbeafe !important;
    border: 1px solid #bfdbfe !important;
    color: #0f172a !important;
  }

  .chat-bubble-ai {
    background: #f1f5f9 !important;
    border: 1px solid #d6e0eb !important;
    color: #0f172a !important;
  }

  .queue-card {
    background: #ffffff !important;
    border: 1px solid #d4e0ec !important;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.06);
  }

  div[class*="st-key-queue_item_shell_"] {
    background: #ffffff !important;
    border: 1px solid #d4e0ec !important;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.06);
  }

  .st-key-wa_draft_shell,
  .st-key-email_draft_shell {
    background: #ffffff !important;
    border: 1px solid #d4e0ec !important;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
  }

  .status-open { background: #e0f2fe !important; border: 1px solid #7dd3fc !important; color: #0c4a6e !important; }
  .status-in_progress { background: #fef9c3 !important; border: 1px solid #fde68a !important; color: #713f12 !important; }
  .status-done { background: #dcfce7 !important; border: 1px solid #86efac !important; color: #14532d !important; }
  .status-cancelled { background: #f1f5f9 !important; border: 1px solid #cbd5e1 !important; color: #334155 !important; }

  .confidence-high {
    background: #dcfce7 !important;
    border: 1px solid #86efac !important;
    color: #14532d !important;
  }
  .confidence-mid {
    background: #fef9c3 !important;
    border: 1px solid #fde68a !important;
    color: #713f12 !important;
  }
  .confidence-low {
    background: #fee2e2 !important;
    border: 1px solid #fca5a5 !important;
    color: #7f1d1d !important;
  }

  .st-key-ai_suggest_grid .stButton > button {
    background: #ffffff !important;
    border: 1px solid #cddbeb !important;
    color: #0f172a !important;
  }

  .st-key-ai_suggest_grid .stButton > button:hover {
    background: #eff6ff !important;
    border-color: #93c5fd !important;
  }

  input, textarea, [data-baseweb="select"] span {
    color: #0f172a !important;
    background: #ffffff !important;
    border-color: #cbd5e1 !important;
  }

  /* Light mode: force readable selectbox/dropdown text */
  [data-baseweb="select"] *,
  [data-baseweb="select"] input {
    color: #0f172a !important;
    -webkit-text-fill-color: #0f172a !important;
  }
  [data-baseweb="select"] > div {
    background: #ffffff !important;
    border-color: #cbd5e1 !important;
  }
  div[role="listbox"],
  ul[role="listbox"] {
    background: #ffffff !important;
    border: 1px solid #cbd5e1 !important;
  }
  div[role="listbox"] [role="option"],
  ul[role="listbox"] [role="option"] {
    color: #0f172a !important;
    background: #ffffff !important;
    opacity: 1 !important;
  }
  div[role="listbox"] [role="option"][aria-selected="true"],
  ul[role="listbox"] [role="option"][aria-selected="true"] {
    background: #e8f0fb !important;
  }
  [data-baseweb="popover"],
  [data-baseweb="menu"],
  [role="menu"] {
    background: #ffffff !important;
    color: #0f172a !important;
    border: 1px solid #cbd5e1 !important;
  }
  [data-baseweb="popover"] *,
  [data-baseweb="menu"] *,
  [role="menu"] * {
    color: #0f172a !important;
    -webkit-text-fill-color: #0f172a !important;
    opacity: 1 !important;
  }
  [role="menuitem"],
  [role="option"] {
    color: #0f172a !important;
    background: #ffffff !important;
    opacity: 1 !important;
  }
  [role="menuitem"][aria-selected="true"],
  [role="option"][aria-selected="true"] {
    background: #e8f0fb !important;
  }

  div[data-testid="stDataFrame"] {
    background: #ffffff !important;
    border: 1px solid #d8e2ee !important;
    border-radius: 12px !important;
    box-shadow: 0 3px 10px rgba(15, 23, 42, 0.05);
  }

  section[data-testid="stSidebar"] {
    background: #eef2f7 !important;
    border-right: 1px solid #d7e1ec !important;
  }

  .stApp, .stApp p, .stApp li, .stMarkdown, .stText, .stCaption, .stMetricLabel, .stMetricValue,
  .stDataFrame, h1, h2, h3, h4 {
    color: #0f172a !important;
  }
}

/* Also react when Streamlit toggles theme internally */
html[data-theme="light"], body[data-theme="light"], [data-theme="light"] {
  --bg-main: linear-gradient(180deg, #f5f8fc, #eef3f9);
  --bg-radial-a: rgba(37, 99, 235, 0.08);
  --bg-radial-b: rgba(8, 145, 178, 0.08);
  --text-main: #0f172a;
  --sidebar-bg: #eef2f7;
  --card-bg: #ffffff;
  --card-border: #d8e2ee;
  --hero-bg: linear-gradient(130deg, #ffffff, #f6faff);
}
html[data-theme="light"] .stApp,
body[data-theme="light"] .stApp,
[data-theme="light"] .stApp,
html[data-base-theme="light"] .stApp,
body[data-base-theme="light"] .stApp,
[data-base-theme="light"] .stApp {
  background:
    radial-gradient(1200px 500px at 10% -10%, var(--bg-radial-a), transparent 60%),
    radial-gradient(900px 450px at 90% -15%, var(--bg-radial-b), transparent 60%),
    var(--bg-main) !important;
}
html[data-theme="light"] section[data-testid="stSidebar"],
body[data-theme="light"] section[data-testid="stSidebar"],
[data-theme="light"] section[data-testid="stSidebar"],
html[data-base-theme="light"] section[data-testid="stSidebar"],
body[data-base-theme="light"] section[data-testid="stSidebar"],
[data-base-theme="light"] section[data-testid="stSidebar"] {
  background: #eef2f7 !important;
  border-right: 1px solid #d7e1ec !important;
}

html[data-theme="light"] .st-key-manager_focus_shell,
body[data-theme="light"] .st-key-manager_focus_shell,
[data-theme="light"] .st-key-manager_focus_shell,
html[data-base-theme="light"] .st-key-manager_focus_shell,
body[data-base-theme="light"] .st-key-manager_focus_shell,
[data-base-theme="light"] .st-key-manager_focus_shell {
  background: linear-gradient(180deg, #f7fbff, #eef6ff) !important;
  border: 1px solid #9dc8ea !important;
  border-top: 4px solid #0284c7 !important;
}

html[data-theme="light"] .st-key-ai_chat_shell,
body[data-theme="light"] .st-key-ai_chat_shell,
[data-theme="light"] .st-key-ai_chat_shell,
html[data-base-theme="light"] .st-key-ai_chat_shell,
body[data-base-theme="light"] .st-key-ai_chat_shell,
[data-base-theme="light"] .st-key-ai_chat_shell {
  background: linear-gradient(180deg, #f8faff, #eef2ff) !important;
  border: 1px solid #b5c8f7 !important;
  border-top: 4px solid #2563eb !important;
}

html[data-theme="light"] .st-key-action_center_shell,
body[data-theme="light"] .st-key-action_center_shell,
[data-theme="light"] .st-key-action_center_shell,
html[data-base-theme="light"] .st-key-action_center_shell,
body[data-base-theme="light"] .st-key-action_center_shell,
[data-base-theme="light"] .st-key-action_center_shell {
  background: linear-gradient(180deg, #f6fcf8, #edf9f1) !important;
  border: 1px solid #abd8bc !important;
  border-top: 4px solid #16a34a !important;
}

html[data-theme="light"] .st-key-compare_shell,
body[data-theme="light"] .st-key-compare_shell,
[data-theme="light"] .st-key-compare_shell,
html[data-base-theme="light"] .st-key-compare_shell,
body[data-base-theme="light"] .st-key-compare_shell,
[data-base-theme="light"] .st-key-compare_shell {
  background: linear-gradient(180deg, #fffaf0, #fff5e6) !important;
  border: 1px solid #f3d8a6 !important;
  border-top: 4px solid #d97706 !important;
}

html[data-theme="light"] .st-key-manager_focus_shell .manager-shell-title,
body[data-theme="light"] .st-key-manager_focus_shell .manager-shell-title,
[data-theme="light"] .st-key-manager_focus_shell .manager-shell-title,
html[data-base-theme="light"] .st-key-manager_focus_shell .manager-shell-title,
body[data-base-theme="light"] .st-key-manager_focus_shell .manager-shell-title,
[data-base-theme="light"] .st-key-manager_focus_shell .manager-shell-title {
  color: #0c4a6e !important;
}

html[data-theme="light"] .st-key-ai_chat_shell .chat-shell-title,
body[data-theme="light"] .st-key-ai_chat_shell .chat-shell-title,
[data-theme="light"] .st-key-ai_chat_shell .chat-shell-title,
html[data-base-theme="light"] .st-key-ai_chat_shell .chat-shell-title,
body[data-base-theme="light"] .st-key-ai_chat_shell .chat-shell-title,
[data-base-theme="light"] .st-key-ai_chat_shell .chat-shell-title {
  color: #1e3a8a !important;
}

html[data-theme="light"] .st-key-action_center_shell .action-center-title,
body[data-theme="light"] .st-key-action_center_shell .action-center-title,
[data-theme="light"] .st-key-action_center_shell .action-center-title,
html[data-base-theme="light"] .st-key-action_center_shell .action-center-title,
body[data-base-theme="light"] .st-key-action_center_shell .action-center-title,
[data-base-theme="light"] .st-key-action_center_shell .action-center-title {
  color: #166534 !important;
}

html[data-theme="light"] .compare-shell,
body[data-theme="light"] .compare-shell,
[data-theme="light"] .compare-shell,
html[data-base-theme="light"] .compare-shell,
body[data-base-theme="light"] .compare-shell,
[data-base-theme="light"] .compare-shell {
  background: #ffffff !important;
  border: 1px solid #e6d4b3 !important;
}

html[data-theme="light"] .compare-table th,
html[data-theme="light"] .compare-table td,
body[data-theme="light"] .compare-table th,
body[data-theme="light"] .compare-table td,
[data-theme="light"] .compare-table th,
[data-theme="light"] .compare-table td,
html[data-base-theme="light"] .compare-table th,
html[data-base-theme="light"] .compare-table td,
body[data-base-theme="light"] .compare-table th,
body[data-base-theme="light"] .compare-table td,
[data-base-theme="light"] .compare-table th,
[data-base-theme="light"] .compare-table td {
  border: 1px solid #e2d6c2 !important;
  color: #0f172a !important;
}

html[data-theme="light"] .compare-table thead th,
body[data-theme="light"] .compare-table thead th,
[data-theme="light"] .compare-table thead th,
html[data-base-theme="light"] .compare-table thead th,
body[data-base-theme="light"] .compare-table thead th,
[data-base-theme="light"] .compare-table thead th {
  background: #ffedd5 !important;
}

html[data-theme="light"] .manager-inline-shell,
body[data-theme="light"] .manager-inline-shell,
[data-theme="light"] .manager-inline-shell,
html[data-base-theme="light"] .manager-inline-shell,
body[data-base-theme="light"] .manager-inline-shell,
[data-base-theme="light"] .manager-inline-shell {
  background: #ffffff !important;
  border: 1px solid #d7e3f0 !important;
}

html[data-theme="light"] .manager-inline-title,
body[data-theme="light"] .manager-inline-title,
[data-theme="light"] .manager-inline-title,
html[data-base-theme="light"] .manager-inline-title,
body[data-base-theme="light"] .manager-inline-title,
[data-base-theme="light"] .manager-inline-title {
  color: #1e3a8a !important;
}

html[data-theme="light"] .manager-inline-table th,
html[data-theme="light"] .manager-inline-table td,
body[data-theme="light"] .manager-inline-table th,
body[data-theme="light"] .manager-inline-table td,
[data-theme="light"] .manager-inline-table th,
[data-theme="light"] .manager-inline-table td,
html[data-base-theme="light"] .manager-inline-table th,
html[data-base-theme="light"] .manager-inline-table td,
body[data-base-theme="light"] .manager-inline-table th,
body[data-base-theme="light"] .manager-inline-table td,
[data-base-theme="light"] .manager-inline-table th,
[data-base-theme="light"] .manager-inline-table td {
  border: 1px solid #d9e4ef !important;
  color: #0f172a !important;
}

html[data-theme="light"] .manager-inline-table thead th,
body[data-theme="light"] .manager-inline-table thead th,
[data-theme="light"] .manager-inline-table thead th,
html[data-base-theme="light"] .manager-inline-table thead th,
body[data-base-theme="light"] .manager-inline-table thead th,
[data-base-theme="light"] .manager-inline-table thead th {
  background: #e8f0fb !important;
}

/* Explicit light-theme overrides for select dropdowns in portal layers */
html[data-theme="light"] [data-baseweb="select"] *,
body[data-theme="light"] [data-baseweb="select"] *,
[data-theme="light"] [data-baseweb="select"] *,
html[data-base-theme="light"] [data-baseweb="select"] *,
body[data-base-theme="light"] [data-baseweb="select"] *,
[data-base-theme="light"] [data-baseweb="select"] * {
  color: #0f172a !important;
  -webkit-text-fill-color: #0f172a !important;
}
html[data-theme="light"] div[role="listbox"],
body[data-theme="light"] div[role="listbox"],
[data-theme="light"] div[role="listbox"],
html[data-base-theme="light"] div[role="listbox"],
body[data-base-theme="light"] div[role="listbox"],
[data-base-theme="light"] div[role="listbox"],
html[data-theme="light"] ul[role="listbox"],
body[data-theme="light"] ul[role="listbox"],
[data-theme="light"] ul[role="listbox"],
html[data-base-theme="light"] ul[role="listbox"],
body[data-base-theme="light"] ul[role="listbox"],
[data-base-theme="light"] ul[role="listbox"] {
  background: #ffffff !important;
  border: 1px solid #cbd5e1 !important;
}
html[data-theme="light"] div[role="listbox"] [role="option"],
body[data-theme="light"] div[role="listbox"] [role="option"],
[data-theme="light"] div[role="listbox"] [role="option"],
html[data-base-theme="light"] div[role="listbox"] [role="option"],
body[data-base-theme="light"] div[role="listbox"] [role="option"],
[data-base-theme="light"] div[role="listbox"] [role="option"],
html[data-theme="light"] ul[role="listbox"] [role="option"],
body[data-theme="light"] ul[role="listbox"] [role="option"],
[data-theme="light"] ul[role="listbox"] [role="option"],
html[data-base-theme="light"] ul[role="listbox"] [role="option"],
body[data-base-theme="light"] ul[role="listbox"] [role="option"],
[data-base-theme="light"] ul[role="listbox"] [role="option"] {
  color: #0f172a !important;
  background: #ffffff !important;
  opacity: 1 !important;
}
html[data-theme="light"] [data-baseweb="popover"],
body[data-theme="light"] [data-baseweb="popover"],
[data-theme="light"] [data-baseweb="popover"],
html[data-base-theme="light"] [data-baseweb="popover"],
body[data-base-theme="light"] [data-baseweb="popover"],
[data-base-theme="light"] [data-baseweb="popover"],
html[data-theme="light"] [data-baseweb="menu"],
body[data-theme="light"] [data-baseweb="menu"],
[data-theme="light"] [data-baseweb="menu"],
html[data-base-theme="light"] [data-baseweb="menu"],
body[data-base-theme="light"] [data-baseweb="menu"],
[data-base-theme="light"] [data-baseweb="menu"],
html[data-theme="light"] [role="menu"],
body[data-theme="light"] [role="menu"],
[data-theme="light"] [role="menu"],
html[data-base-theme="light"] [role="menu"],
body[data-base-theme="light"] [role="menu"],
[data-base-theme="light"] [role="menu"] {
  background: #ffffff !important;
  color: #0f172a !important;
  border: 1px solid #cbd5e1 !important;
}
html[data-theme="light"] [data-baseweb="popover"] *,
body[data-theme="light"] [data-baseweb="popover"] *,
[data-theme="light"] [data-baseweb="popover"] *,
html[data-base-theme="light"] [data-baseweb="popover"] *,
body[data-base-theme="light"] [data-baseweb="popover"] *,
[data-base-theme="light"] [data-baseweb="popover"] *,
html[data-theme="light"] [data-baseweb="menu"] *,
body[data-theme="light"] [data-baseweb="menu"] *,
[data-theme="light"] [data-baseweb="menu"] *,
html[data-base-theme="light"] [data-baseweb="menu"] *,
body[data-base-theme="light"] [data-baseweb="menu"] *,
[data-base-theme="light"] [data-baseweb="menu"] *,
html[data-theme="light"] [role="menu"] *,
body[data-theme="light"] [role="menu"] *,
[data-theme="light"] [role="menu"] *,
html[data-base-theme="light"] [role="menu"] *,
body[data-base-theme="light"] [role="menu"] *,
[data-base-theme="light"] [role="menu"] * {
  color: #0f172a !important;
  -webkit-text-fill-color: #0f172a !important;
  opacity: 1 !important;
}
html[data-theme="light"] [role="menuitem"],
body[data-theme="light"] [role="menuitem"],
[data-theme="light"] [role="menuitem"],
html[data-base-theme="light"] [role="menuitem"],
body[data-base-theme="light"] [role="menuitem"],
[data-base-theme="light"] [role="menuitem"],
html[data-theme="light"] [role="option"],
body[data-theme="light"] [role="option"],
[data-theme="light"] [role="option"],
html[data-base-theme="light"] [role="option"],
body[data-base-theme="light"] [role="option"],
[data-base-theme="light"] [role="option"] {
  color: #0f172a !important;
  background: #ffffff !important;
  opacity: 1 !important;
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


def normalize_output(out, response_mode="action"):
    out = out or {}
    actions = out.get("next_best_actions", [])
    if not isinstance(actions, list):
        actions = []
    if str(response_mode).lower() == "action":
        actions = actions[:3]
    else:
        actions = actions[:1]
    normalized = []
    for a in actions:
        normalized.append(
            {
                "what": clean_explainer_text(a.get("what", "Review account status")),
                "why": clean_explainer_text(a.get("why", "Maintain account momentum")),
                "when": clean_explainer_text(a.get("when", "This week")),
                "evidence_fields": a.get("evidence_fields", []),
                "action_confidence": float(a.get("action_confidence", 0.65)),
            }
        )
    if str(response_mode).lower() == "action":
        while len(normalized) < 3:
            normalized.append({"what": "Follow-up", "why": "Maintain engagement", "when": "This week", "evidence_fields": [], "action_confidence": 0.6})

    return {
        "risk_summary": clean_explainer_text(out.get("risk_summary", "No risk summary.")),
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


def append_action_center_item(client_id, client_name, action, owner="Account Manager"):
    if not ACTION_CENTER_FILE.exists():
        ACTION_CENTER_FILE.write_text(
            "queue_id,timestamp,client_id,client_name,action_what,action_why,action_when,owner,status\n",
            encoding="utf-8",
        )
    queue_id = f"{datetime.utcnow().strftime('%Y%m%d%H%M%S%f')}_{client_id}"
    row = pd.DataFrame(
        [
            {
                "queue_id": queue_id,
                "timestamp": datetime.utcnow().isoformat(),
                "client_id": client_id,
                "client_name": client_name,
                "action_what": str((action or {}).get("what", "")),
                "action_why": str((action or {}).get("why", "")),
                "action_when": str((action or {}).get("when", "")),
                "owner": owner or "Account Manager",
                "status": "open",
            }
        ]
    )
    row.to_csv(ACTION_CENTER_FILE, mode="a", header=False, index=False)


def load_action_center_items():
    if not ACTION_CENTER_FILE.exists():
        return pd.DataFrame(
            columns=[
                "queue_id",
                "timestamp",
                "client_id",
                "client_name",
                "action_what",
                "action_why",
                "action_when",
                "owner",
                "status",
            ]
        )
    q = pd.read_csv(ACTION_CENTER_FILE)
    if "timestamp" in q.columns:
        q = q.sort_values("timestamp", ascending=False, na_position="last")
    return q


def update_action_center_status(queue_id, new_status):
    q = load_action_center_items()
    if q.empty or "queue_id" not in q.columns:
        return
    mask = q["queue_id"].astype(str) == str(queue_id)
    if not mask.any():
        return
    q.loc[mask, "status"] = str(new_status)
    q.to_csv(ACTION_CENTER_FILE, index=False)


def metric_card(title, value, subtitle="", style_key="default"):
    safe_style = re.sub(r"[^a-z0-9_-]", "", str(style_key or "").lower()) or "default"
    st.markdown(
        f"""
        <div class="metric-card mc-{safe_style}">
            <div style="font-size:12px; text-transform:uppercase; letter-spacing:0.08em; opacity:0.75;">{title}</div>
            <div style="font-size:31px; font-weight:800; margin-top:8px; line-height:1.15;">{value}</div>
            <div style="font-size:13px; opacity:0.75; margin-top:10px;">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def confidence_class(conf):
    v = _safe_float(conf, 0.0)
    if v >= 0.75:
        return "confidence-high"
    if v >= 0.50:
        return "confidence-mid"
    return "confidence-low"


def action_card(i, a, lang="EN"):
    evidence = ", ".join(a.get("evidence_fields", [])) or "-"
    conf = float(_safe_float(a.get("action_confidence", 0)))
    conf_cls = confidence_class(conf)
    st.markdown(
        f"""
        <div class="action-card">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
                <div><b>{tr(lang, 'action')} {i}</b>: {a.get('what','')}</div>
                <div class="confidence-pill {conf_cls}">
                    {tr(lang, 'confidence')} {conf:.2f}
                </div>
            </div>
            <div style="margin-top:8px;"><b>{tr(lang, 'why')}:</b> {a.get('why','')}</div>
            <div style="margin-top:6px;"><b>{tr(lang, 'when')}:</b> {a.get('when','')}</div>
            <div style="margin-top:6px;"><b>{tr(lang, 'evidence')}:</b> {evidence}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def normalize_action_item(a):
    a = a or {}
    return {
        "what": a.get("what", "Review account status"),
        "why": a.get("why", "Maintain account momentum"),
        "when": a.get("when", "This week"),
        "evidence_fields": a.get("evidence_fields", []),
        "action_confidence": float(a.get("action_confidence", 0.65)),
    }


def select_manager_primary_action(c, actions):
    items = [normalize_action_item(a) for a in (actions or [])]
    if not items:
        return normalize_action_item({})

    risk = _safe_float(c.get("risk_score"))
    wallet = _safe_float(c.get("wallet_opportunity_score"))
    recency = _safe_float(c.get("recency_days"))
    open_tasks = _safe_float(c.get("open_task_count"))
    recent_engagements = _safe_float(c.get("recent_engagement_count"))
    gaps = c.get("cross_sell_gaps", []) or []

    def pick_by_keywords(keywords):
        for it in items:
            text = f"{it.get('what', '')} {it.get('why', '')}".lower()
            if any(k in text for k in keywords):
                return it
        return None

    if risk >= 70:
        return pick_by_keywords(["retention", "recover", "urgent"]) or items[0]
    if wallet >= 60 and len(gaps) > 0:
        return pick_by_keywords(["cross-sell", "bundle", "wallet"]) or items[min(1, len(items) - 1)]
    if open_tasks >= 3 or recent_engagements <= 1:
        return pick_by_keywords(["engagement", "refresh", "visit", "check-in"]) or items[min(2, len(items) - 1)]
    if recency >= 14:
        return pick_by_keywords(["follow up", "purchase schedule", "next order"]) or items[0]

    ranked = sorted(items, key=lambda x: _safe_float(x.get("action_confidence")), reverse=True)
    return ranked[0]


def is_manager_focus_table_prompt(prompt):
    txt = str(prompt or "").strip().lower()
    if not txt:
        return False
    if "show in table" in txt:
        return True
    if "manager focus" in txt and ("bottom 5" in txt or "bottom five" in txt):
        return True
    if "bottom 5 accounts needing attention" in txt:
        return True
    return False


def is_compare_prompt(prompt):
    txt = str(prompt or "").strip().lower()
    if not txt:
        return False
    compare_terms = ["compare", "comparison", " versus ", " vs ", " vs.", "against"]
    return any(term in f" {txt} " for term in compare_terms)


def build_compare_payload(prompt, filtered_df, selected_id, dealer_map, dealers, metrics, tx, engagements, tasks, products, lang="EN"):
    txt = str(prompt or "").strip().lower()
    q = filtered_df.copy() if isinstance(filtered_df, pd.DataFrame) else pd.DataFrame()
    if q.empty:
        return {
            "mode": "compare_view",
            "risk_summary": tr(lang, "compare_no_accounts"),
            "status": "compare",
            "risk_confidence": 1.0,
            "compare_title": tr(lang, "top2_company_comparison"),
            "compare_basis": tr(lang, "compare_no_data"),
            "compare_left_label": "-",
            "compare_right_label": "-",
            "compare_rows": [],
            "next_best_actions": [],
            "draft_whatsapp": "",
            "draft_email_subject": "",
            "draft_email_body": "",
            "guardrail_warnings": [],
        }

    metric_col = "monetary_90d"
    metric_label = tr(lang, "revenue_90d")
    ascending = False
    if any(k in txt for k in ["wallet", "opportunity", "cross-sell", "cross sell"]):
        metric_col = "wallet_opportunity_score"
        metric_label = tr(lang, "wallet_opportunity")
    elif any(k in txt for k in ["risk", "attention", "churn"]):
        metric_col = "attention_score"
        metric_label = tr(lang, "attention_score")
    elif any(k in txt for k in ["recency", "recent activity"]):
        metric_col = "recency_days"
        metric_label = tr(lang, "recency_days_label")
        ascending = True

    if metric_col == "attention_score":
        ranked = rank_attention_accounts(q, top_n=2)
        candidate_ids = ranked.get("client_id", pd.Series(dtype=str)).astype(str).tolist()
    else:
        if metric_col not in q.columns:
            metric_col = "monetary_90d"
            metric_label = tr(lang, "revenue_90d")
            ascending = False
        q["_compare_metric_num"] = pd.to_numeric(q.get(metric_col), errors="coerce")
        q = q.sort_values("_compare_metric_num", ascending=ascending, na_position="last")
        candidate_ids = q.get("client_id", pd.Series(dtype=str)).astype(str).tolist()

    candidate_ids = [str(x) for x in candidate_ids if str(x).strip()]
    if selected_id and selected_id not in candidate_ids:
        candidate_ids.insert(0, str(selected_id))
    candidate_ids = list(dict.fromkeys(candidate_ids))

    if len(candidate_ids) < 2:
        extras = (
            filtered_df.get("client_id", pd.Series(dtype=str)).astype(str).dropna().tolist()
            if isinstance(filtered_df, pd.DataFrame)
            else []
        )
        for cid in extras:
            if cid not in candidate_ids:
                candidate_ids.append(cid)
            if len(candidate_ids) >= 2:
                break
    candidate_ids = candidate_ids[:2]

    if len(candidate_ids) < 2:
        return {
            "mode": "compare_view",
            "risk_summary": tr(lang, "compare_need_two"),
            "status": "compare",
            "risk_confidence": 1.0,
            "compare_title": tr(lang, "top2_company_comparison"),
            "compare_basis": metric_label,
            "compare_left_label": "-",
            "compare_right_label": "-",
            "compare_rows": [],
            "next_best_actions": [],
            "draft_whatsapp": "",
            "draft_email_subject": "",
            "draft_email_body": "",
            "guardrail_warnings": [],
        }

    left_ctx = get_context_cached(candidate_ids[0], dealer_map, dealers, metrics, tx, engagements, tasks, products)
    right_ctx = get_context_cached(candidate_ids[1], dealer_map, dealers, metrics, tx, engagements, tasks, products)

    def _fmt_num(v, decimals=2):
        n = _safe_float(v)
        return f"{n:.{decimals}f}"

    def _fmt_pct(v):
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "-"
        n = _safe_float(v)
        if abs(n) <= 1:
            n = n * 100
        return f"{n:.1f}%"

    left_name = f"{left_ctx.get('client_name', '-')} ({left_ctx.get('client_id', '-')})"
    right_name = f"{right_ctx.get('client_name', '-')} ({right_ctx.get('client_id', '-')})"
    left_gaps = ", ".join([str(x) for x in (left_ctx.get("cross_sell_gaps", []) or [])[:3]]) or "-"
    right_gaps = ", ".join([str(x) for x in (right_ctx.get("cross_sell_gaps", []) or [])[:3]]) or "-"

    compare_rows = [
        {"metric": tr(lang, "tier"), "left": str(left_ctx.get("tier", "-")), "right": str(right_ctx.get("tier", "-"))},
        {"metric": tr(lang, "health"), "left": str(left_ctx.get("health", "-")), "right": str(right_ctx.get("health", "-"))},
        {"metric": tr(lang, "risk_score"), "left": _fmt_num(left_ctx.get("risk_score")), "right": _fmt_num(right_ctx.get("risk_score"))},
        {"metric": tr(lang, "wallet_opp"), "left": _fmt_num(left_ctx.get("wallet_opportunity_score")), "right": _fmt_num(right_ctx.get("wallet_opportunity_score"))},
        {"metric": tr(lang, "revenue_90d"), "left": _fmt_num(left_ctx.get("monetary_90d")), "right": _fmt_num(right_ctx.get("monetary_90d"))},
        {"metric": tr(lang, "recency_days_label"), "left": str(int(_safe_float(left_ctx.get("recency_days"), 0))), "right": str(int(_safe_float(right_ctx.get("recency_days"), 0)))},
        {"metric": tr(lang, "drop_pct_label"), "left": _fmt_pct(left_ctx.get("drop_pct")), "right": _fmt_pct(right_ctx.get("drop_pct"))},
        {"metric": tr(lang, "open_tasks"), "left": str(int(_safe_float(left_ctx.get("open_task_count"), 0))), "right": str(int(_safe_float(right_ctx.get("open_task_count"), 0)))},
        {"metric": tr(lang, "cross_sell_gaps"), "left": left_gaps, "right": right_gaps},
    ]

    return {
        "mode": "compare_view",
        "risk_summary": tr(lang, "compare_based_on").format(left=left_name, right=right_name, metric=metric_label),
        "status": "compare",
        "risk_confidence": 1.0,
        "compare_title": tr(lang, "top2_company_comparison"),
        "compare_basis": metric_label,
        "compare_left_label": left_name,
        "compare_right_label": right_name,
        "compare_rows": compare_rows,
        "next_best_actions": [],
        "draft_whatsapp": "",
        "draft_email_subject": "",
        "draft_email_body": "",
        "guardrail_warnings": [],
    }


def _fmt_percent_value(v):
    n = _safe_float(v)
    if abs(n) <= 1:
        n = n * 100
    return f"{n:.1f}%"


def build_manager_focus_rows(attention_top5, top5_action_cache, dealer_map, dealers, metrics, tx, engagements, tasks, products, lang="EN"):
    rows = []
    if attention_top5 is None or attention_top5.empty:
        return rows
    cache = top5_action_cache or {}
    for _, r in attention_top5.iterrows():
        dealer_id = r.get("client_id")
        if dealer_id is None:
            continue
        c = get_context_cached(dealer_id, dealer_map, dealers, metrics, tx, engagements, tasks, products)
        best_action = normalize_action_item(
            cache.get(
                str(dealer_id),
                {
                    "what": tr(lang, "ai_action_unavailable_retry"),
                    "why": tr(lang, "foundry_request_failed_account"),
                    "when": tr(lang, "retry_now"),
                    "evidence_fields": [],
                    "action_confidence": 0.0,
                },
            )
        )
        rows.append(
            {
                "account": f"{c.get('client_name', '-')} ({c.get('client_id', '-')})",
                "health": str(c.get("health", "-")),
                "why_now": (
                    tr(lang, "manager_why_now_template").format(
                        recency=int(_safe_float(c.get("recency_days"), 0)),
                        drop=_fmt_percent_value(c.get("drop_pct")),
                        open_tasks=int(_safe_float(c.get("open_task_count"), 0)),
                    )
                ),
                "recommended_action": best_action.get("what", "-"),
                "when": best_action.get("when", "-"),
            }
        )
    return rows


def normalize_prompt_text(prompt):
    txt = re.sub(r"\s+", " ", str(prompt or "")).strip()
    if not txt:
        return ""
    if txt[0].isalpha():
        txt = txt[0].upper() + txt[1:]
    return txt


def detect_response_mode(prompt):
    txt = str(prompt or "").strip().lower()
    if not txt:
        return "action"
    if is_manager_focus_table_prompt(txt):
        return "manager_table"
    if is_compare_prompt(txt):
        return "compare"
    explainer_signals = [
        "what is",
        "what does",
        "mean",
        "explain",
        "define",
        "why is",
        "what's",
        "insight on",
    ]
    action_signals = [
        "top 3",
        "next best",
        "next action",
        "actions",
        "plan",
        "whatsapp",
        "email",
        "draft",
        "execute",
        "follow up",
        "do next",
    ]
    has_explainer = any(k in txt for k in explainer_signals)
    has_action = any(k in txt for k in action_signals)
    if has_explainer and not has_action:
        return "explainer"
    return "action"


def detect_insight_focus(prompt):
    txt = str(prompt or "").strip().lower()
    if not txt:
        return "general"
    wallet_terms = ["wallet", "wallet opp", "wallet opportunity", "cross-sell", "cross sell", "upsell", "share of wallet"]
    health_terms = ["health", "red", "amber", "green", "account status", "status"]
    risk_terms = ["risk", "churn", "drop", "recency", "late payment", "credit"]
    if any(k in txt for k in wallet_terms):
        return "wallet"
    if any(k in txt for k in health_terms):
        return "health"
    if any(k in txt for k in risk_terms):
        return "risk"
    return "general"


def _fmt_signed_pct(v):
    n = _safe_float(v)
    if abs(n) <= 1:
        n = n * 100
    return f"{n:+.1f}%"


def clean_explainer_text(text):
    s = str(text or "")
    s = s.replace("＜", "<").replace("＞", ">").replace("﹤", "<").replace("﹥", ">")
    # Decode nested HTML-escaping up to a few rounds (e.g. &amp;lt;div&amp;gt;).
    for _ in range(5):
        prev = s
        s = html.unescape(s)
        s = re.sub(r"(?i)<\s*br\s*/?\s*>", "\n", s)
        s = re.sub(r"(?i)<\s*/?\s*(div|p|li|ul|ol|span)\b[^>]*>", "\n", s)
        if s == prev:
            break
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    # Handle encoded tags that may remain after partial escaping.
    s = re.sub(r"(?i)&(?:amp;)*lt;\s*br\s*/?\s*&(?:amp;)*gt;?", "\n", s)
    s = re.sub(r"(?i)&(?:amp;)*lt;\s*/?\s*(div|p|li|ul|ol|span)\b[^&]*&(?:amp;)*gt;?", "\n", s)
    s = re.sub(r"</?(div|p|br|li|ul|ol|span)[^>]*>", "\n", s, flags=re.IGNORECASE)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"<[^ \n]{1,40}", " ", s)
    s = re.sub(r"&nbsp;", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    # Final defensive sweep for stray HTML artifacts.
    s = re.sub(r"(?i)</?[a-z][^>]{0,200}>", " ", s)
    s = re.sub(r"(?i)&(?:amp;)*lt;\s*/?\s*[a-z][^&]{0,120}&(?:amp;)*gt;?", " ", s)
    s = re.sub(r"(?i)\b/?(div|span|br|p)\s*>", " ", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def build_explainer_fallback(c, focus="general"):
    client = f"{c.get('client_name', '-')} ({c.get('client_id', '-')})"
    health = str(c.get("health", "-"))
    risk = _safe_float(c.get("risk_score"))
    wallet = _safe_float(c.get("wallet_opportunity_score"))
    recency = int(_safe_float(c.get("recency_days"), 0))
    drop = _fmt_signed_pct(c.get("drop_pct"))
    late = int(_safe_float(c.get("late_payment_count_90d"), 0))
    gaps = c.get("cross_sell_gaps", []) or []
    gap_txt = ", ".join([str(x) for x in gaps[:3]]) or "-"

    focus = str(focus or "general").lower()
    if focus == "wallet":
        summary = (
            f"{client} has wallet opportunity score {wallet:.2f}. "
            f"This indicates expansion headroom, but realization depends on conversion of category gaps and order value growth."
        )
    elif focus == "health":
        summary = (
            f"{client} is currently {health} health. "
            f"The account is active recently ({recency}d) but stability is affected by sales trend and payment behavior."
        )
    elif focus == "risk":
        summary = (
            f"{client} has risk score {risk:.2f}, with key pressure from recent sales trend and payment signals."
        )
    else:
        summary = (
            f"{client} shows mixed signals: health={health}, risk_score={risk:.2f}, wallet_opportunity_score={wallet:.2f}."
        )

    causes = []
    if _safe_float(c.get("drop_pct")) > 0:
        causes.append(f"Sales decline signal: drop_pct={drop}.")
    if late > 0:
        causes.append(f"Payment stress: late_payment_count_90d={late}.")
    if recency >= 14:
        causes.append(f"Lower recency momentum: recency_days={recency}.")
    if gaps:
        causes.append(f"Unrealized wallet: cross_sell_gaps={gap_txt}.")
    if _safe_float(c.get("avg_sentiment_score")) < 0:
        causes.append(f"Sentiment drag: avg_sentiment_score={_safe_float(c.get('avg_sentiment_score')):.3f}.")
    while len(causes) < 3:
        causes.append("Data indicates a need for closer weekly account follow-up.")

    return (
        "Summary:\n"
        f"{summary}\n\n"
        "Evidence:\n"
        f"- health={health}\n"
        f"- risk_score={risk:.2f}\n"
        f"- wallet_opportunity_score={wallet:.2f}\n"
        f"- recency_days={recency}\n"
        f"- drop_pct={drop}\n"
        f"- late_payment_count_90d={late}\n"
        f"- cross_sell_gaps={gap_txt}\n\n"
        "Top 3 Root Causes:\n"
        f"1) {causes[0]}\n"
        f"2) {causes[1]}\n"
        f"3) {causes[2]}"
    )


def ensure_explainer_structure(text, c, focus="general"):
    raw = str(text or "")
    cleaned = clean_explainer_text(raw)
    low = cleaned.lower()
    raw_decoded_low = html.unescape(raw).lower()
    has_sections = ("summary:" in low) and ("evidence:" in low) and ("top 3 root causes" in low)
    raw_low = raw.lower()
    has_html_hint = (
        ("<div" in raw_low)
        or ("</div>" in raw_low)
        or ("<br" in raw_low)
        or ("&lt;" in raw_low)
        or ("&amp;lt;" in raw_low)
        or ("&gt;" in raw_low)
        or ("margin-top:6px; white-space:normal; line-height:1.5;" in raw_low)
        or ("<div" in raw_decoded_low)
        or ("</div>" in raw_decoded_low)
        or ("<br" in raw_decoded_low)
    )
    low_quality = (len(cleaned) < 120) or has_html_hint or ("</div>" in low) or ("<div" in low) or ("<br" in low)
    if has_sections and not low_quality:
        return cleaned
    return build_explainer_fallback(c, focus=focus)


def format_recent_turns_for_prompt(turns, limit=6):
    items = turns[-limit:] if isinstance(turns, list) else []
    lines = []
    for idx, t in enumerate(items, start=1):
        q = normalize_prompt_text(t.get("question", ""))
        a = str(t.get("answer", "")).strip()
        mode = str(t.get("mode", "action"))
        if not q and not a:
            continue
        lines.append(f"Turn {idx} [{mode}]")
        if q:
            lines.append(f"User: {q}")
        if a:
            lines.append(f"Assistant: {a}")
    return "\n".join(lines).strip()


def append_chat_turn(chat_history, question, out, mode):
    if not isinstance(chat_history, list):
        return
    mode_txt = str(mode or "action")
    question_txt = normalize_prompt_text(question)
    risk_summary = str((out or {}).get("risk_summary", "")).strip()
    status_txt = str((out or {}).get("status", "")).strip()
    conf_txt = f"{float(_safe_float((out or {}).get('risk_confidence', 0))):.2f}"
    actions = (out or {}).get("next_best_actions", [])
    action_bits = []
    if isinstance(actions, list):
        for idx, item in enumerate(actions[:3], start=1):
            what = str((item or {}).get("what", "")).strip()
            if what:
                action_bits.append(f"{idx}. {what}")
    answer_parts = []
    if risk_summary:
        answer_parts.append(risk_summary)
    if status_txt and mode_txt == "action":
        answer_parts.append(f"Status={status_txt} | RiskConfidence={conf_txt}")
    if action_bits:
        answer_parts.append("Actions: " + " | ".join(action_bits))
    answer_txt = clean_explainer_text("\n".join(answer_parts).strip())
    if mode_txt == "explainer" and answer_txt:
        low = answer_txt.lower()
        if "summary:" not in low:
            answer_txt = "Summary:\n" + answer_txt
    if not question_txt and not answer_txt:
        return
    turn = {
        "timestamp": datetime.utcnow().isoformat(),
        "question": question_txt,
        "answer": answer_txt,
        "status": str((out or {}).get("status", "")),
        "risk_confidence": float(_safe_float((out or {}).get("risk_confidence", 0))),
        "mode": mode_txt,
    }
    if mode_txt == "compare":
        turn["render_payload"] = {
            "compare_title": (out or {}).get("compare_title", "Top 2 Company Comparison"),
            "compare_basis": (out or {}).get("compare_basis", "-"),
            "compare_left_label": (out or {}).get("compare_left_label", "-"),
            "compare_right_label": (out or {}).get("compare_right_label", "-"),
            "compare_rows": (out or {}).get("compare_rows", []),
        }
    elif mode_txt == "manager_table":
        turn["render_payload"] = {
            "manager_rows": (out or {}).get("manager_rows", []),
        }
    chat_history.append(turn)
    if len(chat_history) > 30:
        del chat_history[:-30]


def html_safe(v):
    s = "" if v is None else str(v)
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_compare_template(out, lang="EN"):
    title = html_safe(out.get("compare_title", tr(lang, "top2_company_comparison")))
    basis = html_safe(out.get("compare_basis", "-"))
    left_label = html_safe(out.get("compare_left_label", "-"))
    right_label = html_safe(out.get("compare_right_label", "-"))
    rows = out.get("compare_rows", []) if isinstance(out.get("compare_rows", []), list) else []
    row_html = ""
    for r in rows:
        metric = html_safe((r or {}).get("metric", "-"))
        left = html_safe((r or {}).get("left", "-"))
        right = html_safe((r or {}).get("right", "-"))
        row_html += f"<tr><td>{metric}</td><td>{left}</td><td>{right}</td></tr>"
    if not row_html:
        row_html = '<tr><td colspan="3">No comparison rows available.</td></tr>'
    st.markdown(
        f"""
        <div class="compare-shell">
            <div class="compare-title">{title}</div>
            <div class="compare-subtitle">{html_safe(tr(lang, "comparison_basis"))}: {basis}</div>
            <div class="compare-table-wrap">
                <table class="compare-table">
                    <thead>
                        <tr>
                            <th>{html_safe(tr(lang, "metric"))}</th>
                            <th>{left_label}</th>
                            <th>{right_label}</th>
                        </tr>
                    </thead>
                    <tbody>
                        {row_html}
                    </tbody>
                </table>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_manager_focus_template(out, lang="EN"):
    rows = out.get("manager_rows", []) if isinstance(out.get("manager_rows", []), list) else []
    row_html = ""
    for r in rows:
        account = html_safe((r or {}).get("account", "-"))
        health = html_safe((r or {}).get("health", "-"))
        why_now = html_safe((r or {}).get("why_now", "-"))
        action = html_safe((r or {}).get("recommended_action", "-"))
        when = html_safe((r or {}).get("when", "-"))
        row_html += f"<tr><td>{account}</td><td>{health}</td><td>{why_now}</td><td>{action}</td><td>{when}</td></tr>"
    if not row_html:
        row_html = '<tr><td colspan="5">No accounts available.</td></tr>'
    st.markdown(
        f"""
        <div class="manager-inline-shell">
            <div class="manager-inline-title">{html_safe(tr(lang, "manager_focus_title"))}</div>
            <div class="manager-inline-subtitle">{html_safe(tr(lang, "fast_summary_immediate"))}</div>
            <div class="manager-inline-table-wrap">
                <table class="manager-inline-table">
                    <thead>
                        <tr>
                            <th>{html_safe(tr(lang, "account"))}</th>
                            <th>{html_safe(tr(lang, "health"))}</th>
                            <th>{html_safe(tr(lang, "why_now"))}</th>
                            <th>{html_safe(tr(lang, "recommended_action"))}</th>
                            <th>{html_safe(tr(lang, "when"))}</th>
                        </tr>
                    </thead>
                    <tbody>{row_html}</tbody>
                </table>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_portfolio_html_table(title, df, max_rows=20, lang="EN"):
    if df is None or len(df) == 0:
        st.caption(f"{title}: {tr(lang, 'no_data')}.")
        return
    d = df.head(max_rows).copy()
    for col in d.columns:
        col_l = str(col).lower()
        def _fmt(v):
            if pd.isna(v):
                return "-"
            if isinstance(v, (int,)):
                return str(v)
            if isinstance(v, float):
                if "pct" in col_l:
                    num = v * 100 if abs(v) <= 1 else v
                    return f"{num:.1f}%"
                return f"{v:.2f}"
            return str(v)
        d[col] = d[col].map(_fmt)
    table_html = d.to_html(index=False, classes="portfolio-html-table", border=0, escape=True)
    st.markdown(
        f"""
        <div class="portfolio-html-shell">
            <div class="portfolio-html-title">{html_safe(title)}</div>
            <div class="portfolio-html-wrap">{table_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_action_center_timestamp(ts):
    try:
        d = pd.to_datetime(ts, errors="coerce")
        if pd.isna(d):
            return str(ts or "-")
        return d.strftime("%Y-%m-%d %H:%M")
    except Exception:
        return str(ts or "-")


def build_replacement_action(c, existing_actions, rejected_action, language="EN", access_token=None, recent_turns=None, thread_id=""):
    used = {str(x.get("what", "")).strip().lower() for x in (existing_actions or [])}
    rejected_what = str((rejected_action or {}).get("what", "")).strip().lower()
    avoid_actions = sorted({x for x in used if x} | ({rejected_what} if rejected_what else set()))
    replacement_prompt = (
        "Propose exactly 3 alternative next-best actions for this client. "
        f"Avoid these actions: {avoid_actions}. "
        "Keep practical KAM actions with what/why/when and evidence fields."
    )
    try:
        out = foundry_ChatGpt(
            c,
            language=language,
            access_token=access_token,
            user_prompt=replacement_prompt,
            recent_turns=recent_turns,
            response_mode="action",
            thread_id=thread_id,
        )
        out = normalize_output(out)
        for cand in [normalize_action_item(x) for x in out.get("next_best_actions", [])]:
            what_key = str(cand.get("what", "")).strip().lower()
            if not what_key:
                continue
            if what_key in used or what_key == rejected_what:
                continue
            return cand
    except Exception:
        return None
    return None


def foundry_ChatGpt(c, language="EN", access_token=None, user_prompt="", recent_turns=None, response_mode="action", thread_id="", insight_focus="general"):
    token = (access_token or "").strip()
    client = get_foundry_client_with_token(token) if token else get_foundry_client()
    focus_prompt = (user_prompt or "").strip() or "Give a concise diagnosis with 3 next-best actions and outreach drafts."
    mode = str(response_mode or "action").lower()
    history_block = format_recent_turns_for_prompt(recent_turns or [], limit=6)
    if not history_block:
        history_block = "(no prior turns)"
    lang_map = {
        "EN": "English",
        "BM": "Bahasa Melayu",
        "CHI": "Chinese",
        "ZH": "Chinese",
    }
    target_lang_name = lang_map.get(str(language or "EN").upper(), "English")

    if mode == "explainer":
        schema_block = """
{
"risk_summary":"string",
"status":"at_risk|stable|growing",
"risk_confidence":0.0,
"next_best_actions":[],
"draft_whatsapp":"",
"draft_email_subject":"",
"draft_email_body":""
}
""".strip()
        focus = str(insight_focus or "general").lower()
        focus_rules = ""
        if focus == "wallet":
            focus_rules = """
- Focus primarily on wallet opportunity insight (about 80% of explanation).
- Explain what wallet_opportunity_score means and interpret the current score with evidence.
- Cite wallet-related fields by name and value: wallet_opportunity_score, cross_sell_gaps, monetary_90d, recent_order_count, avg_order_value, avg_margin_pct (use those available).
- Mention risk/health only as short supporting context (one brief sentence max).
""".strip()
        elif focus == "health":
            focus_rules = """
- Focus primarily on account health interpretation and the main drivers behind current health.
- Cite health-related fields by name and value: health, recency_days, drop_pct, late_payment_count_90d, recent_engagement_count (use those available).
""".strip()
        elif focus == "risk":
            focus_rules = """
- Focus primarily on risk diagnosis and key risk drivers.
- Cite risk-related fields by name and value: risk_score, recency_days, drop_pct, late_payment_count_90d, credit_limit_utilization (use those available).
""".strip()
        mode_rules = """
- Focus on direct explanation for the user's question.
- Keep risk_summary concise, specific, and educational.
- Do not generate action cards unless explicitly asked.
- next_best_actions must be an empty array for explainer mode.
- draft_whatsapp/draft_email_* must be empty strings for explainer mode.
- Cite at least 5 context fields by name when data is available.
- Format risk_summary with clear sections exactly in this order:
  Summary:
  Evidence:
  Top 3 Root Causes:
- In Evidence section, include exact field names and values.
- In Top 3 Root Causes section, rank causes as 1), 2), 3).
- Do not include any HTML tags or markdown.
""".strip()
        if focus_rules:
            mode_rules = mode_rules + "\n" + focus_rules
    else:
        schema_block = """
{
"risk_summary":"string",
"status":"at_risk|stable|growing",
"risk_confidence":0.0,
"next_best_actions":[
{"what":"string","why":"string","when":"string","evidence_fields":["string"],"action_confidence":0.0},
{"what":"string","why":"string","when":"string","evidence_fields":["string"],"action_confidence":0.0},
{"what":"string","why":"string","when":"string","evidence_fields":["string"],"action_confidence":0.0}
],
"draft_whatsapp":"string",
"draft_email_subject":"string",
"draft_email_body":"string"
}
""".strip()
        mode_rules = """
- Provide exactly 3 practical next-best actions.
- Use evidence_fields from actual context keys.
- Provide useful WhatsApp and email drafts.
""".strip()

    prompt = f"""
You are an AI Key Account Manager agent.
Response mode: {mode}
Conversation thread id: {thread_id or "none"}
User request:
{focus_prompt}

Recent conversation turns:
{history_block}

Return JSON only with schema:
{schema_block}
Rules:
- Use dealer context as evidence.
- Keep confidence between 0 and 1.
- Mention both client name and client id in risk_summary.
- Tailor outputs to the user request and prior turns.
{mode_rules}
- Output language target: {target_lang_name}
- All string fields in the JSON must be in {target_lang_name}.
- Do not mix languages in a single response.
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


def get_context_cached(dealer_id, dealer_map, dealers, metrics, tx, engagements, tasks, products):
    cache = st.session_state.setdefault("context_cache", {})
    data_sig = (
        len(dealer_map),
        len(dealers),
        len(metrics),
        len(tx),
        len(engagements),
        len(tasks),
        len(products),
    )
    key = (data_sig, str(dealer_id))
    if key not in cache:
        cache[key] = build_context_by_id(dealer_id, dealer_map, dealers, metrics, tx, engagements, tasks, products)
    return cache[key]


def rank_attention_accounts(df: pd.DataFrame, top_n=5):
    if df is None or df.empty:
        return pd.DataFrame()

    q = df.copy()

    def _num_series(col_name, default=0.0):
        if col_name in q.columns:
            s = pd.to_numeric(q[col_name], errors="coerce")
        else:
            s = pd.Series([default] * len(q), index=q.index, dtype="float64")
        return s.fillna(default)

    q["risk_score_num"] = _num_series("risk_score", 0.0)
    q["recency_num"] = _num_series("recency_days", 0.0)
    q["drop_num"] = _num_series("drop_pct", 0.0)
    if "health" in q.columns:
        q["health_str"] = q["health"].astype(str).str.lower()
    else:
        q["health_str"] = pd.Series([""] * len(q), index=q.index, dtype="object")
    health_map = {"red": 100, "amber": 70, "yellow": 55, "green": 20}
    q["health_score"] = q["health_str"].map(health_map).fillna(40)
    q["drop_risk"] = q["drop_num"].apply(lambda x: min(abs(min(_safe_float(x), 0)) * 200, 100))
    q["recency_risk"] = q["recency_num"].apply(lambda x: min(max(_safe_float(x), 0) / 60 * 100, 100))
    q["attention_score"] = (
        q["risk_score_num"] * 0.55
        + q["health_score"] * 0.2
        + q["recency_risk"] * 0.15
        + q["drop_risk"] * 0.1
    )
    q = q.sort_values("attention_score", ascending=False, na_position="last").head(top_n).reset_index(drop=True)
    return q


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


def build_risk_radar_insights(q: pd.DataFrame, lang="EN"):
    if q is None or q.empty:
        return [tr(lang, "no_risk_data_available")]

    top = q.iloc[0]
    insights = [
        tr(lang, "highest_risk_account").format(
            client_name=top["client_name"],
            client_id=top["client_id"],
            score=top["risk_score"],
        ),
    ]

    high = q[q["risk_score"] >= 70]
    med = q[(q["risk_score"] >= 40) & (q["risk_score"] < 70)]
    low = q[q["risk_score"] < 40]
    insights.append(
        tr(lang, "risk_mix_summary").format(high=len(high), medium=len(med), low=len(low))
    )

    by_health = q["health"].astype(str).str.title().value_counts()
    if not by_health.empty:
        insights.append(
            tr(lang, "health_mix_prefix") + " " + ", ".join(f"{k}={v}" for k, v in by_health.items())
        )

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
        "action": "Action",
        "confidence": "Confidence",
        "why": "Why",
        "when": "When",
        "evidence": "Evidence",
        "metric": "Metric",
        "comparison_basis": "Comparison basis",
        "top2_company_comparison": "Top 2 Company Comparison",
        "compare_no_accounts": "No accounts available for comparison.",
        "compare_no_data": "No data",
        "revenue_90d": "Revenue (90d)",
        "wallet_opportunity": "Wallet Opportunity",
        "attention_score": "Attention Score",
        "recency_days_label": "Recency (days)",
        "drop_pct_label": "Drop %",
        "open_tasks": "Open Tasks",
        "cross_sell_gaps": "Cross-sell Gaps",
        "compare_need_two": "Need at least 2 accounts to compare.",
        "compare_based_on": "Compared {left} vs {right} based on {metric}.",
        "manager_focus_title": "Manager Focus: Bottom 5 Accounts Needing Attention",
        "fast_summary_immediate": "Fast summary view for immediate account handling.",
        "account": "Account",
        "why_now": "Why Now",
        "recommended_action": "Recommended Action",
        "manager_why_now_template": "Recency {recency}d, Drop {drop}, Open tasks {open_tasks}",
        "ai_action_unavailable_retry": "AI action unavailable (retry)",
        "foundry_request_failed_account": "Foundry request failed for this account.",
        "retry_now": "Retry now",
        "no_data": "no data",
        "no_risk_data_available": "No risk data available.",
        "highest_risk_account": "Highest risk account: {client_name} ({client_id}) score {score:.2f}.",
        "risk_mix_summary": "Risk mix: High {high}, Medium {medium}, Low {low}.",
        "health_mix_prefix": "Health mix:",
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
        "action": "Tindakan",
        "confidence": "Keyakinan",
        "why": "Kenapa",
        "when": "Bila",
        "evidence": "Bukti",
        "metric": "Metrik",
        "comparison_basis": "Asas perbandingan",
        "top2_company_comparison": "Perbandingan 2 Syarikat Teratas",
        "compare_no_accounts": "Tiada akaun untuk dibandingkan.",
        "compare_no_data": "Tiada data",
        "revenue_90d": "Hasil (90 hari)",
        "wallet_opportunity": "Peluang Wallet",
        "attention_score": "Skor Perhatian",
        "recency_days_label": "Recency (hari)",
        "drop_pct_label": "Penurunan %",
        "open_tasks": "Tugasan Terbuka",
        "cross_sell_gaps": "Jurang Cross-sell",
        "compare_need_two": "Perlu sekurang-kurangnya 2 akaun untuk perbandingan.",
        "compare_based_on": "Perbandingan {left} vs {right} berdasarkan {metric}.",
        "manager_focus_title": "Fokus Pengurus: 5 Akaun Terbawah yang Perlukan Perhatian",
        "fast_summary_immediate": "Ringkasan pantas untuk tindakan akaun segera.",
        "account": "Akaun",
        "why_now": "Kenapa Sekarang",
        "recommended_action": "Tindakan Disyorkan",
        "manager_why_now_template": "Recency {recency}h, Penurunan {drop}, Tugasan terbuka {open_tasks}",
        "ai_action_unavailable_retry": "Tindakan AI tidak tersedia (cuba lagi)",
        "foundry_request_failed_account": "Permintaan Foundry gagal untuk akaun ini.",
        "retry_now": "Cuba semula sekarang",
        "no_data": "tiada data",
        "no_risk_data_available": "Tiada data risiko tersedia.",
        "highest_risk_account": "Akaun risiko tertinggi: {client_name} ({client_id}) skor {score:.2f}.",
        "risk_mix_summary": "Campuran risiko: Tinggi {high}, Sederhana {medium}, Rendah {low}.",
        "health_mix_prefix": "Campuran kesihatan:",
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
        "action": "\u884c\u52a8",
        "confidence": "\u7f6e\u4fe1\u5ea6",
        "why": "\u539f\u56e0",
        "when": "\u65f6\u95f4",
        "evidence": "\u4f9d\u636e",
        "metric": "\u6307\u6807",
        "comparison_basis": "\u6bd4\u8f83\u57fa\u51c6",
        "top2_company_comparison": "\u524d2\u516c\u53f8\u5bf9\u6bd4",
        "compare_no_accounts": "\u6ca1\u6709\u53ef\u6bd4\u8f83\u7684\u8d26\u6237\u3002",
        "compare_no_data": "\u65e0\u6570\u636e",
        "revenue_90d": "90\u5929\u8425\u6536",
        "wallet_opportunity": "\u94b1\u5305\u673a\u4f1a",
        "attention_score": "\u5173\u6ce8\u5ea6\u5206\u6570",
        "recency_days_label": "\u8fd1\u671f\uff08\u5929\uff09",
        "drop_pct_label": "\u4e0b\u6ed1 %",
        "open_tasks": "\u672a\u5b8c\u6210\u4efb\u52a1",
        "cross_sell_gaps": "\u4ea4\u53c9\u9500\u552e\u7a7a\u7f3a",
        "compare_need_two": "\u81f3\u5c11\u9700\u89812\u4e2a\u8d26\u6237\u624d\u80fd\u6bd4\u8f83\u3002",
        "compare_based_on": "\u57fa\u4e8e {metric}\uff0c\u5bf9\u6bd4 {left} \u4e0e {right}\u3002",
        "manager_focus_title": "\u7ecf\u7406\u805a\u7126\uff1a\u9700\u8981\u5173\u6ce8\u7684\u5e95\u90e85\u4e2a\u8d26\u6237",
        "fast_summary_immediate": "\u5373\u65f6\u8d26\u6237\u5904\u7406\u7684\u5feb\u901f\u6458\u8981\u89c6\u56fe\u3002",
        "account": "\u8d26\u6237",
        "why_now": "\u4e3a\u4f55\u73b0\u5728",
        "recommended_action": "\u5efa\u8bae\u884c\u52a8",
        "manager_why_now_template": "\u8fd1\u671f {recency} \u5929\uff0c\u4e0b\u6ed1 {drop}\uff0c\u672a\u5b8c\u6210\u4efb\u52a1 {open_tasks}",
        "ai_action_unavailable_retry": "AI \u884c\u52a8\u4e0d\u53ef\u7528\uff08\u8bf7\u91cd\u8bd5\uff09",
        "foundry_request_failed_account": "Foundry \u9488\u5bf9\u8be5\u8d26\u6237\u8bf7\u6c42\u5931\u8d25\u3002",
        "retry_now": "\u7acb\u5373\u91cd\u8bd5",
        "no_data": "\u65e0\u6570\u636e",
        "no_risk_data_available": "\u6682\u65e0\u98ce\u9669\u6570\u636e\u3002",
        "highest_risk_account": "\u6700\u9ad8\u98ce\u9669\u8d26\u6237\uff1a{client_name} ({client_id}) \u5206\u6570 {score:.2f}\u3002",
        "risk_mix_summary": "\u98ce\u9669\u5206\u5e03\uff1a\u9ad8 {high}\uff0c\u4e2d {medium}\uff0c\u4f4e {low}\u3002",
        "health_mix_prefix": "\u5065\u5eb7\u5206\u5e03\uff1a",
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

selected_tier = "All"
selected_health = "All"
sort_by = "recency_days"
use_foundry = True
max_discount_pct = 8
if "default_action_owner" not in st.session_state:
    st.session_state["default_action_owner"] = "Account Manager"

st.sidebar.subheader("AI Focus")
with st.sidebar.expander("Advanced filters (optional)", expanded=False):
    selected_tier = st.selectbox(tr(ui_lang, "filter_tier"), ["All"] + sorted([str(x) for x in view["tier"].dropna().unique().tolist()]))
    selected_health = st.selectbox(tr(ui_lang, "filter_health"), ["All"] + sorted([str(x) for x in view["health"].dropna().unique().tolist()]))
    sort_by = st.selectbox(tr(ui_lang, "sort_by"), ["client_name", "recency_days", "drop_pct", "monetary_90d"])

with st.sidebar.expander("AI agent settings (optional)", expanded=False):
    use_foundry = True
    st.caption("Foundry-only mode enabled (local rule-based fallback disabled).")
    max_discount_pct = st.slider(tr(ui_lang, "max_discount"), 1, 20, 8)
    st.text_input("Default action owner", key="default_action_owner")

st.sidebar.caption("Token provided: AI Agent unlocked")
language = ui_lang

filtered = view.copy()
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

pending_client_label = st.session_state.pop("pending_selected_client_label", None)
if pending_client_label in options:
    st.session_state["selected_client_label"] = pending_client_label
if st.session_state.get("selected_client_label") not in options:
    st.session_state["selected_client_label"] = options[0]
selected_label = st.sidebar.selectbox(
    tr(ui_lang, "select_client_id"),
    options,
    key="selected_client_label",
    help="Search by client ID or name, then ask the AI agent directly below.",
)
selected_id = selected_label.split(" | ", 1)[0]
ctx = get_context_cached(selected_id, dealer_map, dealers, metrics, tx, engagements, tasks, products)
chat_history_by_client = st.session_state.setdefault("chat_history_by_client", {})
chat_history = chat_history_by_client.setdefault(selected_id, [])
thread_id_by_client = st.session_state.setdefault("chat_thread_id_by_client", {})
chat_thread_id = thread_id_by_client.setdefault(selected_id, f"{selected_id}-{uuid4().hex[:12]}")

attention_top5 = rank_attention_accounts(filtered, top_n=5)

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    metric_card(tr(ui_lang, "client"), f"{ctx.get('client_name')} ({ctx.get('client_id')})", tr(ui_lang, "name_id"), style_key="client")
with c2:
    metric_card(tr(ui_lang, "tier"), ctx.get("tier", "-"), tr(ui_lang, "account_segment"), style_key="tier")
with c3:
    metric_card(tr(ui_lang, "health"), ctx.get("health", "-"), tr(ui_lang, "account_status"), style_key="health")
with c4:
    metric_card(tr(ui_lang, "risk_score"), ctx.get("risk_score", "-"), tr(ui_lang, "risk_weighted"), style_key="risk")
with c5:
    metric_card(tr(ui_lang, "wallet_opp"), ctx.get("wallet_opportunity_score", "-"), tr(ui_lang, "wallet_potential"), style_key="wallet")

default_prompt = normalize_prompt_text(
    f"Give me a concise risk diagnosis for {ctx.get('client_name')} ({ctx.get('client_id')}) "
    "and recommend the top 3 actions to protect revenue and grow wallet this month."
)
suggested_prompts = [
    normalize_prompt_text(
        f"Give concise risk diagnosis for {ctx.get('client_name')} ({ctx.get('client_id')}) "
        "and the top 3 actions for this week."
    ),
    normalize_prompt_text(
        f"For {ctx.get('client_name')} ({ctx.get('client_id')}), list 3 retention or growth actions "
        "with what, why, when, and evidence fields."
    ),
    normalize_prompt_text(
        "Manager Focus: Show Bottom 5 Accounts Needing Attention in a table."
    ),
]
pending_agent_prompt = st.session_state.pop("pending_agent_prompt_draft", None)
if st.session_state.get("agent_prompt_client") != selected_id:
    st.session_state["agent_prompt_draft"] = ""
    st.session_state["agent_prompt_client"] = selected_id
if pending_agent_prompt:
    st.session_state["agent_prompt_draft"] = normalize_prompt_text(pending_agent_prompt)
    st.session_state["agent_prompt_client"] = selected_id
if st.session_state.pop("pending_clear_agent_prompt", False):
    st.session_state["agent_prompt_draft"] = ""

with st.container(key="ai_chat_shell"):
    st.markdown('<div class="chat-shell-title">AI Agent Workspace</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="chat-shell-subtitle">Pick a suggested question below or type your own to get fast, account-specific guidance.</div>',
        unsafe_allow_html=True,
    )
    st.caption("Recommended questions")

    with st.container(key="ai_suggest_grid"):
        q1, q2, q3 = st.columns(3)
        with q1:
            if st.button(suggested_prompts[0], key="agent_suggested_q1", use_container_width=True):
                st.session_state["agent_prompt_draft"] = normalize_prompt_text(suggested_prompts[0])
        with q2:
            if st.button(suggested_prompts[1], key="agent_suggested_q2", use_container_width=True):
                st.session_state["agent_prompt_draft"] = normalize_prompt_text(suggested_prompts[1])
        with q3:
            if st.button(suggested_prompts[2], key="agent_suggested_q3", use_container_width=True):
                st.session_state["agent_prompt_draft"] = normalize_prompt_text(suggested_prompts[2])

    with st.container(key="ai_chat_transcript"):
        h1, h2 = st.columns([8, 2])
        with h1:
            st.caption("Conversation")
        with h2:
            if st.button("Clear chat", key=f"agent_clear_chat_{selected_id}", use_container_width=True):
                chat_history_by_client[selected_id] = []
                thread_id_by_client[selected_id] = f"{selected_id}-{uuid4().hex[:12]}"
                st.session_state.pop("agent_out", None)
                st.session_state.pop("agent_live_actions", None)
                st.session_state.pop("agent_action_notice", None)
                st.session_state.pop("agent_warning", None)
                st.session_state.pop("agent_response_id", None)
                st.session_state.pop("manager_table_notice_text", None)
                st.session_state.pop("manager_table_notice_type", None)
                st.session_state["agent_source"] = ""
                st.session_state["agent_prompt_used"] = ""
                st.session_state["pending_clear_agent_prompt"] = True
                st.rerun()
        with st.container(key="ai_chat_scroll"):
            if not chat_history:
                st.caption("No chat yet. Ask your first question.")
            else:
                for turn_idx, turn in enumerate(chat_history[-12:]):
                    q_txt = html_safe(turn.get("question", ""))
                    mode_txt = str(turn.get("mode", "action"))
                    answer_raw = str(turn.get("answer", ""))
                    if mode_txt == "explainer":
                        focus_guess = detect_insight_focus(turn.get("question", ""))
                        answer_raw = ensure_explainer_structure(answer_raw, ctx, focus=focus_guess)
                    if mode_txt not in ["manager_table", "compare"]:
                        answer_raw = clean_explainer_text(answer_raw)
                    if mode_txt == "explainer":
                        # Never show raw tag-like artifacts in explainer cards.
                        decoded = html.unescape(str(answer_raw or ""))
                        if re.search(r"(?i)(<[^>]+>|&lt;|&gt;|&amp;lt;|/?div>|/?span>|<br|</div|margin-top:6px; white-space:normal; line-height:1.5;)", decoded):
                            focus_guess = detect_insight_focus(turn.get("question", ""))
                            answer_raw = build_explainer_fallback(ctx, focus=focus_guess)
                        if isinstance(turn, dict):
                            turn["answer"] = answer_raw
                    a_txt = html_safe(answer_raw)
                    if q_txt:
                        st.markdown(
                            f"""
                            <div class="chat-bubble-user">
                                <b>You</b><br>{q_txt}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    ai_meta = ""
                    if mode_txt not in ["manager_table", "compare", "explainer"]:
                        ai_meta = (
                            f"<b>{tr(ui_lang, 'status')}:</b> {html_safe(turn.get('status', '-'))} | "
                            f"<b>{tr(ui_lang, 'risk_confidence')}:</b> {float(_safe_float(turn.get('risk_confidence', 0))):.2f}"
                        )
                    if mode_txt == "explainer":
                        explainer_text = clean_explainer_text(answer_raw)
                        explainer_text = re.sub(r"[<>]", "", explainer_text).strip()
                        if not explainer_text:
                            focus_guess = detect_insight_focus(turn.get("question", ""))
                            explainer_text = build_explainer_fallback(ctx, focus=focus_guess)
                        with st.container(key=f"explainer_safe_card_{selected_id}_{turn_idx}"):
                            st.markdown("**AI Agent**")
                            st.text(explainer_text)
                    else:
                        body_html = (
                            f'<div style="margin-top:6px; white-space:normal; line-height:1.5;">{a_txt.replace(chr(10), "<br>")}</div>'
                            if mode_txt not in ["manager_table", "compare"]
                            else ""
                        )
                        st.markdown(
                            f"""
                            <div class="chat-bubble-ai">
                                <b>AI Agent</b><br>
                                {ai_meta}
                                {body_html}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    render_payload = turn.get("render_payload", {}) if isinstance(turn, dict) else {}
                    if mode_txt == "compare" and isinstance(render_payload, dict) and render_payload.get("compare_rows"):
                        render_compare_template(render_payload, lang=ui_lang)
                    elif mode_txt == "manager_table" and isinstance(render_payload, dict):
                        render_manager_focus_template(render_payload, lang=ui_lang)

    with st.container(key="ai_prompt_area"):
        agent_prompt_draft = st.text_area(
            "Ask the AI agent",
            key="agent_prompt_draft",
            height=110,
            placeholder="Ask the AI Agent.",
            help="Type your question once and get risk insight plus recommended actions in this same screen.",
        )

    with st.container(key="ai_chat_actions"):
        run_agent = st.button("Get insight", type="primary", use_container_width=True)
if run_agent:
    st.session_state["agent_prompt_used"] = normalize_prompt_text((agent_prompt_draft or "").strip() or default_prompt)
    st.session_state["pending_clear_agent_prompt"] = True
    st.session_state["pending_post_insight_refresh"] = True

if "agent_prompt_used" not in st.session_state:
    st.session_state["agent_prompt_used"] = normalize_prompt_text((agent_prompt_draft or "").strip() or default_prompt)

client_changed = st.session_state.get("agent_client_id") != selected_id
if client_changed:
    st.session_state.pop("agent_out", None)
    st.session_state.pop("agent_live_actions", None)
    st.session_state.pop("agent_action_notice", None)
    st.session_state.pop("manager_table_notice_text", None)
    st.session_state.pop("manager_table_notice_type", None)
    st.session_state["agent_prompt_used"] = normalize_prompt_text((agent_prompt_draft or "").strip() or default_prompt)
    st.session_state["agent_client_id"] = selected_id
    st.session_state["agent_source"] = ""
    st.session_state["agent_warning"] = ""
    st.session_state["agent_response_id"] = None
    st.session_state["agent_response_mode"] = "action"

should_run_agent = run_agent

if should_run_agent:
    prompt_for_agent = st.session_state.get("agent_prompt_used", default_prompt)
    response_mode = detect_response_mode(prompt_for_agent)
    insight_focus = detect_insight_focus(prompt_for_agent) if response_mode == "explainer" else "general"
    compare_requested = response_mode == "compare"
    manager_table_requested = response_mode == "manager_table"
    recent_turns = chat_history[-6:] if isinstance(chat_history, list) else []
    spinner_msg = "Preparing company comparison..." if compare_requested else ("Preparing Manager Focus table..." if manager_table_requested else "AI agent is generating insight...")
    with st.spinner(spinner_msg):
        if compare_requested:
            compare_out = build_compare_payload(
                prompt_for_agent,
                filtered,
                selected_id,
                dealer_map,
                dealers,
                metrics,
                tx,
                engagements,
                tasks,
                products,
                lang=ui_lang,
            )
            st.session_state["agent_source"] = "compare_template"
            st.session_state["agent_warning"] = ""
            st.session_state["agent_response_id"] = None
            st.session_state["agent_out"] = compare_out
            st.session_state["agent_live_actions"] = []
            st.session_state.pop("agent_action_notice", None)
            st.session_state["agent_client_id"] = selected_id
            st.session_state["agent_response_mode"] = "compare"
            append_chat_turn(chat_history, prompt_for_agent, compare_out, mode="compare")
        elif manager_table_requested:
            top5_action_cache = st.session_state.setdefault("top5_ai_actions", {})
            failed = 0
            if not attention_top5.empty:
                for _, r in attention_top5.iterrows():
                    dealer_id = r.get("client_id")
                    c = get_context_cached(dealer_id, dealer_map, dealers, metrics, tx, engagements, tasks, products)
                    prompt = (
                        f"For {c.get('client_name')} ({c.get('client_id')}), propose 3 practical next-best actions "
                        "for immediate account handling. Keep actions execution-focused and data-grounded."
                    )
                    try:
                        ai_out = foundry_ChatGpt(
                            c,
                            language=language,
                            access_token=manual_foundry_token,
                            user_prompt=prompt,
                            recent_turns=recent_turns,
                            response_mode="action",
                            thread_id=chat_thread_id,
                        )
                        ai_out = normalize_output(ai_out)
                        best_action = select_manager_primary_action(c, ai_out.get("next_best_actions", []))
                        top5_action_cache[str(dealer_id)] = normalize_action_item(best_action)
                    except Exception:
                        failed += 1
                        top5_action_cache[str(dealer_id)] = normalize_action_item(
                            {
                                "what": "AI action unavailable (retry)",
                                "why": "Foundry request failed for this account.",
                                "when": "Retry now",
                                "evidence_fields": [],
                                "action_confidence": 0.0,
                            }
                        )
            if attention_top5.empty:
                st.session_state["manager_table_notice_type"] = "info"
                st.session_state["manager_table_notice_text"] = "No accounts available to rank."
            elif failed == 0:
                st.session_state["manager_table_notice_type"] = "success"
                st.session_state["manager_table_notice_text"] = "Bottom 5 actions generated from Foundry."
            else:
                st.session_state["manager_table_notice_type"] = "warning"
                st.session_state["manager_table_notice_text"] = (
                    f"Bottom 5 generated with {failed} Foundry failures. Retry Get insight to refresh."
                )
            st.session_state["agent_source"] = "manager_table"
            st.session_state["agent_warning"] = ""
            st.session_state["agent_response_id"] = None
            manager_rows = build_manager_focus_rows(
                attention_top5,
                top5_action_cache,
                dealer_map,
                dealers,
                metrics,
                tx,
                engagements,
                tasks,
                products,
                lang=ui_lang,
            )
            st.session_state["agent_out"] = {
                "mode": "manager_focus_table",
                "risk_summary": st.session_state.get(
                    "manager_table_notice_text",
                    "Showing Bottom 5 Accounts Needing Attention in table format.",
                ),
                "status": "manager_focus",
                "risk_confidence": 1.0,
                "manager_rows": manager_rows,
                "next_best_actions": [],
                "draft_whatsapp": "",
                "draft_email_subject": "",
                "draft_email_body": "",
                "guardrail_warnings": [],
            }
            st.session_state["agent_live_actions"] = []
            st.session_state.pop("agent_action_notice", None)
            st.session_state["agent_client_id"] = selected_id
            st.session_state["agent_response_mode"] = "manager_table"
            append_chat_turn(
                chat_history,
                prompt_for_agent,
                st.session_state.get("agent_out", {}),
                mode="manager_table",
            )
        else:
            try:
                raw_out = foundry_ChatGpt(
                    ctx,
                    language=language,
                    access_token=manual_foundry_token,
                    user_prompt=prompt_for_agent,
                    recent_turns=recent_turns,
                    response_mode=response_mode,
                    thread_id=chat_thread_id,
                    insight_focus=insight_focus,
                )
                st.session_state["agent_source"] = "foundry"
                st.session_state["agent_warning"] = ""
                st.session_state["agent_response_id"] = raw_out.get("_response_id")
                out = normalize_output(raw_out, response_mode=response_mode)
                if response_mode == "action":
                    out = enforce_language(out, language, ctx.get("client_name", tr(ui_lang, "client")))
                    out = apply_discount_guardrail(out, max_discount_pct)
                else:
                    out["risk_summary"] = ensure_explainer_structure(
                        out.get("risk_summary", ""),
                        ctx,
                        focus=insight_focus,
                    )
                    out["next_best_actions"] = []
                    out["draft_whatsapp"] = ""
                    out["draft_email_subject"] = ""
                    out["draft_email_body"] = ""
                    out["guardrail_warnings"] = []
                st.session_state["agent_out"] = out
                st.session_state["agent_live_actions"] = [normalize_action_item(a) for a in out.get("next_best_actions", [])]
                st.session_state.pop("agent_action_notice", None)
                st.session_state["agent_client_id"] = selected_id
                st.session_state["agent_response_mode"] = response_mode
                append_chat_turn(chat_history, prompt_for_agent, out, mode=response_mode)
            except Exception as e:
                st.session_state["agent_source"] = "foundry_error"
                st.session_state["agent_warning"] = f"Foundry call failed: {str(e)}"
                st.session_state["agent_response_id"] = None
                st.session_state.pop("agent_out", None)
                st.session_state.pop("agent_live_actions", None)
                st.session_state["agent_client_id"] = selected_id
                st.session_state["agent_response_mode"] = response_mode
if st.session_state.pop("pending_post_insight_refresh", False):
    st.rerun()
out = st.session_state.get("agent_out")
has_agent_result = isinstance(out, dict) and st.session_state.get("agent_client_id") == selected_id
is_manager_table_mode = bool(has_agent_result and str(out.get("mode", "")).lower() == "manager_focus_table")
is_compare_mode = bool(has_agent_result and str(out.get("mode", "")).lower() == "compare_view")
agent_response_mode = str(st.session_state.get("agent_response_mode", "action")).lower()
is_explainer_mode = bool(has_agent_result and agent_response_mode == "explainer")
is_action_mode = bool(has_agent_result and agent_response_mode == "action")

if has_agent_result:
    close_col_left, close_col_right = st.columns([8, 2])
    with close_col_right:
        with st.container(key="close_response_shell"):
            if st.button("✕ Close response", key="agent_close_response_btn", use_container_width=True):
                st.session_state.pop("agent_out", None)
                st.session_state.pop("agent_live_actions", None)
                st.session_state.pop("agent_action_notice", None)
                st.session_state.pop("agent_warning", None)
                st.session_state.pop("agent_response_id", None)
                st.session_state.pop("manager_table_notice_text", None)
                st.session_state.pop("manager_table_notice_type", None)
                st.session_state["agent_source"] = ""
                st.session_state["agent_prompt_used"] = ""
                st.session_state["pending_clear_agent_prompt"] = True
                st.session_state["agent_client_id"] = selected_id
                st.rerun()

    agent_source = st.session_state.get("agent_source", "")
    if agent_source == "foundry" and not is_manager_table_mode and not is_explainer_mode and not is_compare_mode:
        st.success(tr(ui_lang, "foundry_connected"))
        if st.session_state.get("agent_response_id"):
            st.caption(f"Foundry Response ID: {st.session_state.get('agent_response_id')}")
    elif st.session_state.get("agent_warning") and not is_manager_table_mode and not is_explainer_mode and not is_compare_mode:
        st.warning(st.session_state.get("agent_warning"))

    if is_manager_table_mode:
        live_actions = []
        out["next_best_actions"] = []
        out["guardrail_warnings"] = []
        st.session_state["agent_live_actions"] = []
        st.session_state["agent_out"] = out
    else:
        live_actions = st.session_state.get("agent_live_actions", [])
        if not isinstance(live_actions, list) or not live_actions:
            live_actions = [normalize_action_item(a) for a in out.get("next_best_actions", [])]
            st.session_state["agent_live_actions"] = live_actions
        out["next_best_actions"] = live_actions
        out = apply_discount_guardrail(out, max_discount_pct)
        st.session_state["agent_out"] = out

    if is_action_mode:
        st.caption(f"Prompt used: {st.session_state.get('agent_prompt_used', default_prompt)}")

    if is_action_mode and not is_manager_table_mode:
        action_notice = st.session_state.pop("agent_action_notice", "")
        if action_notice:
            st.success(action_notice)
    else:
        st.session_state.pop("agent_action_notice", None)

    if is_action_mode and not is_manager_table_mode:
        for w in out.get("guardrail_warnings", []):
            st.warning(w)

    if not is_manager_table_mode and not is_compare_mode:
        if not is_explainer_mode:
            st.markdown("### " + tr(ui_lang, "next_actions"))
            for i, a in enumerate(live_actions):
                ca, cb = st.columns([6, 2])
                with ca:
                    action_card(i + 1, a, lang=ui_lang)
                with cb:
                    with st.container(key=f"accept_btn_shell_{ctx.get('client_id')}_{i}"):
                        accept_clicked = st.button("Accepted", key=f"agent_action_accept_{ctx.get('client_id')}_{i}", use_container_width=True)
                    with st.container(key=f"reject_btn_shell_{ctx.get('client_id')}_{i}"):
                        reject_clicked = st.button("Rejected", key=f"agent_action_reject_{ctx.get('client_id')}_{i}", use_container_width=True)
                    if accept_clicked:
                        accepted_what = a.get("what", f"Action {i + 1}")
                        log_action_feedback(
                            ctx["client_id"],
                            accepted_what,
                            "accepted",
                            "Accepted from action card",
                        )
                        append_action_center_item(
                            ctx.get("client_id"),
                            ctx.get("client_name"),
                            a,
                            owner=st.session_state.get("default_action_owner", "Account Manager"),
                        )
                        if i < len(live_actions):
                            live_actions.pop(i)
                        st.session_state["agent_live_actions"] = live_actions
                        out["next_best_actions"] = live_actions
                        out = apply_discount_guardrail(out, max_discount_pct)
                        st.session_state["agent_out"] = out
                        st.session_state["agent_action_notice"] = f"Accepted and removed: {accepted_what}"
                        st.rerun()
                    if reject_clicked:
                        log_action_feedback(
                            ctx["client_id"],
                            a.get("what", f"Action {i + 1}"),
                            "rejected",
                            "Rejected from action card",
                        )
                        replacement = build_replacement_action(
                            ctx,
                            live_actions,
                            a,
                            language=language,
                            access_token=manual_foundry_token,
                            recent_turns=chat_history[-6:] if isinstance(chat_history, list) else [],
                            thread_id=chat_thread_id,
                        )
                        if replacement is None:
                            st.session_state["agent_action_notice"] = (
                                f"Rejected: {a.get('what', f'Action {i + 1}')} | Foundry replacement unavailable, please retry."
                            )
                        else:
                            live_actions[i] = replacement
                            st.session_state["agent_live_actions"] = live_actions
                            out["next_best_actions"] = live_actions
                            out = apply_discount_guardrail(out, max_discount_pct)
                            st.session_state["agent_out"] = out
                            st.session_state["agent_action_notice"] = (
                                f"Rejected: {a.get('what', f'Action {i + 1}')} | Replaced with: {replacement.get('what', 'New action')}"
                            )
                        st.rerun()

            report_payload = {
                "generated_at_utc": datetime.utcnow().isoformat(),
                "client_id": ctx.get("client_id"),
                "client_name": ctx.get("client_name"),
                "status": out.get("status"),
                "risk_confidence": out.get("risk_confidence"),
                "risk_summary": out.get("risk_summary"),
                "actions": live_actions,
                "user_prompt": st.session_state.get("agent_prompt_used", default_prompt),
            }
            report_json = json.dumps(report_payload, ensure_ascii=False, indent=2)
            actions_df = pd.DataFrame(live_actions)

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

            cwa, cem = st.columns(2)
            wa_text = out.get("draft_whatsapp", "")
            em_subject = out.get("draft_email_subject", "")
            em_body = out.get("draft_email_body", "")

            with cwa:
                with st.container(key="wa_draft_shell"):
                    st.markdown('<div class="draft-title"><span class="draft-icon wa">W</span>' + tr(ui_lang, "wa_draft") + "</div>", unsafe_allow_html=True)
                    st.text_area("WhatsApp", value=wa_text, height=180)
                    st.link_button("🟢 " + tr(ui_lang, "open_wa"), f"https://wa.me/?text={quote(wa_text)}")

            with cem:
                with st.container(key="email_draft_shell"):
                    st.markdown('<div class="draft-title"><span class="draft-icon gmail">M</span>' + tr(ui_lang, "email_draft") + "</div>", unsafe_allow_html=True)
                    st.text_input(tr(ui_lang, "email_subject"), value=em_subject)
                    st.text_area(tr(ui_lang, "email_body"), value=em_body, height=180)
                    gmail_link = f"https://mail.google.com/mail/?view=cm&fs=1&su={quote(em_subject)}&body={quote(em_body)}"
                    st.link_button("📧 " + tr(ui_lang, "open_gmail"), gmail_link)
else:
    if st.session_state.get("agent_warning"):
        st.warning(st.session_state.get("agent_warning"))
    st.info("No insight yet. Click Get insight or choose a recommended question.")

if has_agent_result and not is_manager_table_mode and is_action_mode and bool(st.session_state.get("agent_live_actions", [])):
    with st.container(key="action_center_shell"):
        st.markdown('<div class="action-center-title">AI Action Center</div>', unsafe_allow_html=True)
        action_center_df = load_action_center_items()
        selected_client_id = str(ctx.get("client_id", "")).strip()
        if not action_center_df.empty and "client_id" in action_center_df.columns:
            action_center_df = action_center_df[
                action_center_df["client_id"].astype(str).str.strip() == selected_client_id
            ].copy()
        if action_center_df.empty:
            st.caption(
                f"No accepted actions in queue yet for {selected_client_id}. "
                "Accept an action card to push it into execution."
            )
        else:
            open_count = int((action_center_df["status"].astype(str).str.lower() == "open").sum()) if "status" in action_center_df.columns else 0
            prog_count = int((action_center_df["status"].astype(str).str.lower() == "in_progress").sum()) if "status" in action_center_df.columns else 0
            done_count = int((action_center_df["status"].astype(str).str.lower() == "done").sum()) if "status" in action_center_df.columns else 0
            ac1, ac2, ac3 = st.columns(3)
            ac1.metric("Open", open_count)
            ac2.metric("In Progress", prog_count)
            ac3.metric("Done", done_count)
            st.caption("Use the status dropdown on each card to update queue progress.")
            status_choices = ["open", "in_progress", "done", "cancelled"]
            queue_rows = action_center_df.head(80).to_dict("records")
            for i in range(0, len(queue_rows), 2):
                grid_l, grid_r = st.columns(2)
                pair = queue_rows[i:i + 2]
                for card_col, row in zip([grid_l, grid_r], pair):
                    queue_id = str(row.get("queue_id", ""))
                    status_now = str(row.get("status", "open")).strip().lower()
                    if status_now not in status_choices:
                        status_now = "open"
                    status_cls = f"status-{status_now}"
                    status_label = status_now.replace("_", " ").title()

                    what_txt = html_safe(row.get("action_what", "-"))
                    why_txt = html_safe(row.get("action_why", "-"))
                    when_txt = html_safe(row.get("action_when", "-"))
                    ts_txt = html_safe(format_action_center_timestamp(row.get("timestamp", "")))
                    owner_txt = html_safe(row.get("owner", "Account Manager"))

                    status_key = f"action_center_status_{queue_id}"
                    if status_key not in st.session_state:
                        st.session_state[status_key] = status_now

                    with card_col:
                        with st.container(key=f"queue_item_shell_{queue_id}"):
                            st.markdown(
                                f"""
                                <div class="queue-title">{what_txt}</div>
                                <div style="margin-bottom:8px;"><span class="status-pill {status_cls}">{status_label}</span></div>
                                <div class="queue-meta">
                                    <div><b>Why</b><br>{why_txt}</div>
                                    <div><b>When</b><br>{when_txt}</div>
                                    <div><b>Timestamp</b><br>{ts_txt}</div>
                                    <div><b>Owner</b><br>{owner_txt}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            st.caption("Status")
                            new_status = st.selectbox(
                                f"Status {queue_id}",
                                status_choices,
                                key=status_key,
                                format_func=lambda x: x.replace("_", " ").title(),
                                label_visibility="collapsed",
                            )
                            if new_status != status_now:
                                update_action_center_status(queue_id, new_status)
                                st.success(f"Updated status to {new_status.replace('_', ' ').title()}.")
                                st.rerun()

with st.expander("Portfolio insights (optional)", expanded=False):
    filter_sig = (selected_tier, selected_health, sort_by, len(filtered))
    if st.session_state.get("portfolio_filter_sig") != filter_sig:
        st.session_state["portfolio_filter_sig"] = filter_sig
        st.session_state["portfolio_insights_loaded"] = False

    if st.button("Load portfolio insights", key="load_portfolio_insights_btn"):
        st.session_state["portfolio_insights_loaded"] = True

    if not st.session_state.get("portfolio_insights_loaded", False):
        st.caption("Portfolio calculations are paused for speed. Click Load portfolio insights when needed.")
    else:
        cols = ["bu", "kam_client_name", "client_name", "client_id", "tier", "health", "recency_days", "drop_pct", "monetary_90d"]
        render_portfolio_html_table("Filtered Portfolio Snapshot", filtered[cols], max_rows=40, lang=ui_lang)

        portfolio_rows = []
        wallet_rows = []
        for _, r in filtered.iterrows():
            c = get_context_cached(r["client_id"], dealer_map, dealers, metrics, tx, engagements, tasks, products)
            portfolio_rows.append(
                {
                    "client_name": c["client_name"],
                    "client_id": c["client_id"],
                    "tier": c.get("tier"),
                    "health": c.get("health"),
                    "risk_score": c.get("risk_score"),
                    "monetary_90d": _safe_float(c.get("monetary_90d")),
                }
            )
            wallet_rows.append(
                {
                    "client_name": c["client_name"],
                    "client_id": c["client_id"],
                    "wallet_opportunity_score": c.get("wallet_opportunity_score"),
                    "cross_sell_gaps": ", ".join(c.get("cross_sell_gaps", [])),
                }
            )

        q = pd.DataFrame(portfolio_rows)
        if len(q):
            q = q.sort_values("risk_score", ascending=False)
        oq = pd.DataFrame(wallet_rows)
        if len(oq):
            oq = oq.sort_values("wallet_opportunity_score", ascending=False)

        if len(q):
            p1, p2 = st.columns(2)
            with p1:
                render_portfolio_html_table("Top Risk Accounts", q, max_rows=10, lang=ui_lang)
            with p2:
                render_portfolio_html_table("Top Wallet Opportunities", oq, max_rows=10, lang=ui_lang)

            st.markdown("#### AI Risk Insights")
            for msg in build_risk_radar_insights(q, lang=ui_lang):
                st.markdown(f"- {msg}")

st.caption(f"Feedback records are stored in: {FEEDBACK_FILE}")
