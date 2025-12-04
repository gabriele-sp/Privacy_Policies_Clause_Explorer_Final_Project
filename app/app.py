# Basic imports
import re
import os
import json
import pandas as pd
import streamlit as st
from typing import List, Dict, Any

# Imports for ML modeling
from joblib import load, dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

# Imports for GenAI
from openai import OpenAI
from dotenv import load_dotenv


# Suppress warnings for cleaner output
import warnings
warnings.filterwarnings("ignore")
# app/streamlit_app.py

# -----------------------------
# Environment & OpenAI client
# -----------------------------
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI()   # uses OPENAI_API_KEY from environment

# -----------------------------
# Paths and configuration
# -----------------------------

DATA_PATH = "../data/privacy_policies_clean.csv"

# Hypertuned unsupervised models (from 02_ML_Modeling.ipynb)
TFIDF_PATH = "../models/tfidf_privacy_best_clustering.joblib"
KMEANS_PATH = "../models/kmeans_privacy_k8_best.joblib"  # best_k = 8
# Limit how many sections we analyze per run (to control LLM cost/time)
MAX_SECTIONS = 5

# Short descriptions per cluster (adjust based on your notebook inspection)
CLUSTER_LABELS = {
    0: "Data collection & account info",
    1: "Data sharing / third parties",
    2: "User rights & choices",
    3: "Cookies & tracking technologies",
    4: "Security & safeguards",
    5: "Retention & storage",
    6: "Children / special categories",
    7: "General / other clauses",
}


# -----------------------------
# Streamlit UI
# -----------------------------

st.set_page_config(
    page_title="Privacy Policy Clause Explorer",
    layout="wide"
)

st.title("🕵️ Privacy Policy Clause Explorer")
st.write(
    "This app analyzes privacy policy sections using a hypertuned TF-IDF + KMeans model "
    "for clause type discovery, GDPR keyword signals, and an LLM for explanations."
)

# Sidebar: model info + options
st.sidebar.header("Input options")
mode = st.sidebar.radio("Choose input", ["Paste text", "Sample from dataset"])

# -----------------------------
# Load data + hypertuned models
# -----------------------------

@st.cache_resource
def load_data_and_models():
    # Load cleaned dataset
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Please run the data cleaning notebook first."
        )
    df = pd.read_csv(DATA_PATH)

    # Load hypertuned TF-IDF and KMeans
    if not os.path.exists(TFIDF_PATH) or not os.path.exists(KMEANS_PATH):
        raise FileNotFoundError(
            "Hypertuned models not found. "
            "Make sure you ran the ML modeling notebook and saved:\n"
            f"- {TFIDF_PATH}\n- {KMEANS_PATH}"
        )

    tfidf = load(TFIDF_PATH)
    kmeans = load(KMEANS_PATH)

    return df, tfidf, kmeans


df_privacy, tfidf, kmeans = load_data_and_models()

st.sidebar.markdown("---")
st.sidebar.subheader("Model information")
st.sidebar.write(f"Samples in dataset: {len(df_privacy)}")
st.sidebar.write(f"Number of clusters (k): {getattr(kmeans, 'n_clusters', 'N/A')}")

example_companies = (
    df_privacy["company"].dropna().unique().tolist()[:5]
    if "company" in df_privacy.columns
    else []
)
if example_companies:
    st.sidebar.write("Example companies:")
    for c in example_companies:
        st.sidebar.write(f"- {c}")

st.sidebar.markdown("---")
enable_llm = st.sidebar.checkbox("Enable LLM explanations", value=True)

if not api_key and enable_llm:
    st.sidebar.warning("OPENAI_API_KEY not found. LLM explanations will fall back to a placeholder.")

raw_text = ""

if mode == "Paste text":
    raw_text = st.text_area(
        "Paste your privacy policy text here:", height=250
    )
else:
    st.sidebar.write("Pick a sample section from the Hugging Face dataset.")
    idx = st.sidebar.number_input(
        "Row index",
        min_value=0,
        max_value=len(df_privacy) - 1,
        value=0,
        step=1,
    )
    sample_row = df_privacy.iloc[int(idx)]
    st.write("**Sample company:**", sample_row.get("company", "N/A"))
    st.write("**Original section:**")
    st.write(sample_row.get("clause_clean", sample_row.get("clause", "")))
    raw_text = sample_row.get("clause_clean", sample_row.get("clause", ""))

# -----------------------------
# GDPR keyword flags & risk
# -----------------------------

def flag(text, pattern):
    return bool(re.search(pattern, text, flags=re.IGNORECASE))


def gdpr_flags(text: str):
    text_clean = str(text)
    return {
        "mentions_collect": flag(text_clean, r"\bcollect"),
        "mentions_share": flag(text_clean, r"\bshare|disclose|sell"),
        "mentions_rights": flag(text_clean, r"\bright"),
        "mentions_delete": flag(text_clean, r"\bdelete|erase|erasure"),
        "mentions_cookies": flag(text_clean, r"\bcookie"),
    }


def gdpr_risk(flags: dict) -> str:
    has_share = flags["mentions_share"]
    has_rights = flags["mentions_rights"]
    has_delete = flags["mentions_delete"]
    has_collect = flags["mentions_collect"]

    # Very simple heuristic
    if has_share and not has_rights and not has_delete:
        return "High"
    if has_collect and has_rights and has_delete:
        return "Low"
    return "Medium"


def risk_badge(risk: str) -> str:
    """Return small HTML badge for risk level."""
    colors = {
        "High": "#ff4b4b",      # red
        "Medium": "#ffa94d",    # orange
        "Low": "#69db7c",       # green
    }
    color = colors.get(risk, "#adb5bd")  # grey default
    return (
        f"<span style='background-color:{color};"
        f"color:white;padding:2px 8px;border-radius:10px;"
        f"font-size:0.8rem;font-weight:600;'>{risk}</span>"
    )


# -----------------------------
# LLM helpers (new client)
# -----------------------------

def llm_explain_and_label(text: str) -> dict:
    """
    Calls the LLM using the new OpenAI client:
    - assigns a semantic category
    - explains the clause
    - identifies concerns

    Returns a dict with: category, explanation, concern.
    """
    categories = [
        "data_collection",
        "data_use",
        "data_sharing",
        "user_rights",
        "cookies_tracking",
        "security",
        "other",
    ]
    cats_str = ", ".join(categories)

    prompt = f"""
You are a privacy policy assistant.

Read the following privacy policy section and:

1. Choose exactly ONE category from this list:
{cats_str}

2. Explain the section in simple, friendly language in 3–5 sentences.

3. If there is any potential privacy concern, mention it briefly.

Return your answer as JSON with keys:
- category
- explanation
- concern
(no extra text).

Section:
{text}
"""

    if not api_key:
        # Return a fallback if no key is set
        return {
            "category": "other",
            "explanation": "LLM explanations are disabled because OPENAI_API_KEY is not configured.",
            "concern": "",
        }

    try:
        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You help users understand privacy policies."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=350,
        )

        response = completion.choices[0].message.content

        # Try to parse JSON directly
        try:
            data = json.loads(response)
        except Exception:
            # fallback if LLM responds with formatting artifacts
            data = {
                "category": "other",
                "explanation": response,
                "concern": ""
            }

        return {
            "category": data.get("category", "other"),
            "explanation": data.get("explanation", ""),
            "concern": data.get("concern", ""),
        }

    except Exception as e:
        return {
            "category": "other",
            "explanation": f"Error calling model: {str(e)}",
            "concern": "",
        }


# -----------------------------
# Improved text splitting helper
# -----------------------------

def split_into_sections(text: str, min_length: int = 60):
    """
    Improved segmentation for privacy policy text.

    Rules:
    - Split on double newlines (paragraphs)
    - Prefer paragraph-level splitting over sentence-level splitting
    - If a paragraph is too long, split by periods
    - Filter out very short fragments
    - Preserve meaningful chunks such as headings and numbered sections
    """
    if not isinstance(text, str):
        return []

    # Normalize spacing
    text = text.replace("\r", "").strip()

    # First: split into paragraphs
    raw_paragraphs = re.split(r"\n\s*\n+", text)
    segments = []

    for para in raw_paragraphs:
        para_clean = para.strip()

        # Skip tiny paragraphs unless they look like headings
        if len(para_clean) < min_length:
            # Keep headings like "1. Data Collection" or ALL CAPS
            if re.match(r"^\d[\.\)]?\s+\w+", para_clean) or para_clean.isupper():
                segments.append(para_clean)
            continue

        # If paragraph is extremely long, fall back to sentence-level splitting
        if len(para_clean) > 400:
            subs = re.split(r"\.\s+", para_clean)
            for s in subs:
                s = s.strip()
                # Filter out very short text fragments
                if len(s) >= min_length:
                    segments.append(s)
        else:
            segments.append(para_clean)

    # Final filtering to remove stray short items
    segments = [seg for seg in segments if len(seg) >= min_length]

    return segments


if st.button("Analyze") and raw_text.strip():
    with st.spinner("Analyzing sections..."):
        sections = split_into_sections(raw_text)

        if not sections:
            st.warning("No sufficiently long sections detected. Try pasting more text.")
        else:
            if len(sections) > MAX_SECTIONS:
                st.info(
                    f"Detected {len(sections)} sections. Showing only the first {MAX_SECTIONS} "
                    f"to keep the analysis fast."
                )
                sections = sections[:MAX_SECTIONS]

            st.write(f"Analyzing {len(sections)} section(s).")

            summary_rows = []

            for i, sec in enumerate(sections, start=1):
                # Vectorize and predict cluster using hypertuned TF-IDF + KMeans
                X_sec = tfidf.transform([sec.lower()])
                cluster_id = int(kmeans.predict(X_sec)[0])
                cluster_label = CLUSTER_LABELS.get(cluster_id, f"Cluster {cluster_id}")

                # GDPR flags & risk
                flags = gdpr_flags(sec)
                risk = gdpr_risk(flags)

                # LLM explanation + label (parsed dict)
                if enable_llm:
                    llm_result = llm_explain_and_label(sec)
                else:
                    llm_result = {
                        "category": "disabled",
                        "explanation": "LLM explanations are disabled for this run.",
                        "concern": "",
                    }

                # Add to summary table data
                summary_rows.append({
                    "Section": i,
                    "Snippet": sec[:80] + ("..." if len(sec) > 80 else ""),
                    "Cluster": cluster_id,
                    "Cluster label": cluster_label,
                    "Risk": risk,
                    "LLM category": llm_result.get("category", "other"),
                })

                header = f"Section {i} – Cluster {cluster_id} ({cluster_label}) – Risk: {risk}"
                with st.expander(header):
                    # Risk badge at top
                    st.markdown(risk_badge(risk), unsafe_allow_html=True)

                    st.write("**Original text:**")
                    st.write(sec)

                    st.write("**GDPR keyword flags:**")
                    st.json(flags)

                    st.write("**LLM semantic category:**", llm_result.get("category", "other"))
                    st.write("**LLM explanation:**")
                    st.write(llm_result.get("explanation", ""))

                    concern = llm_result.get("concern", "")
                    if concern:
                        st.write("**LLM concern:**")
                        st.warning(concern)

            # Summary table below the detailed sections
            if summary_rows:
                st.markdown("---")
                st.subheader("Summary of analyzed sections")
                summary_df = pd.DataFrame(summary_rows)
                st.dataframe(summary_df, use_container_width=True)


# End of app.py

