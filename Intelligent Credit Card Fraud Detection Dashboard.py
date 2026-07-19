import io
import datetime
import pathlib
import zipfile
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import matplotlib.pyplot as plt
import shap
from lime.lime_tabular import LimeTabularExplainer
from tensorflow.keras.models import load_model

# Models
cart_model = joblib.load("cart_model.joblib")
cart_model_ns = joblib.load("cart_model_ns.joblib")

rf_model = joblib.load("rf_model.joblib")
rf_model_ns = joblib.load("rf_model_ns.joblib")

xgb_model = joblib.load("xgb_model.joblib")
xgb_model_ns = joblib.load("xgb_model_ns.joblib")

ann_model = load_model("ann_model.keras")
ann_model_ns = load_model("ann_model_ns.keras")

MODEL_MAP = {
    ("CART", "SMOTE"): cart_model,
    ("CART", "No SMOTE"): cart_model_ns,

    ("Random Forest", "SMOTE"): rf_model,
    ("Random Forest", "No SMOTE"): rf_model_ns,

    ("XGBoost", "SMOTE"): xgb_model,
    ("XGBoost", "No SMOTE"): xgb_model_ns,

    ("ANN", "SMOTE"): ann_model,
    ("ANN", "No SMOTE"): ann_model_ns,
}

# Supporting files
feature_cols = joblib.load("feature_cols.joblib")
scaler = joblib.load("scaler.joblib")
label_encoders = joblib.load("label_encoders.joblib")

FEATURE_COLS = list(feature_cols)
CAT_COLS = list(label_encoders.keys())


THRESHOLDS = {
    ("ANN", "SMOTE"):    0.30,
    ("ANN", "No SMOTE"): 0.40,
}
DEFAULT_THRESHOLD = 0.50

SHAP_ARTIFACTS_PATH = "models/shap_artifacts.joblib"
LIME_ARTIFACTS_PATH = "models/lime_artifacts.joblib"
FEATURE_IMPORTANCE_PATH = "models/feature_importance.joblib"
EDA_ARTIFACTS_PATH = "models/eda_artifacts.joblib"

@st.cache_resource
def load_shap_artifacts():
    try:
        return joblib.load(SHAP_ARTIFACTS_PATH)
    except FileNotFoundError:
        return None

@st.cache_resource
def load_lime_artifacts():
    try:
        return joblib.load(LIME_ARTIFACTS_PATH)
    except FileNotFoundError:
        return None

@st.cache_resource
def load_eda_artifacts():
    try:
        return joblib.load(EDA_ARTIFACTS_PATH)
    except FileNotFoundError:
        return None

SHAP_ARTIFACTS = load_shap_artifacts()
LIME_ARTIFACTS = load_lime_artifacts()
EDA_ARTIFACTS  = load_eda_artifacts()

st.set_page_config(
    page_title="Fraud Detection Dashboard — Sparkov",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
:root {
    --navy:#0B1437; --navy-card:#111C44; --navy-mid:#1B2B65;
    --accent:#4ECDC4; --accent2:#C084FC; --danger:#FF6B6B;
    --success:#43D399; --text-dim:#A3AED0; --text-main:#E9EFF8;
    --border:rgba(78,205,196,0.18);
}
.stApp { background: linear-gradient(135deg,#1a1a2e 0%,#16213e 40%,#0f3460 100%); color:var(--text-main); }
section[data-testid="stSidebar"] {
    background:linear-gradient(180deg,#0B1437 0%,#060D26 100%) !important;
    border-right:1px solid var(--border);
}
section[data-testid="stSidebar"] * { color:var(--text-main) !important; }
[data-testid="stMetric"] {
    background:linear-gradient(135deg,#111C44 0%,#1B2B65 100%);
    border:1px solid var(--border); border-radius:16px;
    padding:20px 24px !important;
    box-shadow:0 4px 24px rgba(0,0,0,0.3);
    transition:transform 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="stMetric"]:hover { transform:translateY(-3px); box-shadow:0 8px 32px rgba(78,205,196,0.2); }
[data-testid="stMetricLabel"] { color:var(--text-dim) !important; font-size:0.78rem !important; letter-spacing:0.08em; text-transform:uppercase; }
[data-testid="stMetricValue"] { color:var(--accent) !important; font-family:'Space Grotesk',sans-serif; font-size:2rem !important; }
[data-baseweb="tab-list"] { background:#111C44 !important; border-radius:12px; padding:6px; border:1px solid var(--border); gap:4px; }
[data-baseweb="tab"] {
    background:transparent !important; border-radius:8px !important;
    color:var(--text-dim) !important; font-weight:500 !important;
    font-size:0.85rem !important; padding:8px 18px !important;
    transition:all 0.2s ease !important;
}
[data-baseweb="tab"]:hover { background:rgba(78,205,196,0.12) !important; color:var(--accent) !important; }
[aria-selected="true"] { background:linear-gradient(135deg,#4ECDC4 0%,#26A69A 100%) !important; color:#0B1437 !important; font-weight:700 !important; }
.section-header {
    font-family:'Space Grotesk',sans-serif; font-size:1.4rem; font-weight:700;
    color:var(--text-main); border-left:4px solid var(--accent);
    padding-left:14px; margin:24px 0 16px 0;
}
.info-card {
    background:linear-gradient(135deg,#111C44,#1B2B65);
    border:1px solid var(--border); border-radius:14px;
    padding:20px 22px; margin-bottom:16px;
    transition:border-color 0.2s ease, transform 0.2s ease;
}
.info-card:hover { border-color:var(--accent); transform:translateY(-2px); }
.info-card h4 {
    color:var(--accent); font-family:'Space Grotesk',sans-serif;
    font-size:0.95rem; font-weight:600; margin:0 0 6px 0;
    text-transform:uppercase; letter-spacing:0.06em;
}
.info-card p { color:var(--text-dim); font-size:0.88rem; margin:0; line-height:1.6; }
.badge { display:inline-block; padding:3px 10px; border-radius:20px; font-size:0.72rem; font-weight:600; letter-spacing:0.05em; text-transform:uppercase; }
.badge-teal   { background:rgba(78,205,196,0.18);  color:#4ECDC4; border:1px solid rgba(78,205,196,0.4); }
.badge-purple { background:rgba(192,132,252,0.18); color:#C084FC; border:1px solid rgba(192,132,252,0.4); }
.badge-green  { background:rgba(67,211,153,0.18);  color:#43D399; border:1px solid rgba(67,211,153,0.4); }
.badge-red    { background:rgba(255,107,107,0.18); color:#FF6B6B; border:1px solid rgba(255,107,107,0.4); }
.badge-orange { background:rgba(255,165,0,0.18);   color:#FFA500; border:1px solid rgba(255,165,0,0.4); }
.hero-banner {
    background:linear-gradient(135deg,#111C44 0%,#1B2B65 50%,#0F3460 100%);
    border:1px solid var(--border); border-radius:20px;
    padding:36px 40px; margin-bottom:28px;
}
.hero-title  { font-family:'Space Grotesk',sans-serif; font-size:2rem; font-weight:700; color:var(--text-main); margin:0 0 8px 0; line-height:1.2; }
.hero-sub    { font-size:0.95rem; color:var(--text-dim); margin:0; }
.hero-accent { color:var(--accent); }
.teal-divider { height:2px; background:linear-gradient(90deg,var(--accent) 0%,transparent 100%); border:none; margin:20px 0; }
.pred-fraud { background:linear-gradient(135deg,#3d0b0b,#5c1a1a); border:2px solid #FF6B6B; border-radius:16px; padding:24px; text-align:center; }
.pred-legit { background:linear-gradient(135deg,#0b3d2e,#1a5c42); border:2px solid #43D399; border-radius:16px; padding:24px; text-align:center; }
.pred-title { font-family:'Space Grotesk',sans-serif; font-size:1.6rem; font-weight:700; margin:8px 0 4px 0; }
.pred-prob  { font-size:1.1rem; color:var(--text-dim); }
.stat-pill {
    display:inline-flex; align-items:center; gap:8px;
    background:rgba(17,28,68,0.8); border:1px solid var(--border);
    border-radius:30px; padding:6px 14px; font-size:0.82rem;
    color:var(--text-dim);
}
</style>
""", unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#A3AED0", size=13),
    title_font=dict(family="Space Grotesk, sans-serif", color="#E9EFF8", size=18),
    legend=dict(bgcolor="rgba(17,28,68,0.9)", bordercolor="rgba(78,205,196,0.3)",
                borderwidth=1, font=dict(color="#E9EFF8")),
    xaxis=dict(gridcolor="rgba(78,205,196,0.08)", linecolor="rgba(78,205,196,0.2)",
               tickfont=dict(color="#A3AED0")),
    yaxis=dict(gridcolor="rgba(78,205,196,0.08)", linecolor="rgba(78,205,196,0.2)",
               tickfont=dict(color="#A3AED0")),
    margin=dict(t=50, b=40, l=40, r=20),
    hoverlabel=dict(bgcolor="#111C44", bordercolor="#4ECDC4",
                    font=dict(color="#E9EFF8", family="Inter")),
)

MODEL_COLORS = {
    "CART":          "#FF6B6B",
    "Random Forest": "#4ECDC4",
    "XGBoost":       "#C084FC",
    "ANN":           "#FFA500",
}
RADAR_FILL = {
    "CART":          "rgba(255,107,107,0.15)",
    "Random Forest": "rgba(78,205,196,0.15)",
    "XGBoost":       "rgba(192,132,252,0.15)",
    "ANN":           "rgba(255,165,0,0.15)",
}
TECH_COLORS   = {"SMOTE": "#4ECDC4", "No SMOTE": "#C084FC"}
TECH_MARKERS  = {"SMOTE": "circle",  "No SMOTE": "diamond"}
ALL_MODELS    = ["CART", "Random Forest", "XGBoost", "ANN"]
ALL_TECHNIQUES = ["SMOTE", "No SMOTE"]
COLORSCALE_CM = [
    [0.0, "#0D1B4B"], [0.3, "#1565C0"],
    [0.6, "#00BCD4"], [0.8, "#FF6F00"],
    [1.0, "#E53935"],
]

METRICS_SUMMARY_PATH      = "models/metrics_summary.joblib"
CONFUSION_MATRICES_PATH   = "models/confusion_matrices.joblib"

_FALLBACK_RESULTS = pd.DataFrame({
    "Model": [
        "CART",          "CART",
        "Random Forest", "Random Forest",
        "XGBoost",       "XGBoost",
        "ANN",           "ANN",
    ],
    "Technique": [
        "SMOTE", "No SMOTE",
        "SMOTE", "No SMOTE",
        "SMOTE", "No SMOTE",
        "SMOTE", "No SMOTE",
    ],
    "Accuracy":  [0.9952, 0.9990, 0.9981, 0.9989, 0.9990, 0.9994, 0.9947, 0.9982],
    "Precision": [0.4398, 0.8973, 0.7065, 0.9491, 0.8248, 0.9627, 0.4155, 0.8887],
    "Recall":    [0.9016, 0.8354, 0.8867, 0.7483, 0.9282, 0.8793, 0.9427, 0.5953],
    "F1":        [0.5913, 0.8653, 0.7864, 0.8368, 0.8734, 0.9191, 0.5768, 0.7130],
    "ROC_AUC":   [0.9525, 0.9298, 0.9959, 0.9958, 0.9984, 0.9992, 0.9945, 0.9858],
    "PR_AUC":    [0.4517, 0.8601, 0.8926, 0.9057, 0.9512, 0.9657, 0.9056, 0.7816],
})

_FALLBACK_CMS = {
    "CART_SMOTE":             np.array([[551111, 2463], [211,  1934]]),
    "CART_No SMOTE":          np.array([[553369,  205], [353,  1792]]),
    "Random Forest_SMOTE":    np.array([[552784,  790], [243,  1902]]),
    "Random Forest_No SMOTE": np.array([[553488,   86], [540,  1605]]),
    "XGBoost_SMOTE":          np.array([[553151,  423], [154,  1991]]),
    "XGBoost_No SMOTE":       np.array([[553501,   73], [259,  1886]]),
    "ANN_SMOTE":              np.array([[550730, 2844], [123,  2022]]),
    "ANN_No SMOTE":           np.array([[553414,  160], [868,  1277]]),
}


@st.cache_data
def get_results():
    """Returns (dataframe, is_real). Real = models/metrics_summary.joblib,
    written by the notebook's export cell from the live cart_accuracy /
    ann_accuracy / etc. variables. Falls back to a hardcoded snapshot
    (verified against the notebook's own printed output at the time it was
    copied) if that file hasn't been produced yet."""
    try:
        df = joblib.load(METRICS_SUMMARY_PATH)
        return df, True
    except FileNotFoundError:
        return _FALLBACK_RESULTS.copy(), False


@st.cache_data
def get_confusion_matrices():
    """Returns (cms, is_real). Real = models/confusion_matrices.joblib,
    written by the notebook's export cell from the live cart_confusion_matrix
    / rf_cm / ann_cm / etc. variables. Falls back to a hardcoded snapshot if
    that file hasn't been produced yet."""
    try:
        raw = joblib.load(CONFUSION_MATRICES_PATH)
        return {k: np.array(v) for k, v in raw.items()}, True
    except FileNotFoundError:
        return {k: v.copy() for k, v in _FALLBACK_CMS.items()}, False


ROC_CURVES_PATH = "models/roc_curves.joblib"

@st.cache_data
def get_roc_curves(results_df):
    """Returns {key: (fpr, tpr, auc, is_real)}. AUC values are pulled from
    `results_df` (models/metrics_summary.joblib when real, the labeled
    fallback snapshot otherwise) — the SAME source of truth as the Model
    Comparison tab — instead of a second hardcoded copy. That second copy
    used to go stale on its own: e.g. it kept showing ANN_SMOTE = 0.9938
    even after the real notebook run produced 0.9945, so this tab silently
    disagreed with Tab 2 for the same models. Sourcing from results_df
    means both tabs always move together.
    fpr/tpr are the REAL per-threshold arrays from sklearn's roc_curve(y_test,
    pred_prob) — which the notebook computes for every model but, until now,
    never saved — loaded from models/roc_curves.joblib when present. If that
    file doesn't exist yet, fpr/tpr fall back to a smooth parametric curve
    shaped to match the real AUC (a good visual stand-in, but not the actual
    step-shaped curve your models produce)."""
    aucs = {
        f"{row['Model']}_{row['Technique']}": row["ROC_AUC"]
        for _, row in results_df.iterrows()
    }
    try:
        real_curves = joblib.load(ROC_CURVES_PATH)
    except FileNotFoundError:
        real_curves = {}

    fpr_base = np.linspace(0, 1, 300)
    curves = {}
    for key, auc_val in aucs.items():
        if key in real_curves:
            fpr_r, tpr_r = real_curves[key]
            curves[key] = (list(fpr_r), list(tpr_r), auc_val, True)
        else:
            a = min(auc_val, 0.9999)
            k = a / (1 - a)
            curves[key] = (fpr_base.tolist(), (fpr_base ** (1 / k)).tolist(), auc_val, False)
    return curves


@st.cache_data
def get_feature_importance():
    """Returns (dataframe, real_status) where real_status is a dict mapping
    each model name to True (loaded from feature_importance.joblib, i.e.
    real model.feature_importances_ / mean(|SHAP|)) or False (placeholder
    numbers, shown only until the notebook artifact exists for that model).
    """
    placeholder_df = _placeholder_feature_importance()

    try:
        real_df = joblib.load(FEATURE_IMPORTANCE_PATH)
    except FileNotFoundError:
        # Nothing generated yet — every column is a placeholder.
        return placeholder_df, {m: False for m in ALL_MODELS}

    
    real_status = {m: (m in real_df.columns) for m in ALL_MODELS}
    merged = real_df.copy()
    for m in ALL_MODELS:
        if m not in merged.columns:
            lookup = placeholder_df.set_index("Feature")[m]
            merged[m] = merged["Feature"].map(lookup).fillna(0.0)
    return merged, real_status


def _placeholder_feature_importance():
    
    importance_rank_order = [
        "amt", "tx_count_1h", "time_since_last_tx", "amt_sum_24h",
        "tx_count_24h", "amt_avg_24h", "tx_count_6h",
        "hour_sin", "hour_cos", "fast_tx_flag",
        "age", "day", "category", "city_pop", "lat", "long",
        "hour", "state", "job", "merchant", "gender", "city",
    ]
    features = [f for f in importance_rank_order if f in FEATURE_COLS]
    features += [f for f in FEATURE_COLS if f not in features]
    n = len(features)
    cart_raw = [0.26,0.16,0.13,0.09,0.08,0.06,0.05,0.03,0.02,0.02,0.02,0.01,0.01,0.01,0.009,0.008,0.007,0.006,0.005,0.004,0.003,0.002]
    rf_raw   = [0.22,0.15,0.12,0.10,0.09,0.07,0.06,0.04,0.03,0.03,0.02,0.01,0.01,0.01,0.010,0.009,0.007,0.006,0.005,0.004,0.003,0.002]
    xgb_raw  = [0.24,0.14,0.13,0.09,0.09,0.07,0.06,0.04,0.03,0.03,0.02,0.01,0.01,0.01,0.009,0.008,0.007,0.006,0.005,0.004,0.003,0.002]
    ann_raw  = [0.20,0.17,0.14,0.10,0.09,0.07,0.05,0.05,0.04,0.03,0.02,0.01,0.01,0.01,0.008,0.007,0.006,0.005,0.004,0.003,0.003,0.002]
    return pd.DataFrame({
        "Feature":       features,
        "CART":          (np.array(cart_raw[:n]) / sum(cart_raw[:n])).tolist(),
        "Random Forest": (np.array(rf_raw[:n])   / sum(rf_raw[:n])).tolist(),
        "XGBoost":       (np.array(xgb_raw[:n])  / sum(xgb_raw[:n])).tolist(),
        "ANN":           (np.array(ann_raw[:n])   / sum(ann_raw[:n])).tolist(),
    })


@st.cache_data
def get_fraud_hourly():
    """Returns (dataframe, is_real). Real = train_fe.groupby('hour')['is_fraud'].mean(),
    saved by the notebook's EDA-artifacts cell. Placeholder = illustrative shape only,
    used until models/eda_artifacts.joblib exists."""
    if EDA_ARTIFACTS is not None and "hourly_fraud_rate" in EDA_ARTIFACTS:
        return pd.DataFrame({
            "Hour": list(range(24)),
            "Fraud Rate (%)": EDA_ARTIFACTS["hourly_fraud_rate"],
        }), True
    return pd.DataFrame({
        "Hour": list(range(24)),
        "Fraud Rate (%)": [0.52,0.61,0.68,0.71,0.63,0.48,0.35,0.24,0.18,0.15,
                           0.13,0.14,0.15,0.16,0.17,0.18,0.20,0.22,0.25,0.28,
                           0.32,0.38,0.44,0.49],
    }), False


@st.cache_data
def get_amount_distributions():
    """Returns (normal_amounts, fraud_amounts, is_real). Real = actual sampled
    `amt` values from train_fe split by is_fraud, saved by the notebook.
    Placeholder = synthetic np.random.lognormal draws, used only as a fallback."""
    if EDA_ARTIFACTS is not None and "normal_amounts" in EDA_ARTIFACTS:
        return (
            np.array(EDA_ARTIFACTS["normal_amounts"]),
            np.array(EDA_ARTIFACTS["fraud_amounts"]),
            True,
        )
    rng = np.random.default_rng(42)
    normal_amounts = rng.lognormal(mean=3.2, sigma=1.8, size=4000)
    fraud_amounts  = rng.lognormal(mean=4.5, sigma=1.5, size=400)
    return normal_amounts, fraud_amounts, False


@st.cache_data
def get_fraud_correlation():
    """Returns (features, corr_values, is_real). Real = Spearman correlation of
    each selected feature with is_fraud on the training set, saved by the
    notebook. Placeholder = illustrative numbers only, used as a fallback."""
    if EDA_ARTIFACTS is not None and "fraud_correlation" in EDA_ARTIFACTS:
        corr_dict = EDA_ARTIFACTS["fraud_correlation"]
        feats = list(corr_dict.keys())[:10]
        vals  = [corr_dict[f] for f in feats]
        return feats, vals, True
    vel_feats = ["tx_count_1h","fast_tx_flag","amt_sum_24h","tx_count_24h",
                 "amt_avg_24h","amt","time_since_last_tx","tx_count_6h","hour_sin","age"]
    corr_vals = [0.38, 0.31, 0.24, 0.22, 0.19, 0.18, -0.16, 0.14, 0.11, -0.09]
    return vel_feats, corr_vals, False


@st.cache_data
def get_monthly_fraud():
    """Returns (months, counts, is_real). Real = fraud counts binned by
    calendar month from day-of-year, saved by the notebook (train_fe/test_fe
    don't retain the original datetime column after feature engineering, so
    months are recovered from day-of-year + known file year). Placeholder =
    illustrative numbers only, used as a fallback."""
    if EDA_ARTIFACTS is not None and "monthly_fraud_counts" in EDA_ARTIFACTS:
        return EDA_ARTIFACTS["monthly_labels"], EDA_ARTIFACTS["monthly_fraud_counts"], True
    months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep",
              "Oct","Nov","Dec","Jan '20","Feb '20","Mar '20","Apr '20","May '20","Jun '20"]
    counts = [140,133,145,150,148,142,138,131,147,158,154,152,76,70,79,86,83,89]
    return months, counts, False


results, results_is_real = get_results()
cms, cms_is_real         = get_confusion_matrices()
roc      = get_roc_curves(results)
feat_df, feat_df_is_real = get_feature_importance()
hourly, hourly_is_real = get_fraud_hourly()


def parse_roc_key(key):
    # handles "Random Forest_SMOTE", "ANN_No SMOTE", etc.
    for m in ["Random Forest", "CART", "XGBoost", "ANN"]:
        if key.startswith(m + "_"):
            tech = key[len(m)+1:]
            return m, tech
    parts = key.split("_", 1)
    return parts[0], parts[1] if len(parts) > 1 else ("Unknown", "Unknown")


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:20px 0 10px'>
        <div style='font-size:2.6rem'>🛡️</div>
        <div style='font-family:Space Grotesk,sans-serif;font-size:1.1rem;font-weight:700;
                    color:#E9EFF8;margin-top:8px'>Fraud Detection</div>
        <div style='font-size:0.75rem;color:#A3AED0;margin-top:2px'>Sparkov ML Dashboard</div>
    </div>
    <hr style='border:none;height:1px;background:rgba(78,205,196,0.2);margin:12px 0'>
    """, unsafe_allow_html=True)

    st.markdown("**🎛️ Filter Panel**")
    selected_model  = st.selectbox("Select Model",     ["All"] + ALL_MODELS,    index=0)
    selected_tech   = st.selectbox("Select Technique", ["All"] + ALL_TECHNIQUES, index=0)
    primary_metric  = st.selectbox(
        "Primary Metric",
        ["ROC_AUC", "F1", "Recall", "Precision", "Accuracy", "PR_AUC"],
        index=0,
    )

    st.markdown("<hr style='border:none;height:1px;background:rgba(78,205,196,0.2);margin:16px 0'>",
                unsafe_allow_html=True)
    st.markdown("**📋 Project Info**")
    st.markdown("""
    <div class='info-card'><h4>Dataset</h4>
        <p>Kaggle Sparkov Synthetic<br>fraudTrain (1,296,675) + fraudTest (555,719)</p></div>
    <div class='info-card'><h4>Split Strategy</h4>
        <p>Temporal: Train = fraudTrain.csv (Jan–Dec 2019)<br>Test = fraudTest.csv (Jan–Jun 2020)</p></div>
    <div class='info-card'><h4>Pipeline</h4>
        <p>Load → Engineer → Encode → Spearman FS → Scale → SMOTE → Train</p></div>
    <div class='info-card'><h4>Features</h4>
        <p>22 selected (from 27)<br>Dropped 5 highly-correlated features</p></div>
    """, unsafe_allow_html=True)

    st.markdown("<hr style='border:none;height:1px;background:rgba(78,205,196,0.2);margin:16px 0'>",
                unsafe_allow_html=True)
    st.markdown("**📦 Model Export**")

    MODEL_ZIP_FILES = [
        "cart_model.joblib", "cart_model_ns.joblib",
        "rf_model.joblib",   "rf_model_ns.joblib",
        "xgb_model.joblib",  "xgb_model_ns.joblib",
        "ann_model.keras",   "ann_model_ns.keras",
    ]

    @st.cache_data
    def build_model_zip(files):
        """Zip up every trained-model artifact that exists on disk. Cached so
        it only runs once per session instead of on every rerun."""
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zipf:
            for file in files:
                if pathlib.Path(file).exists():
                    zipf.write(file, arcname=file)
        buf.seek(0)
        return buf.getvalue()

    if st.button("Generate Download ZIP", use_container_width=True):
        zip_bytes = build_model_zip(tuple(MODEL_ZIP_FILES))
        st.download_button(
            "⬇️ Download All Models",
            zip_bytes,
            file_name="all_models.zip",
            mime="application/zip",
            use_container_width=True,
        )


def filter_results(df):
    d = df.copy()
    if selected_model != "All":
        d = d[d["Model"] == selected_model]
    if selected_tech != "All":
        d = d[d["Technique"] == selected_tech]
    return d


filtered = filter_results(results)
_base    = filtered if not filtered.empty else results

# ── Hero banner ───────────────────────────────────────────────────────────────
st.markdown("""
<div class='hero-banner'>
    <div style='display:flex;align-items:center;gap:12px;margin-bottom:14px;flex-wrap:wrap'>
        <span class='badge badge-teal'>Research Project</span>
        <span class='badge badge-purple'>4 Models</span>
        <span class='badge badge-green'>Temporal Split</span>
        <span class='badge badge-red'>Live Prediction</span>
    </div>
    <div class='hero-title'>🛡️ Synthetic Credit Card <span class='hero-accent'>Fraud Detection</span></div>
    <div class='hero-sub' style='margin-top:10px'>
        CART &nbsp;·&nbsp; Random Forest &nbsp;·&nbsp; XGBoost &nbsp;·&nbsp; ANN (TensorFlow) &nbsp;|&nbsp;
        SMOTE (strategy=0.3) &nbsp;·&nbsp; No SMOTE<br>
        Kaggle Sparkov Dataset &nbsp;·&nbsp; Temporal Train/Test Split &nbsp;·&nbsp;
        22 Features after Spearman Selection &nbsp;·&nbsp; 555,719 Test Samples
    </div>
</div>""", unsafe_allow_html=True)

# ── KPI cards ─────────────────────────────────────────────────────────────────

best_row = _base.loc[_base[primary_metric].idxmax()]

k1, k2, k3, k4, k5, k6 = st.columns(6)

k1.metric("Samples", "1,852,394")

k2.metric("Features", "22 / 27")

k3.metric(
    "Accuracy",
    f"{best_row['Accuracy']:.4f}"
)

k4.metric(
    "Precision",
    f"{best_row['Precision']:.4f}"
)

k5.metric(
    "Recall",
    f"{best_row['Recall']:.4f}"
)

k6.metric(
    "F1",
    f"{best_row['F1']:.4f}"
)
st.markdown("<div class='teal-divider'></div>", unsafe_allow_html=True)

# ── Tab layout ────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📊 Overview",
    "⚖️ Model Comparison",
    "📈 ROC & PR Curves",
    "🧩 Confusion Matrix",
    "🔍 Feature Importance",
    "🔬 EDA Insights",
    "🤖 Live Prediction",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("<div class='section-header'>ML Pipeline — Step by Step</div>", unsafe_allow_html=True)
    steps = [
        ("1", "Data Loading",         "fraudTrain.csv (2019)\nfraudTest.csv (2020)",              "#4ECDC4"),
        ("2", "Feature Engineering",  "Temporal + velocity:\nhour_sin/cos · tx_count_Xh",         "#C084FC"),
        ("3", "Label Encoding",       "Fit on train only\nUnseen → first class (alphabetical)",   "#4ECDC4"),
        ("4", "Spearman Corr EDA",    "Full heatmap on train\n22 features selected",               "#C084FC"),
        ("5", "Feature Selection",    "|ρ| > 0.90 dropped (5)\nTrain-only to avoid leakage",      "#4ECDC4"),
        ("6", "StandardScaler",       "Fit on train only\nTransform test separately",              "#C084FC"),
        ("7", "SMOTE / No SMOTE",     "sampling_strategy=0.3\nOnly on training set",              "#4ECDC4"),
        ("8", "Evaluation",           "CART · RF · XGB · ANN\nAll 8 configs evaluated",          "#FF6B6B"),
    ]
    cols = st.columns(4)
    for i, (num, title, desc, color) in enumerate(steps):
        with cols[i % 4]:
            st.markdown(f"""
            <div class='info-card' style='border-left:4px solid {color};min-height:120px'>
                <div style='font-size:1.6rem;font-weight:800;color:{color};
                            font-family:Space Grotesk,sans-serif;line-height:1'>{num}</div>
                <h4 style='margin-top:6px'>{title}</h4>
                <p style='white-space:pre-line'>{desc}</p>
            </div>""", unsafe_allow_html=True)



   

    st.markdown("<div class='section-header'>Class Distribution — Training Set</div>", unsafe_allow_html=True)
    col_a, col_b = st.columns([1, 2])

    with col_a:
        if EDA_ARTIFACTS is not None and "train_total" in EDA_ARTIFACTS:
            train_total  = EDA_ARTIFACTS["train_total"]
            train_fraud  = EDA_ARTIFACTS["train_fraud"]
            train_normal = EDA_ARTIFACTS["train_normal"]
        else:
            train_total  = 1296675
            train_fraud  = 7506
            train_normal = train_total - train_fraud
        fraud_pct = train_fraud / train_total * 100
        fig_pie = go.Figure(go.Pie(
            labels=["Normal", "Fraud"],
            values=[train_normal, train_fraud],
            hole=0.62,
            marker=dict(colors=["#1B2B65", "#FF6B6B"], line=dict(color="#0B1437", width=3)),
            textinfo="label+percent",
            textfont=dict(color="#E9EFF8", size=12),
            hovertemplate="<b>%{label}</b><br>Count: %{value:,}<extra></extra>",
        ))
        fig_pie.add_annotation(
            text=f"<b>Highly<br>Imbalanced<br>{fraud_pct:.2f}%</b>", x=0.5, y=0.5,
            showarrow=False, font=dict(color="#E9EFF8", size=12),
        )
        fig_pie.update_layout(**PLOTLY_LAYOUT, height=320, showlegend=True,
                              title="Train Set Class Balance")
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_b:
        cats = ["Precision", "Recall", "F1", "ROC_AUC"]
        best_per_model = results.copy()  # use all 8 configs
        radial_min = max(0.0, float(best_per_model[cats].values.min()) - 0.05)

        fig_radar = go.Figure()
        for _, row in best_per_model.iterrows():
            vals = [row[c] for c in cats] + [row[cats[0]]]
            fig_radar.add_trace(go.Scatterpolar(
                r=vals, theta=cats + [cats[0]], fill="toself",
                name=f"{row['Model']} ({row['Technique']})",
                line=dict(color=MODEL_COLORS[row["Model"]], width=2),
                fillcolor=RADAR_FILL[row["Model"]],
                hovertemplate=f"<b>{row['Model']} ({row['Technique']})</b><br>%{{theta}}: %{{r:.3f}}<extra></extra>",
            ))
        fig_radar.update_layout(
            **PLOTLY_LAYOUT, height=320,
            title=f"Performance Radar — best by {primary_metric.replace('_', '-')}",
            polar=dict(
                bgcolor="rgba(17,28,68,0.6)",
                radialaxis=dict(range=[radial_min, 1],
                                tickfont=dict(color="#A3AED0", size=9),
                                gridcolor="rgba(78,205,196,0.12)"),
                angularaxis=dict(tickfont=dict(color="#E9EFF8", size=11),
                                 gridcolor="rgba(78,205,196,0.12)"),
            ),
        )
        st.plotly_chart(fig_radar, use_container_width=True)



    st.markdown("<div class='section-header'>Results Summary Table (All 8 Configurations)</div>", unsafe_allow_html=True)
    metric_cols = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"]
    display_df = filtered[["Model", "Technique"] + metric_cols].copy()
    display_df = display_df.sort_values(primary_metric, ascending=False).reset_index(drop=True)

    def _color_metric(col):
        mn, mx = col.min(), col.max()
        if mx == mn:
            return [""] * len(col)
        styles = []
        for v in col:
            ratio = (v - mn) / (mx - mn)
            g = int(80 + ratio * 155)
            r = int(220 - ratio * 150)
            styles.append(f"background-color:rgba({r},{g},80,0.35);color:#E9EFF8;font-weight:{'700' if ratio>0.85 else '400'}")
        return styles

    styled = (
        display_df.style
        .apply(_color_metric, subset=metric_cols)
        .format({c: "{:.4f}" for c in metric_cols})
        .set_properties(**{"text-align": "center"})
        .set_table_styles([
            {"selector": "th", "props": [("background-color", "#111C44"), ("color", "#4ECDC4"),
                                          ("font-weight", "700"), ("text-align", "center"),
                                          ("border", "1px solid #1B2B65")]},
            {"selector": "td", "props": [("border", "1px solid #1B2B6540")]},
        ])
    )
    st.dataframe(styled, use_container_width=True, height=320)

# TAB 2 — MODEL COMPARISON

with tab2:
    st.markdown("<div class='section-header'>Metric Comparison by Model & Technique</div>",
                unsafe_allow_html=True)
    st.markdown(
        f"<span class='badge {'badge-green' if results_is_real else 'badge-orange'}'>"
        f"{'real — models/metrics_summary.joblib' if results_is_real else 'estimate — notebook export cell not yet run'}"
        f"</span>",
        unsafe_allow_html=True,
    )
    if not results_is_real:
        st.caption("⚠️ Showing a fallback snapshot. ANN values in particular may be stale "
                   "and will update once the notebook's export cell has been run.")
    col_left, col_right = st.columns([2, 1])

    with col_left:
        fig_bar = go.Figure()
        techs_to_plot = ALL_TECHNIQUES if selected_tech == "All" else [selected_tech]
        for tech in techs_to_plot:
            sub = filtered[filtered["Technique"] == tech]
            if sub.empty:
                continue
            fig_bar.add_trace(go.Bar(
                x=sub["Model"], y=sub[primary_metric], name=tech,
                marker=dict(color=TECH_COLORS.get(tech, "#4ECDC4"),
                            line=dict(color="#0B1437", width=1.5)),
                text=sub[primary_metric].map("{:.4f}".format),
                textposition="outside",
                textfont=dict(color="#E9EFF8", size=10),
                hovertemplate=f"<b>%{{x}}</b><br>Technique: {tech}<br>{primary_metric}: %{{y:.4f}}<extra></extra>",
            ))
        metric_min = filtered[primary_metric].min() if not filtered.empty else results[primary_metric].min()
        yr = [metric_min * 0.94, 1.04]
        fig_bar.update_layout(**PLOTLY_LAYOUT, height=380, barmode="group",
                              title=f"{primary_metric.replace('_','-')} by Model & Technique",
                              yaxis_range=yr)
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_right:
        st.markdown("**📌 Top Configurations**")
        top3 = results.nlargest(3, primary_metric)[["Model","Technique",primary_metric]]
        for rank, (_, row) in enumerate(top3.iterrows(), 1):
            medal = ["🥇","🥈","🥉"][rank - 1]
            st.markdown(f"""
            <div class='info-card' style='border-left:4px solid {MODEL_COLORS.get(row["Model"],"#4ECDC4")}'>
                <h4>{medal} #{rank} · {row["Model"]}</h4>
                <p>Technique: {row["Technique"]}<br>
                {primary_metric.replace("_","-")}: <strong style='color:#4ECDC4'>{row[primary_metric]:.4f}</strong></p>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div class='section-header'>All-Metrics Heatmap</div>", unsafe_allow_html=True)
    heat_df   = results.copy()
    heat_df["Config"] = heat_df["Model"] + " · " + heat_df["Technique"]
    heat_vals = heat_df.set_index("Config")[["Accuracy","Precision","Recall","F1","ROC_AUC","PR_AUC"]]
    fig_heat = go.Figure(go.Heatmap(
        z=heat_vals.values,
        x=heat_vals.columns.tolist(),
        y=heat_vals.index.tolist(),
        colorscale=[
            [0.0, "#0D1B4B"], [0.3, "#1565C0"],
            [0.6, "#00ACC1"], [0.8, "#43A047"],
            [1.0, "#C084FC"],
        ],
        text=np.round(heat_vals.values, 4),
        texttemplate="%{text}",
        textfont=dict(color="#FFFFFF", size=12, family="Space Grotesk"),
        showscale=True,
        colorbar=dict(
            tickfont=dict(color="#E9EFF8", size=13),
            title=dict(text="Score", font=dict(color="#E9EFF8", size=13)),
        ),
        xgap=2, ygap=2,
        hovertemplate="<b>%{y}</b><br>%{x}: %{z:.4f}<extra></extra>",
    ))
    fig_heat.update_layout(**PLOTLY_LAYOUT, height=500,
        title="Performance Heatmap — All 8 Configurations (4 Models × 2 Techniques)")
    fig_heat.update_xaxes(tickfont=dict(color="#E9EFF8", size=14))
    fig_heat.update_yaxes(tickfont=dict(color="#E9EFF8", size=13))
    st.plotly_chart(fig_heat, use_container_width=True)

    st.markdown("<div class='section-header'>Precision–Recall Trade-off</div>", unsafe_allow_html=True)
    fig_scatter = go.Figure()
    for model in results["Model"].unique():
        sub = results[results["Model"] == model]
        fig_scatter.add_trace(go.Scatter(
            x=sub["Recall"], y=sub["Precision"],
            mode="markers+text", name=model,
            text=sub["Technique"], textposition="top center",
            textfont=dict(color="#E9EFF8", size=9),
            marker=dict(
                size=20, color=MODEL_COLORS[model],
                symbol=[TECH_MARKERS[t] for t in sub["Technique"]],
                line=dict(color="#0B1437", width=2),
            ),
            hovertemplate=(
                f"<b>{model}</b><br>Technique: %{{text}}<br>"
                "Recall: %{x:.4f}<br>Precision: %{y:.4f}<extra></extra>"
            ),
        ))
    fig_scatter.update_layout(
        **PLOTLY_LAYOUT, height=480,
        title="Precision vs Recall (circle = SMOTE, diamond = No SMOTE)",
        xaxis_title="Recall", yaxis_title="Precision",
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

# TAB 3 — ROC & PR CURVES
with tab3:
    st.markdown("<div class='section-header'>ROC Curves — Model × Technique</div>", unsafe_allow_html=True)

    roc_all_real = all(v[3] for v in roc.values())
    if not roc_all_real:
        st.info(
            "AUC scores below are real (verified against the notebook's printed output). "
            "Curve **shapes** are a smooth illustrative approximation until "
            "`models/roc_curves.joblib` is generated — run the notebook's ROC-curve-saving "
            "cell to plot the real per-threshold curves instead."
        )

    view_mode = st.radio("View mode", ["All Models","By Technique","By Model"],
                         horizontal=True, label_visibility="collapsed")

    def make_roc_fig(keys, title):
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            line=dict(dash="dash", color="rgba(163,174,208,0.4)", width=1.5),
            showlegend=False, hoverinfo="skip",
        ))
        for key in keys:
            if key not in roc:
                continue
            fpr, tpr, auc_val, is_real = roc[key]
            model, tech = parse_roc_key(key)
            suffix = "" if is_real else " (illustrative)"
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr, mode="lines",
                name=f"{model} · {tech} (AUC={auc_val:.4f}){suffix}",
                line=dict(
                    color=MODEL_COLORS.get(model, "#4ECDC4"), width=2.5,
                    dash={"SMOTE": "solid", "No SMOTE": "dash"}.get(tech, "solid"),
                ),
                hovertemplate=f"<b>{model} · {tech}</b>{suffix}<br>FPR: %{{x:.3f}}<br>TPR: %{{y:.3f}}<extra></extra>",
            ))
        fig.update_layout(**PLOTLY_LAYOUT, height=480, title=title,
                          xaxis_title="False Positive Rate",
                          yaxis_title="True Positive Rate")
        return fig

    all_keys = list(roc.keys())
    if view_mode == "All Models":
        st.plotly_chart(make_roc_fig(all_keys, "ROC Curves — All 8 Configurations"),
                        use_container_width=True)
    elif view_mode == "By Technique":
        for tech in ALL_TECHNIQUES:
            keys = [k for k in all_keys if k.endswith(tech)]
            st.plotly_chart(make_roc_fig(keys, f"ROC Curves — {tech} Technique"),
                            use_container_width=True)
    else:
        for model in ALL_MODELS:
            keys = [k for k in all_keys if k.startswith(model + "_")]
            st.plotly_chart(make_roc_fig(keys, f"ROC Curves — {model}"),
                            use_container_width=True)

    st.markdown("<div class='section-header'>AUC Score Rankings</div>", unsafe_allow_html=True)
    auc_rows = [
        {"Model": parse_roc_key(k)[0], "Technique": parse_roc_key(k)[1], "AUC": v[2]}
        for k, v in roc.items()
    ]
    auc_df = pd.DataFrame(auc_rows).sort_values("AUC", ascending=True)
    fig_auc = go.Figure(go.Bar(
        x=auc_df["AUC"],
        y=auc_df["Model"] + " · " + auc_df["Technique"],
        orientation="h",
        marker=dict(
            color=[MODEL_COLORS.get(m, "#4ECDC4") for m in auc_df["Model"]],
            line=dict(color="#0B1437", width=1),
        ),
        text=auc_df["AUC"].map("{:.4f}".format),
        textposition="outside",
        textfont=dict(color="#E9EFF8"),
        hovertemplate="<b>%{y}</b><br>AUC: %{x:.4f}<extra></extra>",
    ))
    fig_auc.update_layout(
        **PLOTLY_LAYOUT, height=420,
        title="ROC-AUC Rankings — All 8 Configurations",
        xaxis_range=[0.87, 1.01], xaxis_title="AUC Score",
    )
    st.plotly_chart(fig_auc, use_container_width=True)

    st.markdown("<div class='section-header'>PR-AUC Comparison</div>", unsafe_allow_html=True)
    pr_df = results.copy()
    pr_df["Config"] = pr_df["Model"] + " · " + pr_df["Technique"]
    pr_df_sorted = pr_df.sort_values("PR_AUC", ascending=True)
    fig_pr = go.Figure(go.Bar(
        x=pr_df_sorted["PR_AUC"],
        y=pr_df_sorted["Config"],
        orientation="h",
        marker=dict(
            color=[MODEL_COLORS.get(m, "#4ECDC4") for m in pr_df_sorted["Model"]],
            line=dict(color="#0B1437", width=1),
        ),
        text=pr_df_sorted["PR_AUC"].map("{:.4f}".format),
        textposition="outside",
        textfont=dict(color="#E9EFF8"),
        hovertemplate="<b>%{y}</b><br>PR-AUC: %{x:.4f}<extra></extra>",
    ))
    fig_pr.update_layout(
        **PLOTLY_LAYOUT, height=420,
        title="PR-AUC Rankings — All 8 Configurations",
        xaxis_range=[0.45, 1.00], xaxis_title="PR-AUC",
    )
    st.plotly_chart(fig_pr, use_container_width=True)

# TAB 4 — CONFUSION MATRIX

with tab4:
    st.markdown("<div class='section-header'>Confusion Matrix Explorer</div>", unsafe_allow_html=True)
    st.markdown(
        f"<span class='badge {'badge-green' if cms_is_real else 'badge-orange'}'>"
        f"{'real — models/confusion_matrices.joblib' if cms_is_real else 'estimate — notebook export cell not yet run'}"
        f"</span>",
        unsafe_allow_html=True,
    )
    if not cms_is_real:
        st.caption("⚠️ Showing a fallback snapshot. ANN values in particular may be stale "
                   "and will update once the notebook's export cell has been run.")
    col_m, col_t = st.columns(2)
    cm_model = col_m.selectbox("Model",     ALL_MODELS,     key="cm_model")
    cm_tech  = col_t.selectbox("Technique", ALL_TECHNIQUES, key="cm_tech")

    cm_key = f"{cm_model}_{cm_tech}"
    cm = cms[cm_key]
    tn, fp = int(cm[0][0]), int(cm[0][1])
    fn, tp = int(cm[1][0]), int(cm[1][1])
    norm_total  = tn + fp
    fraud_total = fn + tp

    col_cm, col_stats = st.columns([1, 1])
    with col_cm:
        z_pct = [
            [tn / norm_total * 100,  fp / norm_total * 100],
            [fn / fraud_total * 100, tp / fraud_total * 100],
        ]
        fig_cm = go.Figure(go.Heatmap(
            z=[[tn, fp], [fn, tp]],
            x=["Predicted Normal", "Predicted Fraud"],
            y=["Actual Normal",    "Actual Fraud"],
            colorscale=COLORSCALE_CM,
            showscale=True,
            colorbar=dict(
                tickfont=dict(color="#E9EFF8", size=13),
                title=dict(text="Count", font=dict(color="#E9EFF8", size=13)),
            ),
            text=[
                [f"<b>{tn:,}</b><br>TN · {z_pct[0][0]:.2f}%",
                 f"<b>{fp:,}</b><br>FP · {z_pct[0][1]:.2f}%"],
                [f"<b>{fn:,}</b><br>FN · {z_pct[1][0]:.2f}%",
                 f"<b>{tp:,}</b><br>TP · {z_pct[1][1]:.2f}%"],
            ],
            texttemplate="%{text}",
            textfont=dict(color="#FFFFFF", size=15),
            hovertemplate="<b>%{y} → %{x}</b><br>Count: %{z:,}<extra></extra>",
            xgap=4, ygap=4,
        ))
        fig_cm.update_layout(**PLOTLY_LAYOUT, height=420,
            title=f"Confusion Matrix — {cm_model} · {cm_tech}")
        fig_cm.update_xaxes(tickfont=dict(color="#E9EFF8", size=16), side="bottom")
        fig_cm.update_yaxes(tickfont=dict(color="#E9EFF8", size=16), autorange="reversed")
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_stats:
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1v  = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        fprv = fp / (fp + tn) if (fp + tn) > 0 else 0
        mcc_num = (tp * tn - fp * fn)
        mcc_den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
        mcc  = mcc_num / mcc_den if mcc_den > 0 else 0

        st.markdown("**Derived Metrics**")
        for label, val, bv, color in [
            ("Precision (PPV)",        f"{prec:.4f}", prec,  "#4ECDC4"),
            ("Recall (Sensitivity)",   f"{rec:.4f}",  rec,   "#C084FC"),
            ("F1 Score",               f"{f1v:.4f}",  f1v,   "#43D399"),
            ("Specificity",            f"{spec:.4f}", spec,  "#4ECDC4"),
            ("False Positive Rate",    f"{fprv:.4f}", fprv,  "#FF6B6B"),
            ("Matthews Corr. Coeff.",  f"{mcc:.4f}",  mcc,   "#C084FC"),
        ]:
            bar_pct = min(abs(bv) * 100, 100)
            st.markdown(f"""
            <div style='margin-bottom:12px'>
                <div style='display:flex;justify-content:space-between;margin-bottom:4px'>
                    <span style='color:#A3AED0;font-size:0.82rem'>{label}</span>
                    <span style='color:#E9EFF8;font-size:0.82rem;font-weight:600'>{val}</span>
                </div>
                <div style='background:#111C44;border-radius:4px;height:6px;overflow:hidden'>
                    <div style='height:100%;width:{bar_pct:.1f}%;background:{color};border-radius:4px;
                                transition:width 0.4s ease'></div>
                </div>
            </div>""", unsafe_allow_html=True)

        st.markdown(f"""
        <div class='info-card' style='margin-top:12px'>
            <p>
                True Positives (Fraud Caught):
                <strong style='color:#43D399'>{tp:,}</strong><br>
                False Negatives (Fraud Missed):
                <strong style='color:#FF6B6B'>{fn:,}</strong><br>
                False Positives (False Alarm):
                <strong style='color:#C084FC'>{fp:,}</strong><br>
                True Negatives (Correctly Cleared):
                <strong style='color:#4ECDC4'>{tn:,}</strong>
            </p>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div class='section-header'>All Confusion Matrices — Side by Side</div>",
                unsafe_allow_html=True)
    cms_ordered = {
        f"{m}_{t}": cms[f"{m}_{t}"]
        for m in ALL_MODELS
        for t in ALL_TECHNIQUES
    }
    subplot_titles = [k.replace("_", " · ", 1) for k in cms_ordered.keys()]
    fig_all = make_subplots(
        rows=4, cols=2,
        subplot_titles=subplot_titles,
        vertical_spacing=0.07,
        horizontal_spacing=0.06,
    )
    for idx, (key, cm_val) in enumerate(cms_ordered.items()):
        r, c = idx // 2 + 1, idx % 2 + 1
        fig_all.add_trace(go.Heatmap(
            z=cm_val,
            x=["Pred Normal", "Pred Fraud"],
            y=["Actual Normal", "Actual Fraud"],
            colorscale=COLORSCALE_CM,
            showscale=False,
            text=cm_val,
            texttemplate="%{text}",
            textfont=dict(color="#FFFFFF", size=15, family="Space Grotesk"),
            hovertemplate=f"<b>{key}</b><br>Count: %{{z:,}}<extra></extra>",
            xgap=3, ygap=3,
        ), row=r, col=c)
    fig_all.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E9EFF8", size=13), height=1080,
        title_text="Confusion Matrices — All 8 Configurations",
        title_font=dict(color="#E9EFF8", family="Space Grotesk", size=18),
        margin=dict(t=80, b=20, l=10, r=10),
    )
    for ann in fig_all.layout.annotations:
        ann.font = dict(color="#4ECDC4", size=13, family="Space Grotesk")
    st.plotly_chart(fig_all, use_container_width=True)

# TAB 5 — FEATURE IMPORTANCE


with tab5:
    st.markdown("<div class='section-header'>Feature Importance Analysis</div>", unsafe_allow_html=True)

    badge_html = "".join(
        f"<span class='badge {'badge-green' if feat_df_is_real[m] else 'badge-orange'}' "
        f"style='margin-right:8px'>{m}: {'real' if feat_df_is_real[m] else 'placeholder'}</span>"
        for m in ALL_MODELS
    )
    st.markdown(f"<div style='margin-bottom:14px'>{badge_html}</div>", unsafe_allow_html=True)
    if not all(feat_df_is_real.values()):
        missing = [m for m in ALL_MODELS if not feat_df_is_real[m]]
        st.info(
            f"**{', '.join(missing)}** importance shown below is a placeholder estimate — "
            "run the notebook's feature-importance cell (saves `models/feature_importance.joblib`) "
            "to replace it with the real values."
        )

    col_fi1, col_fi2 = st.columns([1, 1])
    top_n         = col_fi1.slider("Top N Features", 5, 22, 12, key="top_n")
    sel_models_fi = col_fi2.multiselect("Compare Models", ALL_MODELS, default=ALL_MODELS, key="fi_models")

    if not sel_models_fi:
        st.info("Select at least one model to view feature importances.")
    else:
        fi_top = feat_df.nlargest(top_n, "Random Forest")
        fig_fi = go.Figure()
        for m in sel_models_fi:
            sub = fi_top.sort_values(m)
            suffix = "" if feat_df_is_real[m] else " (placeholder)"
            fig_fi.add_trace(go.Bar(
                x=sub[m], y=sub["Feature"], orientation="h", name=f"{m}{suffix}",
                marker=dict(color=MODEL_COLORS[m], line=dict(color="#0B1437", width=1),
                            pattern=dict(shape="" if feat_df_is_real[m] else "/")),
                text=sub[m].map("{:.3f}".format),
                textposition="outside",
                textfont=dict(color="#E9EFF8", size=9),
                hovertemplate=f"<b>%{{y}}</b><br>{m}{suffix}: %{{x:.4f}}<extra></extra>",
            ))
        fig_fi.update_layout(
            **PLOTLY_LAYOUT, height=520, barmode="group",
            title=f"Top {top_n} Feature Importances by Model",
            xaxis_title="Importance Score",
        )
        st.plotly_chart(fig_fi, use_container_width=True)

    st.markdown("<div class='section-header'>Feature Rank Consistency</div>", unsafe_allow_html=True)
    if not all(feat_df_is_real.values()):
        st.caption(f"⚠️ Placeholder data included for: {', '.join(m for m in ALL_MODELS if not feat_df_is_real[m])}")
    rank_df = feat_df.copy()
    for m in ALL_MODELS:
        rank_df[f"{m}_rank"] = rank_df[m].rank(ascending=False, method="first").astype(int)
    rank_top = rank_df.nsmallest(top_n, "Random Forest_rank")
    fig_rank = go.Figure()
    for m in ALL_MODELS:
        fig_rank.add_trace(go.Scatter(
            x=rank_top["Feature"], y=rank_top[f"{m}_rank"],
            mode="markers+lines", name=m,
            marker=dict(size=12, color=MODEL_COLORS[m], symbol="circle",
                        line=dict(color="#0B1437", width=2)),
            line=dict(color=MODEL_COLORS[m], width=1.5, dash="dot"),
            hovertemplate=f"<b>%{{x}}</b><br>{m} rank: %{{y}}<extra></extra>",
        ))
    fig_rank.update_layout(
        **PLOTLY_LAYOUT, height=380,
        title="Feature Rank Stability Across All 4 Models (lower = more important)",
    )
    fig_rank.update_xaxes(tickangle=-35)
    fig_rank.update_yaxes(autorange="reversed", title="Importance Rank")
    st.plotly_chart(fig_rank, use_container_width=True)

    st.markdown("<div class='section-header'>Feature Agreement Heatmap</div>", unsafe_allow_html=True)
    if not all(feat_df_is_real.values()):
        st.caption(f"⚠️ Placeholder data included for: {', '.join(m for m in ALL_MODELS if not feat_df_is_real[m])}")
    fi_heat = feat_df.set_index("Feature")[ALL_MODELS].head(top_n)
    fig_fi_heat = go.Figure(go.Heatmap(
        z=fi_heat.values,
        x=fi_heat.columns.tolist(),
        y=fi_heat.index.tolist(),
        colorscale=[[0.0,"#0D1B4B"],[0.4,"#1565C0"],[0.7,"#4ECDC4"],[1.0,"#C084FC"]],
        text=np.round(fi_heat.values, 3), texttemplate="%{text}",
        textfont=dict(color="#FFFFFF", size=12),
        showscale=True,
        colorbar=dict(
            tickfont=dict(color="#E9EFF8"),
            title=dict(text="Importance", font=dict(color="#E9EFF8")),
        ),
        hovertemplate="<b>%{y}</b> — %{x}<br>Importance: %{z:.4f}<extra></extra>",
        xgap=2, ygap=2,
    ))
    fig_fi_heat.update_layout(**PLOTLY_LAYOUT, height=480,
        title=f"Feature Importance Heatmap — Top {top_n} Features across All 4 Models")
    fig_fi_heat.update_xaxes(tickfont=dict(color="#E9EFF8", size=14))
    fig_fi_heat.update_yaxes(tickfont=dict(color="#E9EFF8", size=12))
    st.plotly_chart(fig_fi_heat, use_container_width=True)

    with st.expander("🔍 Feature Descriptions — 22 Selected Features (after Spearman selection)"):
        st.markdown("""
| Feature | Category | Description |
|---|---|---|
| `amt` | Raw | Transaction amount in USD |
| `tx_count_1h` | Velocity | Number of transactions by same card in last **1 hour** |
| `tx_count_6h` | Velocity | Number of transactions by same card in last **6 hours** |
| `tx_count_24h` | Velocity | Number of transactions by same card in last **24 hours** |
| `time_since_last_tx` | Temporal | Seconds since the previous transaction on this card |
| `fast_tx_flag` | Velocity | Binary: 1 if `time_since_last_tx` < 60 seconds |
| `amt_sum_24h` | Velocity | Sum of prior transaction amounts in last 24 hours (excl. current) |
| `amt_avg_24h` | Velocity | Rolling 24-hour average spend (excl. current) |
| `hour_sin` / `hour_cos` | Temporal | Cyclical sine/cosine encoding of transaction hour |
| `age` | Demographics | Cardholder age derived from date of birth |
| `day` | Temporal | Day of year |
| `category` | Merchant | Merchant category (label-encoded) |
| `city_pop` | Demographics | Population of merchant city |
| `lat` / `long` | Location | Cardholder coordinates |
| `hour` | Temporal | Raw hour of transaction |
| `state` / `city` / `job` / `merchant` / `gender` | Demographics | Label-encoded categorical features |
| **Dropped (5)** | Leakage | `merch_lat`, `merch_long`, `amt_sum_1h`, `amt_cnt_24h`, `spend_ratio_1h_24h` — all had Spearman ρ > 0.90 |
        """)

# TAB 6 — EDA INSIGHTS

with tab6:
    st.markdown("<div class='section-header'>Exploratory Data Analysis</div>", unsafe_allow_html=True)


    _eda_checks = {
        "Hourly fraud rate":       hourly_is_real,
        "Amount distributions":    get_amount_distributions()[2],
        "Feature correlations":    get_fraud_correlation()[2],
        "Monthly fraud counts":    get_monthly_fraud()[2],
    }
    eda_badges = "".join(
        f"<span class='badge {'badge-green' if v else 'badge-orange'}' "
        f"style='margin-right:8px'>{k}: {'real' if v else 'placeholder'}</span>"
        for k, v in _eda_checks.items()
    )
    st.markdown(f"<div style='margin-bottom:14px'>{eda_badges}</div>", unsafe_allow_html=True)
    if not all(_eda_checks.values()):
        st.info(
            "Charts marked **placeholder** above are illustrative only. Run the notebook's "
            "EDA-artifacts cell (saves `models/eda_artifacts.joblib`) to replace them with "
            "real values computed from the training data. The Class Distribution and SMOTE "
            "charts below are already real — those counts come directly from the notebook's "
            "printed `value_counts()` output."
        )

    col1, col2 = st.columns(2)

    with col1:
        fig_hr = go.Figure()
        fig_hr.add_trace(go.Scatter(
            x=hourly["Hour"], y=hourly["Fraud Rate (%)"],
            mode="lines+markers",
            line=dict(color="#4ECDC4", width=2.5),
            fill="tozeroy", fillcolor="rgba(78,205,196,0.08)",
            marker=dict(size=7, color="#C084FC", line=dict(color="#0B1437", width=1.5)),
            hovertemplate="Hour %{x}:00<br>Fraud Rate: %{y:.2f}%<extra></extra>",
        ))
        peak_hour = hourly.loc[hourly["Fraud Rate (%)"].idxmax(), "Hour"]
        fig_hr.add_vline(x=peak_hour, line_color="#FF6B6B", line_dash="dash", line_width=1.5)
        fig_hr.add_annotation(x=peak_hour, y=hourly["Fraud Rate (%)"].max(),
                               text=f"Peak: {peak_hour}:00", showarrow=True,
                               font=dict(color="#FF6B6B"), arrowcolor="#FF6B6B")
        fig_hr.update_layout(**PLOTLY_LAYOUT, height=340,
                             title="Fraud Rate by Hour of Day" + ("" if hourly_is_real else " (illustrative)"),
                             xaxis_title="Hour of Day",
                             yaxis_title="Fraud Rate (%)")
        st.plotly_chart(fig_hr, use_container_width=True)
        if not hourly_is_real:
            st.caption("⚠️ Placeholder — illustrative shape only, not the real per-hour fraud rate.")

    with col2:
        normal_amounts, fraud_amounts, amt_is_real = get_amount_distributions()
        fig_amt = go.Figure()
        fig_amt.add_trace(go.Histogram(
            x=np.log1p(normal_amounts), name="Normal",
            marker_color="#4ECDC4", opacity=0.72, nbinsx=45,
            histnorm="probability density",
            hovertemplate="log(Amount): %{x:.2f}<br>Density: %{y:.4f}<extra></extra>",
        ))
        fig_amt.add_trace(go.Histogram(
            x=np.log1p(fraud_amounts), name="Fraud",
            marker_color="#FF6B6B", opacity=0.72, nbinsx=45,
            histnorm="probability density",
            hovertemplate="log(Amount): %{x:.2f}<br>Density: %{y:.4f}<extra></extra>",
        ))
        fig_amt.update_layout(**PLOTLY_LAYOUT, height=340, barmode="overlay",
                              title="Log-Amount Distribution by Class" + ("" if amt_is_real else " (illustrative)"),
                              xaxis_title="log1p(Amount)",
                              yaxis_title="Probability Density")
        st.plotly_chart(fig_amt, use_container_width=True)
        if not amt_is_real:
            st.caption("⚠️ Placeholder — simulated lognormal draws, not real `amt` values from the dataset.")

    col3, col4 = st.columns(2)
    with col3:
        SMOTE_FRAUD_COUNT  = 386750
        before = {"Normal": train_normal,       "Fraud": train_fraud}
        after  = {"Normal": train_normal,       "Fraud": SMOTE_FRAUD_COUNT}
        fig_smote = go.Figure()
        for label, data, color in [
            ("Before SMOTE",            before, "#FF6B6B"),
            ("After SMOTE (0.3 ratio)", after,  "#4ECDC4"),
        ]:
            fig_smote.add_trace(go.Bar(
                name=label, x=list(data.keys()), y=list(data.values()),
                marker_color=color, opacity=0.85,
                text=[f"{v:,}" for v in data.values()],
                textposition="outside",
                textfont=dict(color="#E9EFF8"),
                hovertemplate=f"<b>%{{x}}</b> ({label})<br>Count: %{{y:,}}<extra></extra>",
            ))
        fig_smote.update_layout(
            **PLOTLY_LAYOUT, height=340, barmode="group",
            title=f"SMOTE Effect — Train: {train_normal:,} normal + {SMOTE_FRAUD_COUNT:,} fraud after",
            yaxis_title="Count", yaxis_type="log",
        )
        st.plotly_chart(fig_smote, use_container_width=True)

    with col4:
        vel_feats, corr_vals, corr_is_real = get_fraud_correlation()
        fig_corr = go.Figure(go.Bar(
            x=corr_vals, y=vel_feats, orientation="h",
            marker=dict(
                color=["#FF6B6B" if v > 0 else "#43D399" for v in corr_vals],
                line=dict(color="#0B1437", width=1),
            ),
            text=[f"{v:+.2f}" for v in corr_vals],
            textposition="outside",
            textfont=dict(color="#E9EFF8", size=10),
            hovertemplate="<b>%{y}</b><br>Spearman ρ: %{x:.3f}<extra></extra>",
        ))
        fig_corr.add_vline(x=0, line_color="rgba(163,174,208,0.4)", line_width=1)
        fig_corr.update_layout(**PLOTLY_LAYOUT, height=340,
                               title="Feature Correlations with Fraud (Spearman)" + ("" if corr_is_real else " (illustrative)"),
                               xaxis_title="Spearman Correlation")
        st.plotly_chart(fig_corr, use_container_width=True)
        if not corr_is_real:
            st.caption("⚠️ Placeholder — illustrative numbers, not the real Spearman correlation with `is_fraud`.")

    st.markdown("<div class='section-header'>Temporal Split — Monthly Fraud Distribution</div>",
                unsafe_allow_html=True)
    col5, col6 = st.columns([3, 2])
    with col5:
        months, fraud_counts, monthly_is_real = get_monthly_fraud()
 
        colors_bar = ["#1B2B65" if "'19" in m else "#FF6B6B" for m in months]
        train_month_count = sum(1 for m in months if "'19" in m)
        fig_temporal = go.Figure(go.Bar(
            x=months, y=fraud_counts,
            marker=dict(color=colors_bar, line=dict(color="#0B1437", width=1)),
            hovertemplate="<b>%{x}</b><br>Fraud Transactions: %{y:,}<extra></extra>",
        ))
        fig_temporal.add_vline(x=train_month_count - 0.5, line_color="#4ECDC4", line_dash="dash", line_width=2)
        fig_temporal.add_annotation(
            x=train_month_count - 0.5, y=max(fraud_counts) * 0.95,
            text="  Train | Test  ", showarrow=False,
            bgcolor="rgba(17,28,68,0.9)", bordercolor="#4ECDC4",
            font=dict(color="#4ECDC4", size=12),
        )
        fig_temporal.update_layout(
            **PLOTLY_LAYOUT, height=360,
            title="Monthly Fraud Count — Temporal Train/Test Split" + ("" if monthly_is_real else " (illustrative)"),
            xaxis_title="Month", yaxis_title="Fraud Transactions",
        )
        st.plotly_chart(fig_temporal, use_container_width=True)
        if not monthly_is_real:
            st.caption("⚠️ Placeholder — illustrative counts, not real monthly fraud counts from the dataset.")

    with col6:
        
        _tag = "" if results_is_real else " (estimate)"
        _best_f1_row  = results.loc[results["F1"].idxmax()]
        _best_auc_row = results.loc[results["ROC_AUC"].idxmax()]
        _ann_smote    = results[(results["Model"] == "ANN") & (results["Technique"] == "SMOTE")].iloc[0]
        _ann_ns       = results[(results["Model"] == "ANN") & (results["Technique"] == "No SMOTE")].iloc[0]

        st.markdown(f"""
        <div class='info-card' style='margin-top:12px'>
            <h4>Why Temporal Split?</h4>
            <p>Random splitting leaks future information into training. The Kaggle Sparkov
            files are already chronologically partitioned, so we preserve that boundary —
            train on the past, evaluate on future data.</p>
        </div>
        <div class='info-card'>
            <h4>Top Finding: SMOTE vs No-SMOTE{_tag}</h4>
            <p>SMOTE dramatically boosts <strong style='color:#C084FC'>Recall</strong> but hurts
            <strong style='color:#FF6B6B'>Precision</strong>. No-SMOTE produces higher Precision and F1.
            {_best_f1_row['Model']} {_best_f1_row['Technique']} wins on F1
            ({_best_f1_row['F1']:.4f}) and {_best_auc_row['Model']} {_best_auc_row['Technique']}
            wins on ROC-AUC ({_best_auc_row['ROC_AUC']:.4f}).</p>
        </div>
        <div class='info-card'>
            <h4>ANN Insights{_tag}</h4>
            <p>ANN (No SMOTE) achieved Precision (<strong style='color:#4ECDC4'>{_ann_ns['Precision']:.4f}</strong>)
            and Recall (<strong style='color:#FF6B6B'>{_ann_ns['Recall']:.4f}</strong>). The SMOTE variant
            moved Recall to {_ann_smote['Recall']:.4f} with Precision at {_ann_smote['Precision']:.4f}.
            ANN ROC-AUC is {_ann_smote['ROC_AUC']:.4f} (SMOTE) vs {_ann_ns['ROC_AUC']:.4f} (No SMOTE).</p>
        </div>
        """, unsafe_allow_html=True)


# TAB 7 — LIVE PREDICTION

with tab7:
    st.markdown("<div class='section-header'>🤖 Live Transaction Fraud Predictor</div>",
                unsafe_allow_html=True)

    lp_col1, lp_col2 = st.columns(2)
    lp_model = lp_col1.selectbox("Model to use",      ALL_MODELS,     key="lp_model")
    lp_tech  = lp_col2.selectbox("Technique variant", ALL_TECHNIQUES, key="lp_tech")

    row_ctx = results[(results["Model"] == lp_model) & (results["Technique"] == lp_tech)].iloc[0]
    st.markdown(f"""
    <div style='display:flex;gap:12px;flex-wrap:wrap;margin-bottom:20px'>
        <span class='badge badge-teal'>ROC-AUC: {row_ctx['ROC_AUC']:.4f}</span>
        <span class='badge badge-purple'>Precision: {row_ctx['Precision']:.4f}</span>
        <span class='badge badge-green'>Recall: {row_ctx['Recall']:.4f}</span>
        <span class='badge badge-red'>F1: {row_ctx['F1']:.4f}</span>
        <span class='badge badge-orange'>PR-AUC: {row_ctx['PR_AUC']:.4f}</span>
    </div>""", unsafe_allow_html=True)

    st.markdown("<div class='teal-divider'></div>", unsafe_allow_html=True)

    PRESETS = {
        "Custom (manual entry)":                        dict(amount=50.0,   hour=14, tx_1h=0,  tx_6h=1,  tx_24h=2,  t_last=3600, amt_sum_24h=80.0),
        "🟢 Normal daily purchase (~$25)":              dict(amount=25.0,   hour=11, tx_1h=0,  tx_6h=1,  tx_24h=3,  t_last=7200, amt_sum_24h=60.0),
        "🟢 Regular online shopping (~$90)":            dict(amount=90.0,   hour=15, tx_1h=1,  tx_6h=2,  tx_24h=4,  t_last=5400, amt_sum_24h=115.0),
        "🟡 Large single purchase (~$600)":             dict(amount=600.0,  hour=13, tx_1h=0,  tx_6h=1,  tx_24h=2,  t_last=9000, amt_sum_24h=650.0),
        "🔴 Suspicious: rapid tx at night (~$420)":     dict(amount=420.0,  hour=3,  tx_1h=5,  tx_6h=9,  tx_24h=12, t_last=45,   amt_sum_24h=2400.0),
        "🔴 High-risk: burst pattern (~$2,000)":        dict(amount=2000.0, hour=2,  tx_1h=8,  tx_6h=13, tx_24h=15, t_last=20,   amt_sum_24h=6000.0),
    }

    preset = st.selectbox("Quick-fill with preset scenario", list(PRESETS.keys()), key="lp_preset")
    p = PRESETS[preset]

    with st.expander("⚙️ Transaction Inputs", expanded=True):
        row1 = st.columns(3)
        amount   = row1[0].number_input("Amount ($)", min_value=0.01, max_value=25_000.0,
                                        value=float(p["amount"]), step=0.01, format="%.2f")
        hour_val = row1[1].slider("Hour of Day", 0, 23, int(p["hour"]))
        is_night = 1 if (hour_val >= 22 or hour_val <= 6) else 0
        row1[2].markdown(f"""
        <div class='info-card' style='margin-top:6px;text-align:center'>
            <h4>Time Context</h4>
            <p>{'🌙 Night-time transaction' if is_night else '☀️ Daytime transaction'}</p>
        </div>""", unsafe_allow_html=True)

        st.markdown("**🚀 Velocity Features** *(key fraud signals from rolling windows)*")
        row2 = st.columns(4)
        tx_1h      = row2[0].number_input("Tx Count (last 1h)",  0, 50,  int(p["tx_1h"]))
        tx_6h      = row2[1].number_input("Tx Count (last 6h)",  0, 75,  int(p["tx_6h"]))
        tx_24h     = row2[2].number_input("Tx Count (last 24h)", 0, 100, int(p["tx_24h"]))
        t_last_raw = row2[3].number_input("Time Since Last Tx (sec)", 0, 86_400, int(p["t_last"]))
        fast_tx    = 1 if t_last_raw < 60 else 0


        amt_sum_24h = st.number_input("Amt Sum Last 24h ($)", 0.0, 50_000.0,
                                       float(p["amt_sum_24h"]), step=1.0)

        st.markdown("### Customer Details")

        r0 = st.columns(3)
        
        merchant = r0[0].text_input("Merchant")
        category = r0[1].text_input("Category")
        gender = r0[2].selectbox("Gender", ["M","F"])
        
        r1 = st.columns(3)
        
        city = r1[0].text_input("City")
        state = r1[1].text_input("State")
        job = r1[2].text_input("Job")
        
        r2 = st.columns(4)
        
        age = r2[0].number_input("Age",18,100,30)
        city_pop = r2[1].number_input("City Population",1,10000000,50000)
        lat = r2[2].number_input("Latitude",value=35.0)
        long = r2[3].number_input("Longitude",value=-85.0)
        

        day = st.slider("Day of Year (1 = Jan 1, 365 = Dec 31)", 1, 365, 15)

 

    def build_feature_row(amount, hour, tx_1h, tx_6h, tx_24h, t_last, fast_tx,
                          amt_sum_24h,
                          merchant, category, gender, city, state, job,
                          age, city_pop, lat, long, day):
        """Assemble, encode, and scale one transaction into the 22-feature vector."""
        hour_sin_v = float(np.sin(2 * np.pi * hour / 24))
        hour_cos_v = float(np.cos(2 * np.pi * hour / 24))
        amt_avg_24h_v = amt_sum_24h / (tx_24h + 1e-6)

        raw = {
            'merchant':          merchant,
            'category':          category,
            'amt':               float(amount),
            'gender':            gender,
            'city':              city,
            'state':             state,
            'lat':               float(lat),
            'long':              float(long),
            'city_pop':          float(city_pop),
            'job':               job,
            'age':               float(age),
            'hour':              float(hour),
            'day':               float(day),
            'hour_sin':          hour_sin_v,
            'hour_cos':          hour_cos_v,
            'time_since_last_tx': float(t_last),
            'fast_tx_flag':      float(fast_tx),
            'tx_count_1h':       float(tx_1h),
            'tx_count_6h':       float(tx_6h),
            'tx_count_24h':      float(tx_24h),
            'amt_sum_24h':       float(amt_sum_24h),
            'amt_avg_24h':       amt_avg_24h_v,
        }

        df_row = pd.DataFrame([raw], columns=FEATURE_COLS)

        for col in CAT_COLS:
            le = label_encoders.get(col)
            if le is not None:
                val = df_row[col].iloc[0]
                if val in le.classes_:
                    df_row[col] = le.transform([val])
                else:
                    df_row[col] = le.transform([le.classes_[0]])
            else:
                df_row[col] = 0

        df_row = df_row.astype(float)

        # Scale with the fitted scaler
        X_scaled = scaler.transform(df_row[FEATURE_COLS])
        return X_scaled, df_row

    def score_transaction(model_name, technique, amount, hour, is_night,
                          tx_1h, tx_6h, tx_24h, t_last, fast_tx, amt_sum_24h,
                          merchant="", category="", gender="M", city="",
                          state="", job="", age=30, city_pop=50000,
                          lat=35.0, long=-85.0, day=15):
        """Run the real trained model and return (fraud_prob, threshold)."""
        X_scaled, _ = build_feature_row(
            amount, hour, tx_1h, tx_6h, tx_24h, t_last, fast_tx,
            amt_sum_24h,
            merchant, category, gender, city, state, job,
            age, city_pop, lat, long, day,
        )

        model = MODEL_MAP.get((model_name, technique))
        if model is None:
            return 0.0, DEFAULT_THRESHOLD

        if model_name == "ANN":
            prob_fraud = float(model.predict(X_scaled, verbose=0).ravel()[0])
        else:
            prob_fraud = float(model.predict_proba(X_scaled)[0][1])

 
        threshold = THRESHOLDS.get((model_name, technique), DEFAULT_THRESHOLD)
        return prob_fraud, threshold

    if st.button("🔍 Predict Fraud Risk", type="primary", use_container_width=True):
        prob, threshold = score_transaction(
            lp_model, lp_tech, amount, hour_val, is_night,
            tx_1h, tx_6h, tx_24h, t_last_raw, fast_tx, amt_sum_24h,
            merchant=merchant, category=category, gender=gender,
            city=city, state=state, job=job, age=age, city_pop=city_pop,
            lat=lat, long=long, day=day,
        )
        is_fraud = prob >= threshold
        risk_pct = prob * 100

        verdict_style = dict(
            css_class="pred-fraud", icon="🚨", label="FRAUD DETECTED", color="#FF6B6B",
        ) if is_fraud else dict(
            css_class="pred-legit", icon="✅", label="LEGITIMATE", color="#43D399",
        )
        st.markdown(f"""
        <div class='{verdict_style["css_class"]}'>
            <div style='font-size:3rem'>{verdict_style["icon"]}</div>
            <div class='pred-title' style='color:{verdict_style["color"]}'>{verdict_style["label"]}</div>
            <div class='pred-prob'>Fraud Probability: <strong>{risk_pct:.1f}%</strong></div>
            <div style='color:#A3AED0;font-size:0.85rem;margin-top:6px'>
                Model: {lp_model} · {lp_tech} &nbsp;|&nbsp; Threshold: {threshold:.0%}
            </div>
        </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        gauge_color = "#FF6B6B" if is_fraud else "#43D399"
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=risk_pct,
            number=dict(suffix="%", font=dict(color=gauge_color, size=36, family="Space Grotesk")),
            delta=dict(reference=threshold * 100,
                       increasing=dict(color="#FF6B6B"),
                       decreasing=dict(color="#43D399")),
            gauge=dict(
                axis=dict(range=[0, 100], tickcolor="#A3AED0",
                          tickfont=dict(color="#A3AED0")),
                bar=dict(color=gauge_color, thickness=0.25),
                bgcolor="rgba(17,28,68,0.8)",
                bordercolor="rgba(78,205,196,0.3)",
                steps=[
                    dict(range=[0,  30], color="rgba(67,211,153,0.15)"),
                    dict(range=[30, 60], color="rgba(192,132,252,0.15)"),
                    dict(range=[60,100], color="rgba(255,107,107,0.15)"),
                ],
                threshold=dict(line=dict(color="#C084FC", width=3),
                               thickness=0.75, value=threshold * 100),
            ),
            title=dict(text="Fraud Risk Score", font=dict(color="#E9EFF8", size=16)),
        ))
        fig_gauge.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#A3AED0"),
            height=300,
            margin=dict(t=40, b=10, l=30, r=30),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        st.markdown("<div class='section-header'>Cross-Model Comparison (Same Transaction)</div>",
                    unsafe_allow_html=True)
        st.caption("How all 8 model–technique combinations score this exact transaction.")

        comp_rows = []
        for m in ALL_MODELS:
            for t in ALL_TECHNIQUES:
                p_val, thr = score_transaction(
                    m, t, amount, hour_val, is_night,
                    tx_1h, tx_6h, tx_24h, t_last_raw, fast_tx, amt_sum_24h,
                    merchant=merchant, category=category, gender=gender,
                    city=city, state=state, job=job, age=age, city_pop=city_pop,
                    lat=lat, long=long, day=day,
                )
                comp_rows.append({
                    "Model": m, "Technique": t,
                    "Fraud Prob %": round(p_val * 100, 1),
                    "Threshold %":  round(thr * 100, 0),
                    "Verdict":      "🚨 FRAUD" if p_val >= thr else "✅ Legit",
                })
        comp_df = pd.DataFrame(comp_rows)

        fig_comp = go.Figure()
        for m in ALL_MODELS:
            sub = comp_df[comp_df["Model"] == m]
            fig_comp.add_trace(go.Bar(
                x=sub["Technique"], y=sub["Fraud Prob %"], name=m,
                marker=dict(color=MODEL_COLORS[m], line=dict(color="#0B1437", width=1.5)),
                text=sub["Verdict"], textposition="outside",
                textfont=dict(color="#E9EFF8", size=10),
                hovertemplate=(
                    f"<b>{m}</b><br>Technique: %{{x}}<br>"
                    "Fraud Prob: %{y:.1f}%<br>Verdict: %{text}<extra></extra>"
                ),
            ))
        y_max = min(100, comp_df["Fraud Prob %"].max() * 1.35 + 5)
        fig_comp.update_layout(
            **PLOTLY_LAYOUT, height=420, barmode="group",
            title="Fraud Probability by Model & Technique (this transaction)",
            yaxis_title="Fraud Probability (%)",
            yaxis_range=[0, y_max],
        )
        st.plotly_chart(fig_comp, use_container_width=True)

        st.dataframe(
            comp_df.style.map(
                lambda v: ("color: #FF6B6B; font-weight: bold" if "FRAUD" in str(v)
                           else "color: #43D399" if "Legit" in str(v) else ""),
                subset=["Verdict"],
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("<div class='section-header'>Standardized Feature Values for the Current Transaction</div>",
                    unsafe_allow_html=True)

        # Build the scaled feature row used by the model so the chart is real
        X_scaled_disp, df_row_disp = build_feature_row(
            amount, hour_val, tx_1h, tx_6h, tx_24h, t_last_raw, fast_tx,
            amt_sum_24h,
            merchant, category, gender, city, state, job,
            age, city_pop, lat, long, day,
        )
        # Display: show the actual (scaled) value of each feature against the threshold-centered baseline
        feat_labels = [
            'tx_count_1h', 'fast_tx_flag', 'tx_count_24h', 'amt_sum_24h',
            'amt_avg_24h', 'amt', 'time_since_last_tx', 'tx_count_6h',
            'hour_sin', 'age', 'city_pop', 'lat', 'long',
            'hour', 'day', 'hour_cos', 'merchant', 'category',
            'gender', 'city', 'state', 'job',
        ]
        scaled_vals = pd.Series(
            X_scaled_disp[0],
            index=FEATURE_COLS,
        )
        contrib_df = pd.DataFrame(
            [{"Feature": f, "Contribution": float(scaled_vals.get(f, 0.0))}
             for f in feat_labels]
        ).sort_values("Contribution")

        fig_contrib = go.Figure(go.Bar(
            x=contrib_df["Contribution"],
            y=contrib_df["Feature"],
            orientation="h",
            marker=dict(
                color=["#FF6B6B" if v > 0 else "#43D399" for v in contrib_df["Contribution"]],
                line=dict(color="#0B1437", width=1),
            ),
            text=[f"{v:+.2f}" for v in contrib_df["Contribution"]],
            textposition="outside",
            textfont=dict(color="#E9EFF8", size=10),
            hovertemplate="<b>%{y}</b><br>Scaled Value: %{x:+.3f}<extra></extra>",
        ))
        fig_contrib.add_vline(x=0, line_color="rgba(163,174,208,0.5)", line_width=1.5)
        fig_contrib.update_layout(
            **PLOTLY_LAYOUT, height=500,
            title="Feature Values After StandardScaler",
            xaxis_title="StandardScaler-Normalized Value",
        )
        st.plotly_chart(fig_contrib, use_container_width=True)

        # ── Live SHAP explanation for this exact transaction ──
        if SHAP_ARTIFACTS is not None:
            st.markdown("<div class='section-header'>Why this prediction? (Live SHAP Explanation)</div>",
                        unsafe_allow_html=True)
            live_model_shap = MODEL_MAP.get((lp_model, lp_tech))

            if live_model_shap is None:
                st.warning(f"No model found for {lp_model} · {lp_tech}.")
            else:
                try:
                    with st.spinner("Computing live SHAP explanation for this transaction..."):
                        feature_names_shap = SHAP_ARTIFACTS.get("feature_names", FEATURE_COLS)

                        if lp_model == "ANN":
                            background = LIME_ARTIFACTS["X_train_scaled"] if LIME_ARTIFACTS is not None \
                                else SHAP_ARTIFACTS.get("X_sample_ann", X_scaled_disp)
                            background = shap.sample(background, min(30, len(background)))
                            shap_explainer_live = shap.KernelExplainer(
                                lambda x: live_model_shap.predict(x, verbose=0).ravel(),
                                background,
                            )
                            raw_values = shap_explainer_live.shap_values(X_scaled_disp, nsamples=80)
                            values_live = np.array(raw_values).reshape(-1)
                            base_value = float(np.array(shap_explainer_live.expected_value).reshape(-1)[0])
                        else:
                            shap_explainer_live = shap.TreeExplainer(live_model_shap)
                            raw_values = shap_explainer_live.shap_values(X_scaled_disp)
                            raw_base = shap_explainer_live.expected_value

                            if isinstance(raw_values, list):
                                # Older SHAP API: list of per-class arrays, each (n_samples, n_features)
                                values_live = np.array(raw_values[1])[0]
                                base_value = float(np.array(raw_base).reshape(-1)[-1])
                            else:
                                raw_values = np.array(raw_values)
                                if raw_values.ndim == 3:
                                    # Newer SHAP API: (n_samples, n_features, n_classes)
                                    values_live = raw_values[0, :, -1]
                                    base_value = float(np.array(raw_base).reshape(-1)[-1])
                                else:
                                    # (n_samples, n_features) — e.g. regression-style output
                                    values_live = raw_values[0]
                                    base_value = float(np.array(raw_base).reshape(-1)[-1])

                        feature_names_shap = list(feature_names_shap)
                        values_live = np.array(values_live).reshape(-1)
                        if len(values_live) != len(feature_names_shap):
                            raise ValueError(
                                f"SHAP produced {len(values_live)} values but there are "
                                f"{len(feature_names_shap)} feature names — shapes don't line up."
                            )

                        explanation_live = shap.Explanation(
                            values=values_live,
                            base_values=base_value,
                            data=X_scaled_disp[0],
                            feature_names=feature_names_shap,
                        )

                        plt.figure(figsize=(9, 6))
                        shap.plots.waterfall(explanation_live, show=False, max_display=10)
                        fig_shap_live = plt.gcf()
                        for ax in fig_shap_live.get_axes():
                            ax.set_facecolor("none")
                            ax.tick_params(colors="#E9EFF8")
                            ax.xaxis.label.set_color("#E9EFF8")
                            ax.yaxis.label.set_color("#E9EFF8")
                            for lbl in ax.get_xticklabels() + ax.get_yticklabels():
                                lbl.set_color("#E9EFF8")
                        fig_shap_live.patch.set_alpha(0.0)

                    st.pyplot(fig_shap_live, use_container_width=True)
                    plt.close(fig_shap_live)
                    st.caption(
                        f"Real SHAP explanation for {lp_model} · {lp_tech} on this exact transaction — "
                        "bars pushing right (red) increase fraud probability, bars pushing left (blue) decrease it."
                    )
                except Exception as e:
                    st.error(f"Could not compute a live SHAP explanation for this model: {e}")
        else:
            st.info(
                "Generate `shap_artifacts.joblib` from the notebook to see a live SHAP "
                "explanation for this specific transaction here."
            )

        if LIME_ARTIFACTS is not None:
            st.markdown("<div class='section-header'>Why this prediction? (Live LIME Explanation)</div>",
                        unsafe_allow_html=True)

            live_model = MODEL_MAP.get((lp_model, lp_tech))

            if live_model is None:
                st.warning(f"No model found for {lp_model} · {lp_tech}.")
            else:
                try:
                    with st.spinner("Computing live LIME explanation for this transaction..."):
                        lime_explainer_live = LimeTabularExplainer(
                            training_data=LIME_ARTIFACTS["X_train_scaled"],
                            feature_names=LIME_ARTIFACTS["feature_names"],
                            class_names=LIME_ARTIFACTS["class_names"],
                            mode="classification",
                        )

                        if lp_model == "ANN":
                            live_predict_fn = lambda x: np.column_stack([
                                1 - live_model.predict(x, verbose=0).ravel(),
                                live_model.predict(x, verbose=0).ravel(),
                            ])
                        else:
                            live_predict_fn = live_model.predict_proba

                        exp_live = lime_explainer_live.explain_instance(
                            data_row=X_scaled_disp[0],
                            predict_fn=live_predict_fn,
                            num_features=10,
                        )
                        fig_live_lime = exp_live.as_pyplot_figure()
                        for ax in fig_live_lime.get_axes():
                            ax.set_facecolor("none")
                            ax.tick_params(colors="#E9EFF8")
                            for lbl in ax.get_xticklabels() + ax.get_yticklabels():
                                lbl.set_color("#E9EFF8")
                        fig_live_lime.patch.set_alpha(0.0)

                    st.pyplot(fig_live_lime, use_container_width=True)
                    plt.close(fig_live_lime)
                    st.caption(
                        f"Real LIME explanation for {lp_model} · {lp_tech} on this exact transaction — "
                        "green bars push toward fraud, red bars push toward legitimate."
                    )
                except Exception as e:
                    st.error(f"Could not compute a live LIME explanation for this model: {e}")
        else:


            
            st.info(
                "Generate `lime_artifacts.joblib` from the notebook to see a live LIME "
                "explanation for this specific transaction here."
            )

    else:
        st.markdown("""
        <div style='text-align:center;padding:50px 20px;color:#A3AED0'>
            <div style='font-size:3.5rem;margin-bottom:16px'>🔍</div>
            <div style='font-size:1.1rem;font-weight:600;color:#E9EFF8'>
                Fill in the transaction details above and click Predict
            </div>
            <div style='font-size:0.88rem;margin-top:8px'>
                Try the "🔴 Rapid transactions" preset for a quick fraud demo
            </div>
        </div>""", unsafe_allow_html=True)
