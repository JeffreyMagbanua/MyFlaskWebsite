import ast
import base64
import copy
import json
import re
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, roc_auc_score, classification_report
)

# ==========================================================
# PAGE CONFIGURATION
# ==========================================================
APP_FOLDER = Path(__file__).parent

st.set_page_config(
    page_title="Auto MPG Analytics Dashboard",
    layout="wide"
)

# ==========================================================
# DARK DASHBOARD STYLE (matches the Birth Patterns look)
# ==========================================================
ACCENT = "#ff4b4b"
METRIC_COLORS = ["#22d3ee", "#3b82f6", "#fb923c", "#f87171"]

st.markdown(
    """
    <style>
    /* Page background: deep navy gradient */
    .stApp {
        background:
            radial-gradient(1200px 600px at 70% -10%, rgba(37, 99, 235, 0.18), transparent 60%),
            linear-gradient(180deg, #05070f 0%, #0a1226 55%, #0c1a38 100%);
        color: #f1f5f9;
    }
    header[data-testid="stHeader"] { background: transparent; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f1c3a 0%, #0a1224 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.15);
    }
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        font-weight: 800;
        letter-spacing: 0.2px;
    }

    /* Top tabs with red accent */
    div[data-baseweb="tab-list"] { gap: 1.6rem; border-bottom: 1px solid rgba(148,163,184,0.15); }
    button[data-baseweb="tab"] { background: transparent; padding-left: 0; padding-right: 0; }
    button[data-baseweb="tab"] p { font-size: 1.02rem; color: #cbd5e1; }
    button[data-baseweb="tab"][aria-selected="true"] p { color: #ff4b4b; font-weight: 600; }
    div[data-baseweb="tab-highlight"] { background-color: #ff4b4b; }

    /* Titles */
    .dash-title {
        margin: 0; padding: 0;
        font-size: 2.3rem; font-weight: 800; color: #ffffff;
        letter-spacing: -0.5px;
    }
    .dash-subtitle { color: #94a3b8; margin: 0.2rem 0 1rem 0; font-size: 0.98rem; }
    .section-title { font-weight: 700; font-size: 1.05rem; margin: 1.2rem 0 0.4rem 0; color: #ffffff; }
    .note-text { color: #94a3b8; font-size: 0.88rem; margin-bottom: 0.8rem; }

    /* Big metric numbers */
    .metric-card { padding: 0.2rem 0 0.6rem 0; }
    .metric-label { color: #cbd5e1; font-size: 0.92rem; }
    .metric-value { color: #ffffff; font-size: 2.6rem; font-weight: 700; line-height: 1.15; }

    /* Confusion matrix table */
    table.cm-table { width: 100%; border-collapse: collapse; margin-top: 0.3rem; }
    table.cm-table th, table.cm-table td {
        text-align: center; padding: 0.95rem 0.5rem;
        border-bottom: 1px solid rgba(148,163,184,0.25);
        color: #f8fafc; font-size: 1rem;
    }
    table.cm-table th { color: #e2e8f0; font-weight: 700; }
    table.cm-table td.row-head { font-weight: 700; }

    hr { border-color: rgba(148,163,184,0.15) !important; }
    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================================
# APP LOGO AND TITLE
# ==========================================================
# OPTION 1: Put the image in the same folder as app.py.
LOGO_PATH = APP_FOLDER / "my_logo.jpg"

# OPTION 2: Paste your image's Base64 string here.
LOGO_BASE64 = ""


def load_logo():
    if LOGO_PATH.exists():
        return LOGO_PATH
    if LOGO_BASE64.strip():
        try:
            return BytesIO(base64.b64decode(LOGO_BASE64))
        except Exception:
            return None
    return None


logo = load_logo()

if logo is not None:
    logo_col, title_col = st.columns([1, 9], vertical_alignment="center")
    with logo_col:
        st.image(logo, width=90)
else:
    title_col = st.container()

with title_col:
    st.markdown(
        '<h1 class="dash-title">Auto MPG Descriptive &amp; Predictive Analytics</h1>'
        '<p class="dash-subtitle">Interactive exploration and an educational '
        'machine-learning model (positive = MPG at or above the threshold)</p>',
        unsafe_allow_html=True
    )


# ==========================================================
# CONSTANTS FOR MODELS AND NOTEBOOK PARSING
# ==========================================================
METRIC_NAMES = ["Accuracy", "Precision", "Recall", "F1-Score"]
MODEL_NAMES = ["Random Forest", "Decision Tree", "Logistic Regression", "Naive Bayes"]

DEFAULT_PARAMS = {
    "RandomForestClassifier": dict(
        n_estimators=100, random_state=42, class_weight="balanced"
    ),
    "DecisionTreeClassifier": dict(random_state=42, class_weight="balanced"),
    "LogisticRegression": dict(
        max_iter=2000, class_weight="balanced", random_state=42
    ),
    "GaussianNB": dict(),
}

MODEL_CLASSES = {
    "RandomForestClassifier": RandomForestClassifier,
    "DecisionTreeClassifier": DecisionTreeClassifier,
    "LogisticRegression": LogisticRegression,
    "GaussianNB": GaussianNB,
}

MODEL_PATTERNS = {
    "Random Forest": r"random\s*[_-]?\s*forest",
    "Decision Tree": r"decision\s*[_-]?\s*tree",
    "Logistic Regression": r"logistic\s*[_-]?\s*regression",
    "Naive Bayes": r"(naive\s*[_-]?\s*bayes|gaussian\s*_?\s*nb)",
}

METRIC_KEYS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1-Score",
}


# ==========================================================
# SMALL UI HELPERS
# ==========================================================
def style_fig(fig, height=None):
    """Apply the dark dashboard look to a Plotly figure."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=50, b=10),
        legend_title_text="",
    )
    if height:
        fig.update_layout(height=height)
    return fig


def show_chart(fig, key, height=None):
    st.plotly_chart(style_fig(fig, height), key=key)


def section_title(text):
    st.markdown(f'<div class="section-title">{text}</div>', unsafe_allow_html=True)


def metric_card(label, value):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div></div>',
        unsafe_allow_html=True
    )


# ==========================================================
# NOTEBOOK HELPERS
# ==========================================================
def _join(value):
    if isinstance(value, list):
        return "".join(value)
    return value or ""


def strip_ansi(text):
    return re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text)


@st.cache_data(show_spinner=False)
def parse_notebook(raw: bytes):
    """Read a downloaded Colab / Jupyter .ipynb file into a simple list of cells."""
    nb = json.loads(raw.decode("utf-8"))
    raw_cells = nb.get("cells")
    if raw_cells is None and nb.get("worksheets"):
        raw_cells = nb["worksheets"][0].get("cells", [])
    cells = []
    for cell in raw_cells or []:
        cells.append({
            "type": cell.get("cell_type"),
            "source": _join(cell.get("source")) or _join(cell.get("input")),
            "outputs": cell.get("outputs", []),
        })
    return cells


def _clean_source(src):
    return "\n".join(
        line for line in src.splitlines()
        if not line.lstrip().startswith(("!", "%"))
    )


def extract_notebook_settings(cells):
    """Read test size, random states, model hyper-parameters, MPG threshold, scaling."""
    settings = {"models": {}}
    all_code = []

    for cell in cells:
        if cell["type"] != "code":
            continue
        src = _clean_source(cell["source"])
        all_code.append(src)

        m = re.search(
            r"""['"]mpg['"]\s*\]\s*>=?\s*([0-9]+(?:\.[0-9]+)?)""", src
        )
        if m:
            settings["threshold"] = float(m.group(1))
        elif re.search(r"mpg.*median\s*\(\)", src):
            settings["threshold"] = "median"

        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = (
                func.id if isinstance(func, ast.Name)
                else func.attr if isinstance(func, ast.Attribute)
                else None
            )

            if name == "train_test_split":
                split = {}
                for kw in node.keywords:
                    if kw.arg is None:
                        continue
                    if kw.arg == "stratify":
                        is_none = (
                            isinstance(kw.value, ast.Constant)
                            and kw.value.value is None
                        )
                        split["stratify"] = not is_none
                        continue
                    try:
                        split[kw.arg] = ast.literal_eval(kw.value)
                    except Exception:
                        pass
                settings["split"] = split

            elif name in MODEL_CLASSES:
                params = {}
                for kw in node.keywords:
                    if kw.arg is None:
                        continue
                    try:
                        params[kw.arg] = ast.literal_eval(kw.value)
                    except Exception:
                        pass
                settings["models"][name] = params

    joined = "\n".join(all_code)
    settings["use_scaler"] = "StandardScaler" in joined
    return settings


def notebook_text_blocks(cells):
    blocks = []
    for cell in cells:
        if cell["type"] != "code":
            continue
        for out in cell["outputs"]:
            kind = out.get("output_type")
            if kind == "stream":
                blocks.append(_join(out.get("text")))
            elif kind in ("execute_result", "display_data"):
                data = out.get("data", {})
                if "text/html" in data:
                    try:
                        for table in pd.read_html(StringIO(_join(data["text/html"]))):
                            blocks.append(table.to_string())
                    except Exception:
                        pass
                if "text/plain" in data:
                    blocks.append(_join(data["text/plain"]))
    return blocks


def _to_fraction(value):
    return value / 100 if value > 1 else value


def extract_notebook_metrics(cells):
    """Find Accuracy / Precision / Recall / F1 for the four models in notebook outputs."""
    rows = {}

    for block in notebook_text_blocks(cells):
        lines = block.splitlines()

        for i, line in enumerate(lines):
            low = line.lower()
            if all(k in low for k in ("accuracy", "precision", "recall", "f1")):
                order = sorted(
                    (low.find(k), v) for k, v in METRIC_KEYS.items() if low.find(k) >= 0
                )
                columns = [v for _, v in order]
                for row in lines[i + 1:i + 12]:
                    for model, pattern in MODEL_PATTERNS.items():
                        m = re.search(pattern, row, re.I)
                        if m:
                            nums = [
                                float(x) for x in
                                re.findall(r"\d*\.\d+|\d+", row[m.end():])
                            ]
                            if len(nums) >= len(columns):
                                rows.setdefault(model, {}).update({
                                    col: _to_fraction(val)
                                    for col, val in zip(columns, nums)
                                })

        current = None
        for line in lines:
            for model, pattern in MODEL_PATTERNS.items():
                if re.search(pattern, line, re.I):
                    current = model
            if current:
                for key, metric in METRIC_KEYS.items():
                    m = re.search(key + r"[^0-9\n]*(\d*\.\d+|\d+)", line, re.I)
                    if m:
                        rows.setdefault(current, {}).setdefault(
                            metric, _to_fraction(float(m.group(1)))
                        )

    if not rows:
        return pd.DataFrame(columns=["Model"] + METRIC_NAMES)

    records = []
    for model in MODEL_PATTERNS:
        if model in rows:
            records.append({"Model": model, **rows[model]})
    result = pd.DataFrame(records)
    for metric in METRIC_NAMES:
        if metric not in result.columns:
            result[metric] = np.nan
    return result[["Model"] + METRIC_NAMES]


_render_counter = {"n": 0}


def render_mime_bundle(data):
    """Display one rich output (table, image, chart, text) of a notebook cell."""
    if "application/vnd.plotly.v1+json" in data:
        spec = data["application/vnd.plotly.v1+json"]
        if isinstance(spec, str):
            spec = json.loads(spec)
        _render_counter["n"] += 1
        st.plotly_chart(go.Figure(spec), key=f"nb_plotly_{_render_counter['n']}")
    elif "image/png" in data or "image/jpeg" in data:
        key = "image/png" if "image/png" in data else "image/jpeg"
        st.image(base64.b64decode(_join(data[key]).replace("\n", "")))
    elif "text/html" in data:
        html = _join(data["text/html"])
        rows = html.count("<tr")
        height = min(600, max(120, 30 * rows + 60)) if rows else 450
        components.html(html, height=height, scrolling=True)
    elif "text/plain" in data:
        st.code(strip_ansi(_join(data["text/plain"])), language=None)


def render_outputs(outputs):
    for out in outputs:
        kind = out.get("output_type")
        if kind == "stream":
            st.code(strip_ansi(_join(out.get("text"))), language=None)
        elif kind in ("execute_result", "display_data"):
            render_mime_bundle(out.get("data", {}))
        elif kind == "error":
            st.error(f"{out.get('ename', 'Error')}: {out.get('evalue', '')}")


# ==========================================================
# CONFIG / MODEL HELPERS
# ==========================================================
def build_config(nb_settings, use_notebook):
    cfg = {
        "test_size": 0.20,
        "split_random_state": 42,
        "stratify": True,
        "use_scaler": True,
        "threshold": "median",
        "params": copy.deepcopy(DEFAULT_PARAMS),
    }
    if use_notebook and nb_settings:
        split = nb_settings.get("split", {})
        test_size = split.get("test_size")
        if isinstance(test_size, float) and 0 < test_size < 1:
            cfg["test_size"] = test_size
        if "random_state" in split:
            cfg["split_random_state"] = split["random_state"]
        if "stratify" in split:
            cfg["stratify"] = split["stratify"]
        if nb_settings.get("models"):
            cfg["use_scaler"] = nb_settings.get("use_scaler", True)
        for class_name, params in nb_settings.get("models", {}).items():
            cfg["params"][class_name] = params
        if "threshold" in nb_settings:
            cfg["threshold"] = nb_settings["threshold"]
    return cfg


def make_model(class_name, config):
    try:
        return MODEL_CLASSES[class_name](**config["params"][class_name])
    except Exception:
        return MODEL_CLASSES[class_name](**DEFAULT_PARAMS[class_name])


def get_models(config):
    def wrap(estimator):
        if config["use_scaler"]:
            return Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", estimator)
            ])
        return estimator

    return {
        "Random Forest": make_model("RandomForestClassifier", config),
        "Decision Tree": make_model("DecisionTreeClassifier", config),
        "Logistic Regression": wrap(make_model("LogisticRegression", config)),
        "Naive Bayes": wrap(make_model("GaussianNB", config)),
    }


def high_mpg_probability(model, data):
    probabilities = model.predict_proba(data)
    class_names = list(model.classes_)
    high_index = class_names.index("High MPG")
    return probabilities[:, high_index]


@st.cache_data(show_spinner=False)
def run_models(X, y, config):
    """Train and evaluate all four models with the given configuration."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config["test_size"],
        random_state=config["split_random_state"],
        stratify=y if config["stratify"] else None
    )

    results = []
    predictions = {}
    probabilities = {}

    for name, model in get_models(config).items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = high_mpg_probability(model, X_test)

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(
                y_test, y_pred, pos_label="High MPG", zero_division=0
            ),
            "Recall": recall_score(
                y_test, y_pred, pos_label="High MPG", zero_division=0
            ),
            "F1-Score": f1_score(
                y_test, y_pred, pos_label="High MPG", zero_division=0
            )
        })
        predictions[name] = y_pred
        probabilities[name] = y_prob

    return (
        pd.DataFrame(results), predictions, probabilities,
        y_test, len(X_train), len(X_test)
    )


def percent_table(table):
    shown = table.copy()
    for metric in METRIC_NAMES:
        if metric in shown.columns:
            shown[metric] = shown[metric].map(
                lambda s: "-" if pd.isna(s) else f"{s * 100:.2f}%"
            )
    return shown


# ==========================================================
# SIDEBAR: DATA
# ==========================================================
st.sidebar.header("Data")

uploaded_file = st.sidebar.file_uploader(
    "Upload a compatible CSV",
    type=["csv"]
)

uploaded_notebook = st.sidebar.file_uploader(
    "Upload your downloaded Colab notebook (.ipynb)",
    type=["ipynb"]
)

nb_cells = None
nb_settings = None
nb_metrics = pd.DataFrame()

if uploaded_notebook is not None:
    try:
        nb_cells = parse_notebook(uploaded_notebook.getvalue())
        nb_settings = extract_notebook_settings(nb_cells)
        nb_metrics = extract_notebook_metrics(nb_cells)
    except Exception as e:
        st.sidebar.error(f"Unable to read the notebook: {e}")
        nb_cells = None
        nb_settings = None

possible_files = [
    APP_FOLDER / "auto-mpg-cleaned-origin(1).csv",
    APP_FOLDER / "auto-mpg-cleaned-origin.csv",
    APP_FOLDER / "auto-mpg.csv"
]

df = None
raw_rows = 0
try:
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        default_file = next((p for p in possible_files if p.exists()), None)
        if default_file is not None:
            df = pd.read_csv(default_file)
            st.sidebar.caption("Using the included Auto MPG dataset")
except Exception as e:
    st.sidebar.error(f"Unable to load the dataset: {e}")
    df = None

# ==========================================================
# CLEAN THE DATASET
# ==========================================================
data_ok = df is not None
data_error = None

if data_ok:
    raw_rows = len(df)
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
    )

    column_mapping = {
        "year": "model_year",
        "modelyear": "model_year",
        "carname": "car_name",
        "name": "car_name",
        "country": "origin",
        "car_origin": "origin",
        "origin_country": "origin"
    }
    df = df.rename(columns=column_mapping)

    required_columns = [
        "mpg", "cylinders", "displacement", "horsepower",
        "weight", "acceleration", "model_year", "origin"
    ]

    missing_columns = [c for c in required_columns if c not in df.columns]
    if missing_columns:
        data_ok = False
        data_error = (
            "Missing required columns: " + ", ".join(missing_columns)
            + ". Detected columns: " + ", ".join(df.columns.tolist())
        )
    else:
        numeric_columns = [
            "mpg", "cylinders", "displacement", "horsepower",
            "weight", "acceleration", "model_year"
        ]
        for col in numeric_columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        origin_text = df["origin"].astype("string").str.strip()
        origin_numeric = pd.to_numeric(origin_text, errors="coerce")
        valid_origin = origin_text.notna() & (origin_text != "")

        if (
            valid_origin.sum() > 0
            and origin_numeric[valid_origin].notna().all()
            and origin_numeric[valid_origin].isin([1, 2, 3]).all()
        ):
            origin_map = {1: "United States", 2: "Europe", 3: "Japan"}
            df["origin"] = origin_numeric.map(origin_map).astype("string")
        else:
            df["origin"] = origin_text

        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna(subset=required_columns).copy()
        df["origin"] = df["origin"].astype(str).str.strip()
        df = df[df["origin"] != ""].copy()

        if len(df) < 20:
            data_ok = False
            data_error = "There are not enough valid records to train and test the models."

# ==========================================================
# SIDEBAR: FILTERS
# ==========================================================
st.sidebar.header("Filters")

year_range = None
sel_origins = []
sel_cyl = []
outcome = "All"

if data_ok:
    yr_min = int(df["model_year"].min())
    yr_max = int(df["model_year"].max())
    if yr_min < yr_max:
        year_range = st.sidebar.slider(
            "Model year", min_value=yr_min, max_value=yr_max,
            value=(yr_min, yr_max)
        )
    else:
        year_range = (yr_min, yr_max)

    origin_options = sorted(df["origin"].unique().tolist())
    sel_origins = st.sidebar.multiselect(
        "Origin", origin_options, default=origin_options
    )

    cyl_options = sorted(int(c) for c in df["cylinders"].unique())
    sel_cyl = st.sidebar.multiselect(
        "Cylinders", cyl_options, default=cyl_options
    )

    outcome = st.sidebar.selectbox("Outcome", ["All", "High MPG", "Low MPG"])
else:
    st.sidebar.caption("Upload the Auto MPG CSV to enable the filters.")

# ==========================================================
# SIDEBAR: MODEL SETTINGS
# ==========================================================
st.sidebar.header("Model settings")

sync_with_notebook = st.sidebar.checkbox(
    "Use the notebook's settings",
    value=True,
    disabled=nb_settings is None,
    help=(
        "Applies the test size, random states, model parameters and MPG "
        "threshold found in the notebook so the app reproduces its results."
    )
)

cfg = build_config(nb_settings, sync_with_notebook)

selected_model_name = st.sidebar.selectbox(
    "Machine-learning model", MODEL_NAMES, index=2
)

default_pct = min(max(int(round(cfg["test_size"] * 100)), 5), 50)
test_pct = st.sidebar.slider(
    "Testing data (%)",
    min_value=5, max_value=50, value=default_pct, step=1,
    key=f"test_pct_{default_pct}"
)
run_cfg = {**cfg, "test_size": test_pct / 100}

if nb_settings is not None and sync_with_notebook:
    st.sidebar.success("App is using the notebook's settings.")
elif nb_settings is not None:
    st.sidebar.info("Notebook loaded, but app defaults are in use.")

# ==========================================================
# CLASSIFICATION TARGET AND FEATURES
# ==========================================================
mpg_threshold = None
X = None
y = None
view = None

feature_columns = [
    "cylinders", "displacement", "horsepower", "weight",
    "acceleration", "model_year", "origin"
]

if data_ok:
    if isinstance(cfg["threshold"], (int, float)):
        mpg_threshold = float(cfg["threshold"])
    else:
        mpg_threshold = float(df["mpg"].median())

    df["mpg_category"] = np.where(
        df["mpg"] >= mpg_threshold, "High MPG", "Low MPG"
    )

    X = pd.get_dummies(
        df[feature_columns].copy(), columns=["origin"], dtype=int
    )
    y = df["mpg_category"].copy()

    # Filtered view used by Overview and Explore
    mask = (
        df["model_year"].between(year_range[0], year_range[1])
        & df["origin"].isin(sel_origins)
        & df["cylinders"].isin(sel_cyl)
    )
    if outcome != "All":
        mask &= df["mpg_category"] == outcome
    view = df[mask].copy()

# Run the four models once (cached)
results_df = None
predictions = None
probabilities = None
y_test = None
n_train = n_test = 0
run_error = None

if data_ok:
    try:
        (results_df, predictions, probabilities,
         y_test, n_train, n_test) = run_models(X, y, run_cfg)
    except Exception as error:
        run_error = str(error)


# ==========================================================
# TAB CONTENT FUNCTIONS
# ==========================================================
def tab_overview():
    if view.empty:
        st.warning("No cars match the current filters. Adjust them in the sidebar.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Total Cars", f"{len(view):,}")
    with c2:
        metric_card("Average MPG", f"{view['mpg'].mean():.2f}")
    with c3:
        metric_card("Average Horsepower", f"{view['horsepower'].mean():.2f}")
    with c4:
        metric_card("Average Weight", f"{view['weight'].mean():,.2f}")

    left, right = st.columns(2)
    with left:
        origin_counts = (
            view["origin"].value_counts()
            .rename_axis("Origin").reset_index(name="Number of Cars")
        )
        fig = px.pie(
            origin_counts, names="Origin", values="Number of Cars",
            hole=0.4, title="Distribution of Cars by Origin"
        )
        show_chart(fig, "ov_origin")

    with right:
        category_counts = (
            view["mpg_category"].value_counts()
            .rename_axis("MPG Category").reset_index(name="Number of Cars")
        )
        fig = px.bar(
            category_counts, x="MPG Category", y="Number of Cars",
            color="MPG Category", text="Number of Cars",
            title="High MPG and Low MPG Cars"
        )
        show_chart(fig, "ov_category")
        st.caption(f"High MPG means {mpg_threshold:.2f} MPG or higher.")


def tab_explore():
    if view.empty:
        st.warning("No cars match the current filters. Adjust them in the sidebar.")
        return

    left, right = st.columns(2)
    with left:
        fig = px.histogram(
            view, x="mpg", nbins=20, title="Distribution of Miles Per Gallon"
        )
        show_chart(fig, "ex_hist")
    with right:
        avg = view.groupby("origin", as_index=False)["mpg"].mean()
        avg.columns = ["Origin", "Average MPG"]
        fig = px.bar(
            avg, x="Origin", y="Average MPG", color="Origin",
            text_auto=".2f", title="Average MPG According to Origin"
        )
        show_chart(fig, "ex_avg")

    left, right = st.columns(2)
    with left:
        fig = px.scatter(
            view, x="horsepower", y="mpg", color="origin",
            hover_data=["car_name"] if "car_name" in view.columns else None,
            title="Horsepower and Fuel Efficiency"
        )
        show_chart(fig, "ex_hp")
    with right:
        fig = px.scatter(
            view, x="weight", y="mpg", color="origin",
            title="Vehicle Weight and Fuel Efficiency"
        )
        show_chart(fig, "ex_wt")

    cyl = (
        view["cylinders"].value_counts().sort_index()
        .rename_axis("Cylinders").reset_index(name="Number of Cars")
    )
    cyl["Cylinders"] = cyl["Cylinders"].astype(int).astype(str)
    fig = px.bar(
        cyl, x="Cylinders", y="Number of Cars", text="Number of Cars",
        title="Number of Cars per Cylinder Category"
    )
    show_chart(fig, "ex_cyl")

    section_title("Statistical Summary")
    st.dataframe(view[numeric_columns].describe())

    with st.expander("Show filtered dataset"):
        st.dataframe(view, height=400)


def tab_notebook_viewer():
    if nb_cells is None:
        st.info(
            "Upload your downloaded Colab notebook (.ipynb) using the sidebar. "
            "Its text, code, tables, charts and outputs will be shown here."
        )
        return

    code_cells = [c for c in nb_cells if c["type"] == "code"]
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Total Cells", len(nb_cells))
    with c2:
        metric_card("Code Cells", len(code_cells))
    with c3:
        metric_card("Cells With Output", sum(1 for c in code_cells if c["outputs"]))

    section_title("Settings Detected in the Notebook")
    if nb_settings and (nb_settings.get("split") or nb_settings.get("models")):
        st.json(nb_settings)
    else:
        st.write(
            "No train/test split or model settings were found in the "
            "notebook code, so the app defaults are used."
        )

    if not nb_metrics.empty:
        section_title("Model Results Found in the Notebook Outputs")
        st.dataframe(percent_table(nb_metrics))

    st.divider()
    show_code = st.checkbox("Show code cells", value=True)

    for cell in nb_cells:
        if cell["type"] == "markdown":
            st.markdown(cell["source"])
        elif cell["type"] == "code":
            if show_code and cell["source"].strip():
                st.code(cell["source"], language="python")
            render_outputs(cell["outputs"])


def tab_notebook_vs_app():
    if nb_cells is None:
        st.info("Upload your downloaded Colab notebook (.ipynb) using the sidebar.")
        return
    if not data_ok:
        st.info("Upload the Auto MPG CSV as well to compare with the app.")
        return
    if nb_metrics.empty:
        st.warning(
            "No Accuracy, Precision, Recall and F1-Score results for the four "
            "models were found in the notebook outputs. Run the notebook in "
            "Colab, print or display the metrics table, and download it again "
            "with its outputs saved (File > Download > .ipynb)."
        )
        return

    tolerance = st.number_input(
        "Allowed difference (percentage points)",
        min_value=0.0, max_value=10.0, value=0.5, step=0.1
    )

    try:
        app_results = run_models(X, y, cfg)[0]
    except Exception as error:
        st.error(f"Could not run the app models: {error}")
        return

    left, right = st.columns(2)
    with left:
        section_title("Notebook")
        st.dataframe(percent_table(nb_metrics))
    with right:
        section_title("App")
        st.dataframe(percent_table(app_results))

    records = []
    for _, nb_row in nb_metrics.iterrows():
        app_row = app_results[app_results["Model"] == nb_row["Model"]]
        if app_row.empty:
            continue
        app_row = app_row.iloc[0]
        for metric in METRIC_NAMES:
            nb_value = nb_row[metric]
            app_value = app_row[metric]
            if pd.isna(nb_value):
                continue
            diff = (app_value - nb_value) * 100
            records.append({
                "Model": nb_row["Model"],
                "Metric": metric,
                "Notebook": f"{nb_value * 100:.2f}%",
                "App": f"{app_value * 100:.2f}%",
                "Difference (pp)": round(diff, 2),
                "Status": "Match" if abs(diff) <= tolerance else "Differs"
            })

    comparison = pd.DataFrame(records)
    section_title("Metric-by-Metric Comparison")
    st.dataframe(comparison)

    if not comparison.empty:
        if (comparison["Status"] == "Match").all():
            st.success("The app results reflect the notebook results.")
        else:
            st.warning(
                "Some values differ from the notebook. Make sure the same "
                "CSV file is used, the 'Use the notebook's settings' box is "
                "ticked, and the notebook used the same features, MPG "
                "threshold, train/test split and random state."
            )

    fig = go.Figure()
    for i, metric in enumerate(METRIC_NAMES):
        fig.add_trace(go.Bar(
            x=nb_metrics["Model"], y=nb_metrics[metric], name=metric,
            marker_color=METRIC_COLORS[i]
        ))
    fig.update_layout(title="Notebook Metrics", barmode="group")
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    show_chart(fig, "nb_vs_app_chart")


def tab_notebook():
    sub1, sub2 = st.tabs(["Colab Notebook", "Notebook vs App"])
    with sub1:
        tab_notebook_viewer()
    with sub2:
        tab_notebook_vs_app()


def tab_model_analytics():
    if run_error:
        st.error(f"Could not run the models: {run_error}")
        return

    stratified = "stratified " if run_cfg["stratify"] else ""
    st.markdown(
        f'<div class="note-text"><b>{selected_model_name}</b> · '
        f'{len(df):,} cleaned records, {stratified}'
        f'{int(round((1 - run_cfg["test_size"]) * 100))}/'
        f'{int(round(run_cfg["test_size"] * 100))} split '
        f'({n_train} train / {n_test} test, '
        f'random_state={run_cfg["split_random_state"]}). '
        f'High MPG = {mpg_threshold:.2f} MPG or above. '
        f'Features: {", ".join(feature_columns)}.</div>',
        unsafe_allow_html=True
    )

    row = results_df[results_df["Model"] == selected_model_name].iloc[0]

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        metric_card("Accuracy", f"{row['Accuracy']:.4f}")
    with m2:
        metric_card("Precision", f"{row['Precision']:.4f}")
    with m3:
        metric_card("Recall", f"{row['Recall']:.4f}")
    with m4:
        metric_card("F1-Score", f"{row['F1-Score']:.4f}")

    if row["Precision"] == 1.0:
        st.warning(
            "Precision is 100%. Check for data leakage and verify that the "
            "original MPG column is excluded from the prediction features."
        )

    left, right = st.columns([5, 6])

    with left:
        section_title("Confusion Matrix (test set)")
        cm = confusion_matrix(
            y_test, predictions[selected_model_name],
            labels=["Low MPG", "High MPG"]
        )
        st.markdown(
            f"""
            <table class="cm-table">
              <tr><th></th><th>Pred Low MPG</th><th>Pred High MPG</th></tr>
              <tr><td class="row-head">Actual Low MPG</td><td>{cm[0][0]}</td><td>{cm[0][1]}</td></tr>
              <tr><td class="row-head">Actual High MPG</td><td>{cm[1][0]}</td><td>{cm[1][1]}</td></tr>
            </table>
            """,
            unsafe_allow_html=True
        )

    with right:
        section_title("Model Comparison")
        chart_data = results_df.melt(
            id_vars="Model", value_vars=METRIC_NAMES,
            var_name="Metric", value_name="Score"
        )
        fig = px.bar(
            chart_data, x="Model", y="Score", color="Metric",
            barmode="group",
            color_discrete_sequence=METRIC_COLORS,
            category_orders={"Model": MODEL_NAMES, "Metric": METRIC_NAMES}
        )
        fig.update_yaxes(range=[0, 1])
        show_chart(fig, "ma_compare", height=380)

    left, right = st.columns([5, 6])

    with left:
        section_title("Classification Report (test set)")
        report = classification_report(
            y_test, predictions[selected_model_name],
            output_dict=True, zero_division=0
        )
        report_df = pd.DataFrame(report).transpose().round(4)
        st.dataframe(report_df)

    with right:
        section_title("Model Performance Comparison")
        st.dataframe(percent_table(results_df))
        best = results_df.loc[results_df["F1-Score"].idxmax()]
        st.success(
            f"Best F1-Score: {best['Model']} ({best['F1-Score'] * 100:.2f}%)"
        )

    section_title("ROC Curve")
    actual_binary = (y_test == "High MPG").astype(int)
    roc_fig = go.Figure()
    for i, model_name in enumerate(results_df["Model"]):
        prob = probabilities[model_name]
        try:
            fpr, tpr, _ = roc_curve(actual_binary, prob)
            auc_value = roc_auc_score(actual_binary, prob)
        except Exception:
            continue
        roc_fig.add_trace(go.Scatter(
            x=fpr, y=tpr, mode="lines",
            name=f"{model_name} (AUC = {auc_value:.3f})",
            line=dict(color=METRIC_COLORS[i % len(METRIC_COLORS)])
        ))
    roc_fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines",
        line=dict(dash="dash", color="#94a3b8"), name="Random Classifier"
    ))
    roc_fig.update_layout(
        title="ROC Curve Comparison",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1])
    )
    show_chart(roc_fig, "ma_roc")

    section_title("Metric Interpretation")
    st.write("- **Accuracy:** Percentage of all predictions that are correct.")
    st.write("- **Precision:** How many predicted High MPG cars are actually High MPG.")
    st.write("- **Recall:** How many actual High MPG cars are correctly identified.")
    st.write("- **F1-Score:** Balance between Precision and Recall.")


def tab_estimator():
    st.write(
        "Enter the vehicle specifications to predict whether the car "
        "belongs to the High MPG or Low MPG category."
    )
    st.info(
        f"Classification rule: High MPG = {mpg_threshold:.2f} MPG or above. "
        f"Low MPG = below {mpg_threshold:.2f} MPG. "
        f"Model used: {selected_model_name} (change it in the sidebar)."
    )

    left, right = st.columns(2)

    with left:
        cylinders = st.selectbox(
            "Cylinders", sorted(int(c) for c in df["cylinders"].unique()),
            key="est_cyl"
        )
        displacement = st.number_input(
            "Displacement", min_value=0.0,
            value=float(df["displacement"].median()), key="est_disp"
        )
        horsepower = st.number_input(
            "Horsepower", min_value=0.0,
            value=float(df["horsepower"].median()), key="est_hp"
        )
        weight = st.number_input(
            "Weight", min_value=0.0,
            value=float(df["weight"].median()), key="est_wt"
        )

    with right:
        acceleration = st.number_input(
            "Acceleration", min_value=0.0,
            value=float(df["acceleration"].median()), key="est_acc"
        )
        model_year = st.selectbox(
            "Model Year", sorted(int(v) for v in df["model_year"].unique()),
            key="est_year"
        )
        selected_origin = st.selectbox(
            "Origin", sorted(df["origin"].unique().tolist()), key="est_origin"
        )

    if st.button("Predict MPG Category", type="primary", key="est_btn"):
        try:
            model = get_models(cfg)[selected_model_name]
            model.fit(X, y)

            input_row = pd.DataFrame([{
                "cylinders": cylinders,
                "displacement": displacement,
                "horsepower": horsepower,
                "weight": weight,
                "acceleration": acceleration,
                "model_year": model_year,
                "origin": selected_origin
            }])

            input_encoded = pd.get_dummies(
                input_row, columns=["origin"], dtype=int
            )
            input_encoded = input_encoded.reindex(columns=X.columns, fill_value=0)

            prediction = model.predict(input_encoded)[0]
            high_probability = high_mpg_probability(model, input_encoded)[0] * 100

            if prediction == "High MPG":
                st.success(f"Predicted Category: {prediction}")
            else:
                st.warning(f"Predicted Category: {prediction}")

            metric_card("Probability of High MPG", f"{high_probability:.2f}%")
            st.write("Selected Model:", selected_model_name)
            st.write("Selected Origin:", selected_origin)
        except Exception as error:
            st.error(f"Prediction error: {error}")


def tab_data_quality():
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Raw Rows", f"{raw_rows:,}")
    with c2:
        metric_card("Cleaned Rows", f"{len(df):,}")
    with c3:
        metric_card("Rows Removed", f"{raw_rows - len(df):,}")
    with c4:
        metric_card("Duplicate Rows", f"{int(df.duplicated().sum()):,}")

    left, right = st.columns(2)
    with left:
        section_title("Missing Values After Cleaning")
        missing = (
            df.isnull().sum().rename_axis("Column")
            .reset_index(name="Missing Values")
        )
        st.dataframe(missing)
    with right:
        section_title("Column Types")
        types = df.dtypes.astype(str).rename_axis("Column").reset_index(name="Type")
        st.dataframe(types)

    section_title("Origin Information")
    st.dataframe(
        df["origin"].value_counts()
        .rename_axis("Origin").reset_index(name="Number of Cars")
    )

    with st.expander("Show full cleaned dataset"):
        st.dataframe(df, height=400)


# ==========================================================
# MAIN LAYOUT: TOP TABS
# ==========================================================
if not data_ok:
    if data_error:
        st.error(data_error)
    elif df is None:
        st.info(
            "Upload the Auto MPG CSV in the sidebar to use the dashboard. "
            "If you only want to view your Colab notebook, open the "
            "'Notebook Results' tab."
        )

    (tab_nb_only,) = st.tabs(["Notebook Results"])
    with tab_nb_only:
        tab_notebook_viewer()
else:
    (t_overview, t_explore, t_notebook,
     t_models, t_estimator, t_quality) = st.tabs([
        "Overview", "Explore", "Notebook Results",
        "Model Analytics", "MPG Estimator", "Data Quality"
    ])

    with t_overview:
        tab_overview()
    with t_explore:
        tab_explore()
    with t_notebook:
        tab_notebook()
    with t_models:
        tab_model_analytics()
    with t_estimator:
        tab_estimator()
    with t_quality:
        tab_data_quality()
