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
    confusion_matrix, roc_curve, roc_auc_score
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
# APP LOGO AND TITLE
# ==========================================================

APP_FOLDER = Path(__file__).parent

# OPTION 1: Insert your logo filename here.
# Put the image in the same folder as app.py.
LOGO_PATH = APP_FOLDER / "my_logo.jpg"

# OPTION 2: Paste your image's Base64 string here.
# Leave empty if you are using logo.png.
LOGO_BASE64 = ""


def load_logo():
    # Load image from the app folder
    if LOGO_PATH.exists():
        return LOGO_PATH

    # Load image from Base64
    if LOGO_BASE64.strip():
        try:
            return BytesIO(base64.b64decode(LOGO_BASE64))
        except Exception:
            return None

    return None


logo = load_logo()

# Display logo and title on the same horizontal line
if logo is not None:
    logo_col, title_col = st.columns(
        [1, 7],
        vertical_alignment="center"
    )

    with logo_col:
        st.image(
            logo,
            width=100
        )

else:
    title_col = st.container()

with title_col:
    st.markdown(
        """
        <h1 style="
            margin: 0;
            padding: 0;
            font-size: 32px;
            font-weight: 700;
        ">
            Auto MPG Analytics Dashboard
        </h1>
        """,
        unsafe_allow_html=True
    )

    st.write(
        "Descriptive and Predictive Analytics of Automobile Fuel Efficiency"
    )

st.divider()


# ==========================================================
# CONSTANTS FOR MODELS AND NOTEBOOK PARSING
# ==========================================================
METRIC_NAMES = ["Accuracy", "Precision", "Recall", "F1-Score"]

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
    # Remove Colab / IPython magics so the code can be parsed
    return "\n".join(
        line for line in src.splitlines()
        if not line.lstrip().startswith(("!", "%"))
    )


def extract_notebook_settings(cells):
    """
    Read the modelling settings that were used in the notebook
    (test size, random states, model hyper-parameters, MPG threshold, scaling).
    """
    settings = {"models": {}}
    all_code = []

    for cell in cells:
        if cell["type"] != "code":
            continue
        src = _clean_source(cell["source"])
        all_code.append(src)

        # numeric MPG threshold, e.g. df["mpg"] >= 23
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
    """Collect all text/table outputs of the notebook as plain text."""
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
    """
    Find Accuracy / Precision / Recall / F1 for the four models in the
    notebook outputs. Returns a DataFrame (empty if nothing was found).
    """
    rows = {}

    for block in notebook_text_blocks(cells):
        lines = block.splitlines()

        # (a) results tables with a header line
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

        # (b) printed lines such as "Random Forest Accuracy: 0.92"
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


def render_mime_bundle(data):
    """Display one rich output (table, image, chart, text) of a notebook cell."""
    if "application/vnd.plotly.v1+json" in data:
        spec = data["application/vnd.plotly.v1+json"]
        if isinstance(spec, str):
            spec = json.loads(spec)
        st.plotly_chart(go.Figure(spec), use_container_width=True)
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
# SIDEBAR: DATASET AND NOTEBOOK UPLOADS
# ==========================================================
st.sidebar.header("Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload your Auto MPG CSV file",
    type=["csv"]
)

st.sidebar.header("Google Colab Notebook")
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

sync_with_notebook = st.sidebar.checkbox(
    "Use the notebook's settings in this app",
    value=True,
    disabled=nb_settings is None,
    help=(
        "Applies the test size, random states, model parameters and MPG "
        "threshold found in the notebook so the app reproduces its results."
    )
)

# The CSV is optional when the user only wants to view the uploaded notebook.
possible_files = [
    Path(__file__).parent / "auto-mpg-cleaned-origin(1).csv",
    Path(__file__).parent / "auto-mpg-cleaned-origin.csv",
    Path(__file__).parent / "auto-mpg.csv"
]

df = None
try:
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        default_file = next((p for p in possible_files if p.exists()), None)
        if default_file is not None:
            df = pd.read_csv(default_file)
except Exception as e:
    st.sidebar.error(f"Unable to load the dataset: {e}")
    df = None


if df is not None:
    # ==========================================================
    # CLEAN COLUMN NAMES
    # ==========================================================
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
        st.error("Missing required columns: " + ", ".join(missing_columns))
        st.write("Detected columns:", df.columns.tolist())
        st.stop()

    # ==========================================================
    # CLEAN DATA TYPES AND PRESERVE ORIGIN
    # ==========================================================
    numeric_columns = [
        "mpg", "cylinders", "displacement", "horsepower",
        "weight", "acceleration", "model_year"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    origin_text = df["origin"].astype("string").str.strip()
    origin_numeric = pd.to_numeric(origin_text, errors="coerce")
    valid_origin = origin_text.notna() & (origin_text != "")

    # Convert standard Auto MPG codes only when every nonempty value is 1, 2 or 3.
    # Otherwise keep the original text labels, such as USA, Canada or Mexico.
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
        st.error("There are not enough valid records to train and test the models.")
        st.stop()

# ==========================================================
# ACTIVE CONFIGURATION (APP DEFAULTS, OR NOTEBOOK SETTINGS)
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


cfg = build_config(nb_settings, sync_with_notebook)

if df is not None:
    # ==========================================================
    # CREATE CLASSIFICATION TARGET
    # ==========================================================
    # MPG is a continuous number. To use classification algorithms,
    # it is converted into High MPG and Low MPG categories.
    if isinstance(cfg["threshold"], (int, float)):
        mpg_threshold = float(cfg["threshold"])
    else:
        mpg_threshold = float(df["mpg"].median())

    df["mpg_category"] = np.where(
        df["mpg"] >= mpg_threshold,
        "High MPG",
        "Low MPG"
    )

    feature_columns = [
        "cylinders", "displacement", "horsepower", "weight",
        "acceleration", "model_year", "origin"
    ]

    X = pd.get_dummies(
        df[feature_columns].copy(),
        columns=["origin"],
        dtype=int
    )
    y = df["mpg_category"].copy()


else:
    mpg_threshold = None
    X = None
    y = None

# ==========================================================
# FOUR CLASSIFICATION MODELS
# ==========================================================
def make_model(class_name, config):
    try:
        return MODEL_CLASSES[class_name](**config["params"][class_name])
    except Exception:
        st.warning(
            f"Notebook parameters for {class_name} could not be applied. "
            "Using the app defaults for this model."
        )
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


def run_models(config):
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

    return pd.DataFrame(results), predictions, probabilities, y_test


def config_signature(config):
    return json.dumps(
        {"cfg": config, "rows": len(df), "threshold": mpg_threshold},
        sort_keys=True,
        default=str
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
# SIDEBAR NAVIGATION
# ==========================================================
st.sidebar.divider()
menu = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Dataset Preview",
        "Data Visualization",
        "Descriptive Analytics",
        "MPG Prediction",
        "Model Comparison",
        "Colab Notebook",
        "Notebook vs App"
    ]
)

# Notebook-only mode: the notebook viewer works without a separate CSV.
# Dataset-dependent pages need the CSV because a notebook file is not a dataset.
if df is None and menu != "Colab Notebook":
    st.info(
        "Notebook-only mode is active. Your Google Colab notebook is loaded, "
        "so you can open the 'Colab Notebook' navigation to view its code, "
        "charts, tables and saved outputs. Upload the Auto MPG CSV as well "
        "to use Dashboard, Dataset Preview, Data Visualization, "
        "Descriptive Analytics, MPG Prediction, Model Comparison, and "
        "Notebook vs App."
    )
    st.stop()

if nb_settings is not None and sync_with_notebook:
    st.sidebar.success("App is using the notebook's settings.")
elif nb_settings is not None:
    st.sidebar.info("Notebook loaded, but app defaults are in use.")

# ==========================================================
# DASHBOARD
# ==========================================================
if menu == "Dashboard":
    st.header("Dashboard Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Cars", f"{len(df):,}")
    c2.metric("Average MPG", f"{df['mpg'].mean():.2f}")
    c3.metric("Average Horsepower", f"{df['horsepower'].mean():.2f}")
    c4.metric("Average Weight", f"{df['weight'].mean():,.2f}")

    st.divider()
    st.subheader("Cars by Origin")
    origin_counts = (
        df["origin"].value_counts()
        .rename_axis("Origin").reset_index(name="Number of Cars")
    )
    fig = px.pie(
        origin_counts,
        names="Origin",
        values="Number of Cars",
        hole=0.35,
        title="Distribution of Cars by Origin"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("MPG Category Distribution")
    category_counts = (
        df["mpg_category"].value_counts()
        .rename_axis("MPG Category").reset_index(name="Number of Cars")
    )
    fig = px.bar(
        category_counts,
        x="MPG Category",
        y="Number of Cars",
        color="MPG Category",
        text="Number of Cars",
        title="High MPG and Low MPG Cars"
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"High MPG means {mpg_threshold:.2f} MPG or higher.")

# ==========================================================
# DATASET PREVIEW
# ==========================================================
elif menu == "Dataset Preview":
    st.header("Dataset Preview")
    st.write("The origin column is preserved from your dataset.")
    st.dataframe(df, use_container_width=True, height=450)

    st.subheader("Origin Information")
    st.dataframe(
        df["origin"].value_counts()
        .rename_axis("Origin").reset_index(name="Number of Cars"),
        use_container_width=True
    )

    st.subheader("Missing Values After Cleaning")
    missing = df.isnull().sum().rename_axis("Column").reset_index(name="Missing Values")
    st.dataframe(missing, use_container_width=True)

# ==========================================================
# DATA VISUALIZATION
# ==========================================================
elif menu == "Data Visualization":
    st.header("Data Visualization")

    st.subheader("MPG Distribution")
    fig = px.histogram(
        df, x="mpg", nbins=20,
        title="Distribution of Miles Per Gallon"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Horsepower vs MPG")
    fig = px.scatter(
        df, x="horsepower", y="mpg", color="origin",
        hover_data=["car_name"] if "car_name" in df.columns else None,
        title="Horsepower and Fuel Efficiency"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Weight vs MPG")
    fig = px.scatter(
        df, x="weight", y="mpg", color="origin",
        title="Vehicle Weight and Fuel Efficiency"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cars by Origin")
    origin_counts = (
        df["origin"].value_counts()
        .rename_axis("Origin").reset_index(name="Number of Cars")
    )
    fig = px.bar(
        origin_counts, x="Origin", y="Number of Cars",
        color="Origin", text="Number of Cars",
        title="Number of Cars per Origin"
    )
    st.plotly_chart(fig, use_container_width=True)

# ==========================================================
# DESCRIPTIVE ANALYTICS
# ==========================================================
elif menu == "Descriptive Analytics":
    st.header("Descriptive Analytics")

    st.subheader("Statistical Summary")
    st.dataframe(df[numeric_columns].describe(), use_container_width=True)

    st.subheader("Average MPG by Origin")
    average_mpg = df.groupby("origin", as_index=False)["mpg"].mean()
    average_mpg.columns = ["Origin", "Average MPG"]
    fig = px.bar(
        average_mpg,
        x="Origin",
        y="Average MPG",
        color="Origin",
        text_auto=".2f",
        title="Average MPG According to Origin"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cars by Number of Cylinders")
    cylinder_counts = (
        df["cylinders"].value_counts().sort_index()
        .rename_axis("Cylinders").reset_index(name="Number of Cars")
    )
    fig = px.bar(
        cylinder_counts,
        x="Cylinders",
        y="Number of Cars",
        text="Number of Cars",
        title="Number of Cars per Cylinder Category"
    )
    st.plotly_chart(fig, use_container_width=True)

# ==========================================================
# MPG PREDICTION - FOUR CLASSIFICATION ALGORITHMS
# ==========================================================
elif menu == "MPG Prediction":
    st.header("MPG Prediction")
    st.write(
        "Enter the vehicle specifications to predict whether the car "
        "belongs to the High MPG or Low MPG category."
    )
    st.info(
        f"Classification rule: High MPG = {mpg_threshold:.2f} MPG or above. "
        f"Low MPG = below {mpg_threshold:.2f} MPG."
    )

    selected_model_name = st.selectbox(
        "Choose Prediction Model",
        ["Random Forest", "Decision Tree", "Logistic Regression", "Naive Bayes"]
    )

    st.subheader("Vehicle Specifications")
    left, right = st.columns(2)

    with left:
        cylinders = st.selectbox(
            "Cylinders", sorted(df["cylinders"].unique().tolist())
        )
        displacement = st.number_input(
            "Displacement", min_value=0.0,
            value=float(df["displacement"].median())
        )
        horsepower = st.number_input(
            "Horsepower", min_value=0.0,
            value=float(df["horsepower"].median())
        )
        weight = st.number_input(
            "Weight", min_value=0.0,
            value=float(df["weight"].median())
        )

    with right:
        acceleration = st.number_input(
            "Acceleration", min_value=0.0,
            value=float(df["acceleration"].median())
        )
        model_year = st.selectbox(
            "Model Year", sorted(df["model_year"].unique().tolist())
        )
        selected_origin = st.selectbox(
            "Origin", sorted(df["origin"].unique().tolist())
        )

    if st.button("Predict MPG Category", type="primary"):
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

        st.metric("Probability of High MPG", f"{high_probability:.2f}%")
        st.write("Selected Model:", selected_model_name)
        st.write("Selected Origin:", selected_origin)

# ==========================================================
# MODEL COMPARISON - CLASSIFICATION METRICS
# ==========================================================
elif menu == "Model Comparison":
    st.header("Classification Model Comparison")

    st.write(
        "Compare Random Forest, Decision Tree, Logistic Regression and "
        "Naive Bayes using Accuracy, Precision, Recall and F1-Score."
    )

    st.caption(
        "The target is High MPG or Low MPG. Regression metrics such as "
        "MAE, RMSE and R2 are not used in this classification comparison."
    )

    if nb_settings is not None and sync_with_notebook:
        st.info(
            "These results use the settings found in your Colab notebook "
            "(test size, random state, model parameters and MPG threshold)."
        )

    default_pct = int(round(cfg["test_size"] * 100))

    test_percentage = st.slider(
        "Testing Data Percentage",
        min_value=5,
        max_value=50,
        value=min(max(default_pct, 5), 50),
        step=1,
        key=f"test_pct_{default_pct}"
    )

    run_cfg = {**cfg, "test_size": test_percentage / 100}
    run_signature = config_signature(run_cfg)

    if st.button("Run Model Comparison", type="primary"):

        try:
            results_df, predictions, probabilities, y_test = run_models(run_cfg)

            st.session_state["model_results"] = results_df
            st.session_state["model_predictions"] = predictions
            st.session_state["model_probabilities"] = probabilities
            st.session_state["actual_values"] = y_test
            st.session_state["model_signature"] = run_signature

        except ValueError as error:
            st.error(f"Could not run model comparison: {error}")

        except Exception as error:
            st.error(f"Model comparison error: {error}")

    if (
        "model_results" in st.session_state
        and st.session_state.get("model_signature") != run_signature
    ):
        for key in (
            "model_results",
            "model_predictions",
            "model_probabilities",
            "actual_values",
            "model_signature"
        ):
            st.session_state.pop(key, None)

        st.info(
            "Settings changed. Click 'Run Model Comparison' to refresh the results."
        )

    if "model_results" in st.session_state:

        results_df = st.session_state["model_results"].copy()

        # MODEL PERFORMANCE TABLE
        st.subheader("Model Performance Table")

        st.dataframe(
            percent_table(results_df),
            use_container_width=True
        )

        # MODEL PERFORMANCE CHART
        st.subheader("Model Performance Chart")

        chart_data = results_df.melt(
            id_vars="Model",
            value_vars=METRIC_NAMES,
            var_name="Metric",
            value_name="Score"
        )

        fig = px.bar(
            chart_data,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            text=chart_data["Score"].map(
                lambda score: f"{score:.2f}"
            ),
            title="Accuracy, Precision, Recall and F1-Score Comparison"
        )

        fig.update_yaxes(
            range=[0, 1],
            tickformat=".0%"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # BEST MODEL
        best = results_df.loc[
            results_df["F1-Score"].idxmax()
        ]

        st.success(
            f"Best F1-Score: {best['Model']} "
            f"({best['F1-Score'] * 100:.2f}%)"
        )

        # RANDOM FOREST PRECISION
        rf_result = results_df[
            results_df["Model"] == "Random Forest"
        ]

        if not rf_result.empty:
            rf_precision = float(
                rf_result["Precision"].iloc[0]
            )

            st.subheader("Random Forest Performance")

            st.metric(
                "Random Forest Precision",
                f"{rf_precision * 100:.2f}%"
            )

            if rf_precision == 1.0:
                st.warning(
                    "Random Forest achieved 100% Precision. "
                    "Check for data leakage and verify that the original "
                    "MPG column is excluded from the prediction features."
                )
            else:
                st.info(
                    "Random Forest precision is calculated from its actual "
                    "predictions on the test dataset."
                )

        # CONFUSION MATRIX
        st.subheader("Confusion Matrix")

        selected_cm_model = st.selectbox(
            "Select model for Confusion Matrix",
            results_df["Model"].tolist()
        )

        actual = st.session_state["actual_values"]

        predicted = st.session_state[
            "model_predictions"
        ][selected_cm_model]

        cm = confusion_matrix(
            actual,
            predicted,
            labels=["Low MPG", "High MPG"]
        )

        cm_fig = px.imshow(
            cm,
            text_auto=True,
            x=["Predicted Low MPG", "Predicted High MPG"],
            y=["Actual Low MPG", "Actual High MPG"],
            labels={
                "x": "Predicted Category",
                "y": "Actual Category",
                "color": "Cars"
            },
            title=f"Confusion Matrix - {selected_cm_model}"
        )

        st.plotly_chart(
            cm_fig,
            use_container_width=True
        )

        # ROC CURVE
        st.subheader("ROC Curve")

        roc_fig = go.Figure()

        actual_binary = (
            actual == "High MPG"
        ).astype(int)

        for model_name in results_df["Model"]:

            model_prob = st.session_state[
                "model_probabilities"
            ][model_name]

            fpr, tpr, _ = roc_curve(
                actual_binary,
                model_prob
            )

            auc_value = roc_auc_score(
                actual_binary,
                model_prob
            )

            roc_fig.add_trace(
                go.Scatter(
                    x=fpr,
                    y=tpr,
                    mode="lines",
                    name=f"{model_name} (AUC = {auc_value:.3f})"
                )
            )

        roc_fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                line=dict(dash="dash"),
                name="Random Classifier"
            )
        )

        roc_fig.update_layout(
            title="ROC Curve Comparison",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1])
        )

        st.plotly_chart(
            roc_fig,
            use_container_width=True
        )

        # METRIC INTERPRETATION
        st.subheader("Metric Interpretation")

        st.write(
            "- **Accuracy:** Percentage of all predictions that are correct."
        )

        st.write(
            "- **Precision:** How many predicted High MPG cars are actually High MPG."
        )

        st.write(
            "- **Recall:** How many actual High MPG cars are correctly identified."
        )

        st.write(
            "- **F1-Score:** Balance between Precision and Recall."
        )

    else:
        st.info(
            "Click 'Run Model Comparison' to evaluate all four models."
        )

# ==========================================================
# COLAB NOTEBOOK VIEWER
# ==========================================================
elif menu == "Colab Notebook":
    st.header("Google Colab Notebook")

    if nb_cells is None:
        st.info(
            "Upload your downloaded Colab notebook (.ipynb) using the sidebar. "
            "Its text, code, tables, charts and outputs will be shown here."
        )
    else:
        code_cells = [c for c in nb_cells if c["type"] == "code"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Cells", len(nb_cells))
        c2.metric("Code Cells", len(code_cells))
        c3.metric(
            "Cells With Output",
            sum(1 for c in code_cells if c["outputs"])
        )

        st.subheader("Settings Detected in the Notebook")
        if nb_settings and (nb_settings.get("split") or nb_settings.get("models")):
            st.json(nb_settings)
            st.caption(
                "These values are applied to the app when 'Use the notebook's "
                "settings in this app' is ticked in the sidebar."
            )
        else:
            st.write(
                "No train/test split or model settings were found in the "
                "notebook code, so the app defaults are used."
            )

        if not nb_metrics.empty:
            st.subheader("Model Results Found in the Notebook Outputs")
            st.dataframe(percent_table(nb_metrics), use_container_width=True)

        st.divider()
        show_code = st.checkbox("Show code cells", value=True)

        for idx, cell in enumerate(nb_cells, start=1):
            if cell["type"] == "markdown":
                st.markdown(cell["source"])
            elif cell["type"] == "code":
                if show_code and cell["source"].strip():
                    st.code(cell["source"], language="python")
                render_outputs(cell["outputs"])

# ==========================================================
# NOTEBOOK VS APP - CONSISTENCY CHECK
# ==========================================================
elif menu == "Notebook vs App":
    st.header("Notebook vs App Results")

    if nb_cells is None:
        st.info("Upload your downloaded Colab notebook (.ipynb) using the sidebar.")
    elif nb_metrics.empty:
        st.warning(
            "No Accuracy, Precision, Recall and F1-Score results for the four "
            "models were found in the notebook outputs. Run the notebook in "
            "Colab, print or display the metrics table, and download it again "
            "with its outputs saved (File > Download > .ipynb)."
        )
    else:
        tolerance = st.number_input(
            "Allowed difference (percentage points)",
            min_value=0.0, max_value=10.0, value=0.5, step=0.1
        )

        with st.spinner("Training the app models with the active settings..."):
            try:
                app_results, _, _, _ = run_models(cfg)
            except ValueError as error:
                st.error(f"Could not run the app models: {error}")
                st.stop()

        left, right = st.columns(2)
        with left:
            st.subheader("Notebook")
            st.dataframe(percent_table(nb_metrics), use_container_width=True)
        with right:
            st.subheader("App")
            st.dataframe(percent_table(app_results), use_container_width=True)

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
        st.subheader("Metric-by-Metric Comparison")
        st.dataframe(comparison, use_container_width=True)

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
        for metric in METRIC_NAMES:
            fig.add_trace(go.Bar(
                x=nb_metrics["Model"], y=nb_metrics[metric],
                name=f"Notebook {metric}", legendgroup="nb", offsetgroup=f"nb{metric}"
            ))
        fig.update_layout(title="Notebook Metrics", barmode="group")
        fig.update_yaxes(range=[0, 1], tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
