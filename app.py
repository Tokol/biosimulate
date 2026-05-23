from __future__ import annotations

import math
import html
import warnings
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from fpdf import FPDF
except Exception:  # pragma: no cover - handled in Reports tab for local installs
    FPDF = None


warnings.filterwarnings("ignore")

APP_TITLE = "BioMaterial Simulation Platform"
DATA_DIR = Path(__file__).parent
OPENAI_KEY_FILE = DATA_DIR / "openai_key.txt"


APPLICATIONS = {
    "Packaging": {
        "Food tray": [
            "Water resistance",
            "Tensile strength",
            "Stiffness",
            "Impact resistance",
            "Biodegradation",
            "Cost",
            "Carbon footprint",
        ],
        "Rigid container / bottle": [
            "Stiffness",
            "Impact resistance",
            "Water resistance",
            "Thermal stability",
            "Tensile strength",
            "Cost",
            "Carbon footprint",
        ],
        "Flexible film / pouch": [
            "Flexibility",
            "Tensile strength",
            "Moisture barrier",
            "Biodegradation",
            "Cost",
            "Carbon footprint",
        ],
        "Paperboard box": [
            "Stiffness",
            "Flexural strength",
            "Water resistance",
            "Dimensional stability",
            "Cost",
            "Carbon footprint",
        ],
        "Molded pulp container": [
            "Water resistance",
            "Flexural strength",
            "Stiffness",
            "Thickness swelling resistance",
            "Biodegradation",
            "Cost",
            "Carbon footprint",
        ],
        "Protective packaging": [
            "Impact resistance",
            "Stiffness",
            "Flexural strength",
            "Low weight",
            "Cost",
            "Carbon footprint",
        ],
    },
    "Panel / board": {
        "Interior panel": [
            "Stiffness",
            "Flexural strength",
            "Dimensional stability",
            "Water absorption resistance",
            "Surface hardness",
            "Cost",
            "Carbon footprint",
        ],
        "Furniture board": [
            "Flexural strength",
            "Stiffness",
            "Hardness",
            "Water absorption resistance",
            "Dimensional stability",
            "Cost",
            "Carbon footprint",
        ],
        "Construction board": [
            "Flexural strength",
            "Stiffness",
            "Impact resistance",
            "Water absorption resistance",
            "Thermal stability",
            "Cost",
            "Carbon footprint",
        ],
        "Acoustic panel": [
            "Low weight",
            "Stiffness",
            "Dimensional stability",
            "Bio-based content",
            "Cost",
            "Carbon footprint",
        ],
        "Insulation board": [
            "Low weight",
            "Thermal stability",
            "Water absorption resistance",
            "Dimensional stability",
            "Bio-based content",
            "Cost",
            "Carbon footprint",
        ],
        "Lightweight board": [
            "Low weight",
            "Stiffness",
            "Flexural strength",
            "Impact resistance",
            "Cost",
            "Carbon footprint",
        ],
    },
    "Structural composite": {
        "Automotive part": [
            "Tensile strength",
            "Flexural strength",
            "Impact resistance",
            "Stiffness",
            "Thermal stability",
            "Low weight",
            "Cost",
            "Carbon footprint",
        ],
        "Lightweight load-bearing component": [
            "Tensile strength",
            "Flexural strength",
            "Stiffness",
            "Impact resistance",
            "Low weight",
            "Cost",
            "Carbon footprint",
        ],
        "Construction component": [
            "Flexural strength",
            "Compressive strength",
            "Stiffness",
            "Water absorption resistance",
            "Thermal stability",
            "Cost",
            "Carbon footprint",
        ],
        "Protective gear": [
            "Impact resistance",
            "Hardness",
            "Flexural strength",
            "Low weight",
            "Thermal stability",
            "Cost",
            "Carbon footprint",
        ],
        "General industrial composite": [
            "Tensile strength",
            "Flexural strength",
            "Impact resistance",
            "Hardness",
            "Stiffness",
            "Cost",
            "Carbon footprint",
        ],
    },
    "Coating / barrier layer": {
        "Moisture barrier coating": [
            "Water resistance",
            "Moisture barrier",
            "Wetting time",
            "Contact angle",
            "Flexibility",
            "Biodegradation",
            "Cost",
            "Carbon footprint",
        ],
        "Paper coating": [
            "Water resistance",
            "Moisture barrier",
            "Flexibility",
            "Adhesion potential",
            "Biodegradation",
            "Cost",
            "Carbon footprint",
        ],
        "Food-contact barrier concept": [
            "Water resistance",
            "Moisture barrier",
            "Biodegradation",
            "Thermal stability",
            "Surface stability",
            "Cost",
            "Carbon footprint",
        ],
        "Surface protection layer": [
            "Water resistance",
            "Hardness",
            "Surface stability",
            "Impact resistance",
            "Thermal stability",
            "Cost",
            "Carbon footprint",
        ],
        "Biopolymer coating": [
            "Water resistance",
            "Moisture barrier",
            "Flexibility",
            "Biodegradation",
            "Bio-based content",
            "Cost",
            "Carbon footprint",
        ],
        "Water-repellent coating": [
            "Water resistance",
            "Contact angle",
            "Wetting time",
            "Moisture barrier",
            "Surface stability",
            "Cost",
            "Carbon footprint",
        ],
    },
}


PARAMETER_TO_PROPERTIES = {
    "Tensile strength": ["tensile_strength"],
    "Flexural strength": ["flexural_strength"],
    "Stiffness": ["storage_modulus", "youngs_modulus", "elastic_modulus", "flexural_modulus"],
    "Impact resistance": ["impact_strength"],
    "Surface hardness": ["hardness"],
    "Hardness": ["hardness"],
    "Water resistance": ["water_absorption", "wetting_time", "water_contact_angle"],
    "Water absorption resistance": ["water_absorption"],
    "Moisture barrier": ["moisture_absorption", "water_absorption", "wetting_time"],
    "Wetting time": ["wetting_time"],
    "Contact angle": ["water_contact_angle"],
    "Thickness swelling resistance": ["thickness_swelling"],
    "Dimensional stability": ["thickness_swelling", "length_expansion"],
    "Thermal stability": [
        "thermal_degradation_temperature",
        "t5_percent_degradation_temperature",
        "thermal_degradation_temperature_PLA",
        "thermal_degradation_temperature_PHB",
    ],
    "Biodegradation": ["biodegradation_weight_loss"],
    "Bio-based content": [],
    "Low weight": ["density"],
    "Flexibility": ["tensile_strain_at_break"],
    "Adhesion potential": [],
    "Surface stability": ["water_contact_angle", "hardness"],
    "Compressive strength": ["compressive_modulus"],
    "Cost": [],
    "Carbon footprint": [],
}


MODEL_SPECS = {
    "tensile_strength": {
        "file": "tensile_strength_model_dataset_features.csv",
        "model": "tensile_strength_model.pkl",
        "label": "Tensile strength",
        "unit": "MPa",
        "trust": "Medium-low baseline",
        "range": (0, 100),
    },
    "water_absorption": {
        "file": "water_absorption_model_dataset_features.csv",
        "model": "water_absorption_model.pkl",
        "label": "Water absorption",
        "unit": "%",
        "trust": "Medium-low baseline",
        "range": (0, 100),
        "lower_is_better": True,
    },
    "flexural_strength": {
        "file": "flexural_strength_model_dataset_features.csv",
        "model": "flexural_strength_model.pkl",
        "label": "Flexural strength",
        "unit": "MPa",
        "trust": "Low experimental",
        "range": (0, 50),
    },
    "impact_strength": {
        "file": "impact_strength_model_dataset_features.csv",
        "model": "impact_strength_model.pkl",
        "label": "Impact strength",
        "unit": "kJ/m2",
        "trust": "Low experimental",
        "range": (0, 0.15),
    },
    "hardness": {
        "file": "hardness_model_dataset_features.csv",
        "model": "hardness_model.pkl",
        "label": "Hardness",
        "unit": "Shore D",
        "trust": "Low experimental",
        "range": (0, 600),
    },
    "storage_modulus": {
        "file": "storage_modulus_model_dataset_features.csv",
        "model": "storage_modulus_model.pkl",
        "label": "Storage modulus",
        "unit": "MPa",
        "trust": "Low-medium experimental",
        "range": (0, 5500),
    },
}


LOWER_IS_BETTER = {"water_absorption", "moisture_absorption", "thickness_swelling", "length_expansion", "density"}
DOMAIN_HINTS = {
    "Packaging": {"packaging"},
    "Panel / board": {"panel_board", "construction"},
    "Structural composite": {"structural_composite", "automotive", "industrial_composite"},
    "Coating / barrier layer": {"coating_barrier", "packaging"},
}
TRACE_DROP = {
    "formulation_id",
    "source_paper_id",
    "source_paper_title",
    "formulation_code",
    "target_value",
    "target_unit",
    "target_property_name",
    "test_standard",
    "confidence_level",
    "notes",
}


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(180deg, #f6f8fb 0%, #eef2f6 100%);
        }
        [data-testid="stSidebar"] {
            background: #101820;
            color: white;
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] span {
            color: #eef5f8;
        }
        input,
        textarea,
        [data-baseweb="input"] input,
        [data-baseweb="textarea"] textarea {
            color: #15232d !important;
            -webkit-text-fill-color: #15232d !important;
        }
        [data-testid="stNumberInput"] input,
        [data-testid="stTextInput"] input {
            background: #ffffff !important;
            color: #15232d !important;
            -webkit-text-fill-color: #15232d !important;
        }
        [data-testid="stSlider"] [data-baseweb="slider"] div {
            color: #05070a !important;
            -webkit-text-fill-color: #05070a !important;
        }
        [data-testid="stSlider"] [data-testid="stThumbValue"],
        [data-testid="stSlider"] [data-testid="stTickBarMin"],
        [data-testid="stSlider"] [data-testid="stTickBarMax"] {
            color: #05070a !important;
            -webkit-text-fill-color: #05070a !important;
        }
        [data-testid="stSlider"] label p {
            color: #c43d32 !important;
            font-weight: 850 !important;
        }
        [data-testid="stSidebar"] [data-testid="stMetricLabel"] p {
            color: #ff7b6e !important;
            font-weight: 850 !important;
        }
        [data-testid="stSidebar"] [data-testid="stMetricValue"] {
            color: #05070a !important;
            -webkit-text-fill-color: #05070a !important;
        }
        [data-testid="stSidebar"] [data-testid="stMetricValue"] *,
        [data-testid="stSidebar"] div[data-testid="stMetric"] [data-testid="stMetricValue"] div {
            color: #05070a !important;
            -webkit-text-fill-color: #05070a !important;
            opacity: 1 !important;
        }
        [data-testid="stSidebar"] .stButton > button {
            background: #ffffff !important;
            color: #101820 !important;
            border: 1px solid #9ed4c7 !important;
            font-weight: 850 !important;
        }
        [data-testid="stSidebar"] .stButton > button p,
        [data-testid="stSidebar"] .stButton > button span {
            color: #101820 !important;
            -webkit-text-fill-color: #101820 !important;
            opacity: 1 !important;
        }
        [data-testid="stSidebar"] .stButton > button:hover {
            background: #d7efe6 !important;
            border-color: #0e7c66 !important;
        }
        .decision-strip {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 10px;
            margin: 12px 0 18px;
        }
        .decision-card {
            background: #ffffff;
            border: 1px solid #dbe3ea;
            border-radius: 8px;
            padding: 12px 14px;
        }
        .decision-card strong {
            display: block;
            color: #15232d;
            font-size: 14px;
            margin-bottom: 4px;
        }
        .decision-card span {
            color: #60717d;
            font-size: 12px;
            line-height: 1.45;
        }
        .advisor-card {
            position: relative;
            border: 1px solid #cdd9e2;
            background: linear-gradient(135deg, #ffffff 0%, #f5f9fb 100%);
            border-radius: 8px;
            padding: 16px 16px 16px 78px;
            min-height: 76px;
            margin-top: 10px;
        }
        .advisor-avatar {
            position: absolute;
            left: 16px;
            top: 17px;
            width: 44px;
            height: 44px;
            border-radius: 50%;
            background: #15232d;
            color: white;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 900;
            box-shadow: 0 0 0 0 rgba(14, 124, 102, .35);
            animation: advisorPulse 2.4s ease-in-out infinite;
        }
        @keyframes advisorPulse {
            0% { box-shadow: 0 0 0 0 rgba(14, 124, 102, .30); }
            70% { box-shadow: 0 0 0 10px rgba(14, 124, 102, 0); }
            100% { box-shadow: 0 0 0 0 rgba(14, 124, 102, 0); }
        }
        .advisor-title {
            color: #15232d;
            font-weight: 900;
            margin-bottom: 4px;
        }
        .advisor-copy {
            color: #425563;
            font-size: 14px;
            line-height: 1.45;
        }
        .plain-note {
            background: #f7fafc;
            border-left: 4px solid #0e7c66;
            padding: 10px 12px;
            border-radius: 6px;
            color: #344b5a;
            margin-bottom: 12px;
        }
        .formula-strip {
            background: #15232d;
            color: #ffffff;
            border-radius: 8px;
            padding: 14px 16px;
            margin-bottom: 12px;
            border: 1px solid #314656;
        }
        .formula-title {
            font-size: 12px;
            color: #9ed4c7;
            text-transform: uppercase;
            letter-spacing: .08em;
            font-weight: 900;
            margin-bottom: 6px;
        }
        .formula-line {
            font-size: 19px;
            font-weight: 900;
            line-height: 1.35;
        }
        .formula-process {
            color: #c7d7df;
            margin-top: 6px;
            font-size: 13px;
        }
        .brief-panel {
            background: #ffffff;
            border: 1px solid #d4dee6;
            border-radius: 8px;
            padding: 20px;
            margin-bottom: 14px;
            box-shadow: 0 10px 28px rgba(16, 24, 32, .06);
        }
        .brief-panel h3 {
            margin: 0 0 6px 0;
            color: #15232d;
        }
        .brief-panel p {
            margin: 0 0 12px 0;
            color: #536876;
            font-size: 14px;
        }
        .brief-input-label {
            color: #15232d;
            font-weight: 900;
            margin: 8px 0 6px;
            font-size: 15px;
        }
        [data-testid="stTextArea"] textarea {
            min-height: 150px !important;
            border: 2px solid #31556a !important;
            border-radius: 8px !important;
            background: #ffffff !important;
            color: #05070a !important;
            -webkit-text-fill-color: #05070a !important;
            font-size: 16px !important;
            line-height: 1.45 !important;
        }
        [data-testid="stTextArea"] textarea::placeholder {
            color: #718493 !important;
            -webkit-text-fill-color: #718493 !important;
        }
        .hint-row {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-top: 10px;
        }
        .hint-chip {
            border: 1px solid #cbd8e0;
            background: #f5f8fa;
            border-radius: 999px;
            padding: 5px 10px;
            color: #415665;
            font-size: 12px;
            font-weight: 700;
        }
        .parsed-box {
            background: #101820;
            border: 1px solid #304556;
            border-radius: 8px;
            padding: 13px 15px;
            color: #dce8ee;
            margin: 8px 0 16px;
        }
        .parsed-box code {
            color: #9ed4c7;
            white-space: pre-wrap;
        }
        .workbench-shell {
            background: #ffffff;
            border: 1px solid #d4dee6;
            border-radius: 8px;
            padding: 16px;
            box-shadow: 0 12px 30px rgba(16, 24, 32, .06);
            margin-bottom: 14px;
        }
        .readiness-list {
            display: grid;
            gap: 8px;
            margin-top: 10px;
        }
        .check-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            border: 1px solid #dbe3ea;
            border-radius: 8px;
            padding: 9px 10px;
            color: #263f50;
            background: #f8fbfc;
            font-size: 13px;
            font-weight: 750;
        }
        .check-row strong {
            color: #0e7c66;
        }
        .check-row.warn strong {
            color: #b45c00;
        }
        .verdict-card {
            background: linear-gradient(135deg, #101820 0%, #203241 100%);
            color: #ffffff;
            border-radius: 8px;
            padding: 18px;
            border: 1px solid #304556;
            margin: 12px 0 16px;
        }
        .verdict-kicker {
            color: #9ed4c7;
            font-size: 12px;
            text-transform: uppercase;
            font-weight: 900;
            letter-spacing: .08em;
            margin-bottom: 6px;
        }
        .verdict-main {
            font-size: 28px;
            line-height: 1.15;
            font-weight: 950;
            margin-bottom: 8px;
        }
        .verdict-copy {
            color: #d4e2e9;
            line-height: 1.45;
            font-size: 14px;
        }
        .hero {
            padding: 26px 30px;
            border-radius: 8px;
            background: linear-gradient(135deg, #101820 0%, #203241 55%, #31556a 100%);
            color: white;
            margin-bottom: 18px;
        }
        .hero h1 {
            margin: 0;
            font-size: 34px;
            letter-spacing: 0;
        }
        .hero p {
            margin-top: 8px;
            color: #d6e1e8;
            font-size: 15px;
        }
        .status-pill {
            display: inline-block;
            padding: 5px 10px;
            border-radius: 999px;
            background: #d7efe6;
            color: #0e5f46;
            font-size: 12px;
            font-weight: 700;
            margin-right: 6px;
        }
        .warning-pill {
            display: inline-block;
            padding: 5px 10px;
            border-radius: 999px;
            background: #fff0d1;
            color: #8a5a00;
            font-size: 12px;
            font-weight: 700;
        }
        .section-label {
            color: #4d5f6c;
            font-size: 12px;
            text-transform: uppercase;
            font-weight: 800;
            letter-spacing: .08em;
            margin-bottom: 6px;
        }
        div[data-testid="stMetric"] {
            background: white;
            border: 1px solid #dbe3ea;
            border-radius: 8px;
            padding: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_static_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    formulations = pd.read_csv(DATA_DIR / "formulation_dataset.csv")
    materials = pd.read_csv(DATA_DIR / "material_library.csv")
    cost = pd.read_csv(DATA_DIR / "material_cost_static.csv")
    carbon = pd.read_csv(DATA_DIR / "material_carbon_static.csv")
    formulations["measured_property_value_numeric"] = pd.to_numeric(formulations["measured_property_value"], errors="coerce")
    return formulations, materials, cost, carbon


@st.cache_data
def load_research_source_table() -> pd.DataFrame:
    excel_path = DATA_DIR / "Elicit - Natural Fiber Bio-Based Composite Data Sources - readable table.xlsx"
    csv_path = DATA_DIR / "Elicit - Natural Fiber Bio-Based Composite Data Sources.csv"
    if excel_path.exists():
        df = pd.read_excel(excel_path)
    elif csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        return pd.DataFrame()

    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]
    access_cols = [col for col in df.columns if col.lower().strip() in {"accees", "access"}]
    df = df.drop(columns=access_cols, errors="ignore")
    for col in df.columns:
        df[col] = df[col].fillna("").astype(str).str.strip()
    return df


@st.cache_resource
def load_or_train_models() -> dict[str, dict[str, object]]:
    bundles: dict[str, dict[str, object]] = {}
    for prop, spec in MODEL_SPECS.items():
        dataset_path = DATA_DIR / spec["file"]
        if not dataset_path.exists():
            continue
        df = pd.read_csv(dataset_path)
        df["target_value"] = pd.to_numeric(df["target_value"], errors="coerce")
        df = df.dropna(subset=["target_value"]).reset_index(drop=True)
        X = make_feature_matrix(df)
        y = df["target_value"].astype(float)

        # The Colab-exported .pkl files can be sensitive to scikit-learn
        # versions. For the Streamlit prototype, train equivalent lightweight
        # baseline models from the uploaded feature CSVs at startup so the demo
        # remains portable and reproducible.
        source = "runtime baseline from feature CSV"
        model = build_small_model(X, prop)
        model.fit(X, y)

        bundles[prop] = {
            "model": model,
            "source": source,
            "df": df,
            "X": X,
            "X_columns": X.columns.tolist(),
            "numeric_columns": X.select_dtypes(include=[np.number]).columns.tolist(),
            "row_count": len(df),
            "trust": spec["trust"],
        }
    return bundles


def make_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    X = df.drop(columns=[c for c in TRACE_DROP if c in df.columns], errors="ignore").copy()
    for col in X.columns:
        numeric = pd.to_numeric(X[col], errors="coerce")
        original_non_null = X[col].notna().sum()
        numeric_non_null = numeric.notna().sum()
        if original_non_null and numeric_non_null / original_non_null >= 0.8:
            X[col] = numeric
        else:
            X[col] = X[col].astype("object").where(X[col].notna(), "")
    return X


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
    return ColumnTransformer(
        [
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_cols),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="missing")), ("onehot", encoder)]), categorical_cols),
        ]
    )


def build_small_model(X: pd.DataFrame, prop: str) -> Pipeline:
    if prop in {"tensile_strength", "water_absorption"}:
        estimator = RandomForestRegressor(n_estimators=300, max_depth=3, random_state=42)
    elif len(X) < 8:
        estimator = Ridge(alpha=1.0)
    else:
        estimator = ExtraTreesRegressor(n_estimators=300, max_depth=3, random_state=42)
    return Pipeline([("preprocess", build_preprocessor(X)), ("model", estimator)])


def clean(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def contains_any(text: str, terms: list[str]) -> bool:
    lower = text.lower()
    return any(term.lower() in lower for term in terms)


def normalize_scores(values: pd.Series, lower_is_better: bool) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    if values.dropna().empty:
        return pd.Series(0.0, index=values.index)
    min_value, max_value = values.min(), values.max()
    if math.isclose(float(min_value), float(max_value)):
        return pd.Series(1.0, index=values.index)
    scaled = (values - min_value) / (max_value - min_value)
    return (1 - scaled if lower_is_better else scaled).fillna(0.0)


def build_candidates(formulations: pd.DataFrame, application: str, weights: dict[str, int]) -> pd.DataFrame:
    base_cols = [
        "formulation_id",
        "source_paper_id",
        "source_paper_title",
        "application_domain",
        "material_system",
        "formulation_code",
        "matrix_material",
        "matrix_material_id",
        "reinforcement_material",
        "reinforcement_material_id",
        "additive_material",
        "additive_material_id",
        "coating_material",
        "coating_material_id",
        "plasticizer_material",
        "plasticizer_material_id",
        "confidence_level",
        "notes",
    ]
    candidates = formulations[base_cols].drop_duplicates("formulation_id").copy()
    candidates["rule_score"] = 0.0

    domain_hints = DOMAIN_HINTS.get(application, set())
    if domain_hints:
        candidates["rule_score"] += candidates["application_domain"].fillna("").map(lambda value: 10 if value in domain_hints else 0)

    detail_map: dict[str, list[str]] = {fid: [] for fid in candidates["formulation_id"]}
    for parameter, weight in weights.items():
        if weight <= 0:
            continue
        properties = PARAMETER_TO_PROPERTIES.get(parameter, [])
        if not properties:
            if parameter in {"Cost", "Carbon footprint"}:
                detail_map = {k: v + [parameter] for k, v in detail_map.items()}
            continue

        matching = formulations[formulations["measured_property_name"].isin(properties)].copy()
        if matching.empty:
            continue
        matching["property_score"] = 0.0
        for prop, group in matching.groupby("measured_property_name"):
            matching.loc[group.index, "property_score"] = normalize_scores(
                group["measured_property_value_numeric"], prop in LOWER_IS_BETTER
            )

        best = matching.groupby("formulation_id")["property_score"].max()
        candidates = candidates.merge(best.rename(f"rule_{parameter}"), left_on="formulation_id", right_index=True, how="left")
        candidates["rule_score"] += candidates[f"rule_{parameter}"].fillna(0) * weight * 12
        for fid in matching["formulation_id"].unique():
            detail_map.setdefault(fid, []).append(parameter)

    candidates["matched_priorities"] = candidates["formulation_id"].map(lambda fid: ", ".join(dict.fromkeys(detail_map.get(fid, []))))
    material_text = candidates[["material_system", "matrix_material", "reinforcement_material", "additive_material", "coating_material"]].fillna("").agg(" ".join, axis=1)
    candidates["bio_signal"] = material_text.map(lambda text: 1 if contains_any(text, ["pla", "phb", "phbv", "cellulose", "wood", "palf", "coir", "sisal", "lignin"]) else 0)
    candidates["rule_score"] += candidates["bio_signal"] * 5
    return candidates.sort_values("rule_score", ascending=False).reset_index(drop=True)


def feature_row_for_candidate(prop: str, formulation_id: str, bundles: dict[str, dict[str, object]]) -> pd.DataFrame | None:
    bundle = bundles.get(prop)
    if not bundle:
        return None
    df = bundle["df"]
    matches = df.index[df["formulation_id"] == formulation_id].tolist()
    if matches:
        X = bundle["X"].iloc[[matches[0]]].copy()
        return X[bundle["X_columns"]]

    # Fallback for demo screening: all feature datasets share the engineered
    # columns, so if this formulation appears in another property dataset we can
    # reuse that row as the candidate feature vector for the current model.
    for other in bundles.values():
        other_matches = other["df"].index[other["df"]["formulation_id"] == formulation_id].tolist()
        if not other_matches:
            continue
        X = other["X"].iloc[[other_matches[0]]].copy()
        for col in bundle["X_columns"]:
            if col not in X.columns:
                X[col] = np.nan
        X = X[bundle["X_columns"]].copy()
        numeric_cols = set(bundle.get("numeric_columns", []))
        for col in X.columns:
            if col in numeric_cols:
                X[col] = pd.to_numeric(X[col], errors="coerce")
            else:
                X[col] = X[col].astype("object").where(X[col].notna(), "")
        return X
    return None


def predict_candidate(candidate: pd.Series, bundles: dict[str, dict[str, object]]) -> pd.DataFrame:
    rows = []
    fid = candidate["formulation_id"]
    for prop, spec in MODEL_SPECS.items():
        X = feature_row_for_candidate(prop, fid, bundles)
        if X is None:
            rows.append(
                {
                    "property": prop,
                    "label": spec["label"],
                    "prediction": np.nan,
                    "unit": spec["unit"],
                    "trust": "No direct feature row",
                    "model_source": "not available for this formulation",
                }
            )
            continue
        pred = float(bundles[prop]["model"].predict(X)[0])
        rows.append(
            {
                "property": prop,
                "label": spec["label"],
                "prediction": pred,
                "unit": spec["unit"],
                "trust": bundles[prop]["trust"],
                "model_source": bundles[prop]["source"],
            }
        )
    return pd.DataFrame(rows)


def prediction_score_for_parameter(predictions: pd.DataFrame, parameter: str) -> float | None:
    properties = [prop for prop in PARAMETER_TO_PROPERTIES.get(parameter, []) if prop in MODEL_SPECS]
    if not properties:
        return None
    scores = []
    for prop in properties:
        row = predictions[predictions["property"] == prop]
        if row.empty or pd.isna(row.iloc[0]["prediction"]):
            continue
        spec = MODEL_SPECS[prop]
        low, high = spec["range"]
        if high == low:
            continue
        raw = (float(row.iloc[0]["prediction"]) - low) / (high - low)
        raw = max(0.0, min(1.0, raw))
        scores.append(1 - raw if spec.get("lower_is_better") else raw)
    if not scores:
        return None
    return float(np.mean(scores))


def ml_score_from_predictions(predictions: pd.DataFrame, weights: dict[str, int]) -> tuple[float, list[dict[str, object]]]:
    weighted_total = 0.0
    weight_sum = 0.0
    contributions: list[dict[str, object]] = []
    for parameter, weight in weights.items():
        if weight <= 0:
            continue
        score = prediction_score_for_parameter(predictions, parameter)
        if score is None:
            continue
        weighted_total += score * weight
        weight_sum += weight
        contributions.append(
            {
                "priority": parameter,
                "weight": weight,
                "score": score * 100,
                "weighted_points": score * weight * 100,
            }
        )
    if weight_sum == 0:
        return 0.0, contributions
    return float((weighted_total / weight_sum) * 100), contributions


def static_fit_score(cost_value: float, carbon_value: float, weights: dict[str, int]) -> float:
    scores = []
    if weights.get("Cost", 0) > 0 and not pd.isna(cost_value):
        scores.append(max(0.0, min(100.0, (1 - float(cost_value) / 20) * 100)))
    if weights.get("Carbon footprint", 0) > 0 and not pd.isna(carbon_value):
        scores.append(max(0.0, min(100.0, (1 - float(carbon_value) / 12) * 100)))
    if not scores:
        return 50.0
    return float(np.mean(scores))


def rank_candidates_ml_led(
    candidates: pd.DataFrame,
    bundles: dict[str, dict[str, object]],
    cost: pd.DataFrame,
    carbon: pd.DataFrame,
    weights: dict[str, int],
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, dict[str, object]], dict[str, list[dict[str, object]]]]:
    prediction_map: dict[str, pd.DataFrame] = {}
    estimate_map: dict[str, dict[str, object]] = {}
    contribution_map: dict[str, list[dict[str, object]]] = {}
    rows = []
    max_rule = float(candidates["rule_score"].max()) if not candidates.empty else 0.0
    for _, candidate in candidates.iterrows():
        fid = clean(candidate.get("formulation_id"))
        predictions = predict_candidate(candidate, bundles)
        estimate = estimate_cost_carbon(candidate, bundles, cost, carbon)
        ml_score, contributions = ml_score_from_predictions(predictions, weights)
        rule_support = 0.0 if max_rule <= 0 else float(candidate["rule_score"]) / max_rule * 100
        static_score = static_fit_score(float(estimate["cost"]), float(estimate["carbon"]), weights)
        final_score = 0.70 * ml_score + 0.20 * rule_support + 0.10 * static_score
        coverage = int(predictions["prediction"].notna().sum())

        prediction_map[fid] = predictions
        estimate_map[fid] = estimate
        contribution_map[fid] = contributions
        row = candidate.to_dict()
        row.update(
            {
                "ml_score": ml_score,
                "rule_support_score": rule_support,
                "cost_carbon_score": static_score,
                "final_score": final_score,
                "ml_coverage": coverage,
                "estimated_cost_usd_kg": estimate["cost"],
                "estimated_carbon_kgco2e_kg": estimate["carbon"],
            }
        )
        rows.append(row)
    ranked = pd.DataFrame(rows).sort_values("final_score", ascending=False).reset_index(drop=True)
    return ranked, prediction_map, estimate_map, contribution_map


def component_values(row: pd.Series, role: str) -> list[tuple[str, float]]:
    ids = [part.strip() for part in clean(row.get(f"{role}_material_id")).split(";") if part.strip()]
    weights = clean(row.get(f"{role}_wt_percent"))
    if not ids or not weights:
        return []

    pieces = [part.strip() for part in weights.split(";") if part.strip()]
    values: list[float] = []
    for piece in pieces:
        found = pd.to_numeric(pd.Series([extract_first_number(piece)]), errors="coerce").iloc[0]
        if pd.notna(found):
            values.append(float(found))

    if len(values) == len(ids):
        return list(zip(ids, values))
    number = pd.to_numeric(pd.Series([weights]), errors="coerce").iloc[0]
    if pd.notna(number):
        if len(ids) == 1:
            return [(ids[0], float(number))]
        return [(mid, float(number) / len(ids)) for mid in ids]
    return []


def extract_first_number(value: object) -> str:
    if pd.isna(value):
        return ""
    match = __import__("re").search(r"[-+]?\d*\.?\d+", str(value))
    return match.group(0) if match else ""


def material_lookup(materials: pd.DataFrame) -> dict[str, str]:
    return materials.set_index("material_id")["material_name"].to_dict()


def role_label(role: str) -> str:
    return {
        "matrix": "Matrix",
        "reinforcement": "Reinforcement",
        "additive": "Additive",
        "coating": "Coating",
        "plasticizer": "Plasticizer",
    }.get(role, role.title())


def role_plain_explanation(role: str, material: str) -> str:
    role_lower = role.lower()
    material_lower = material.lower()
    if role_lower == "matrix":
        return "Main continuous phase: this is the material that holds the formulation together."
    if role_lower == "reinforcement":
        return "Strength-building phase: this fiber/filler is added to improve stiffness, strength, or impact behavior."
    if role_lower == "additive":
        if "lignin" in material_lower:
            return "Bio-based modifier: lignin can support stiffness, water response, and renewable-content claims."
        return "Modifier: a smaller ingredient used to tune processing or performance."
    if role_lower == "coating":
        return "Surface layer: used to change barrier, wetting, or surface-protection behavior."
    if role_lower == "plasticizer":
        return "Flexibility modifier: used to soften the polymer and improve processability."
    return "Formulation component extracted from the research dataset."


def material_family_note(material: str) -> str:
    text = material.lower()
    if "pla" in text:
        return "PLA is a bio-based polymer commonly used when stiffness and compostability positioning matter."
    if "wood pulp" in text or "cellulose" in text:
        return "Cellulose/wood-pulp materials are renewable fiber networks often used in molded pulp and paper-based products."
    if "palf" in text:
        return "PALF means pineapple leaf fiber, a natural reinforcement from agricultural residue."
    if "coir" in text:
        return "Coir is coconut husk fiber; it can add natural-fiber content and toughness."
    if "lignin" in text:
        return "Lignin is a plant-derived aromatic biopolymer, often treated as a bio-based additive."
    if "epoxy" in text:
        return "Epoxy is a high-performance thermoset matrix, usually stronger but less bio-based."
    if "polyester" in text:
        return "Polyester resin is a thermoset matrix used in structural composites."
    if "pet" in text or "hdpe" in text:
        return "PET/HDPE blends are recycled or commodity polymer matrices, useful as an industrial baseline."
    return ""


def formulation_recipe(candidate: pd.Series, bundles: dict[str, dict[str, object]], materials: pd.DataFrame) -> tuple[list[dict[str, str]], str, str]:
    row = representative_feature_row(candidate, bundles)
    if row is None:
        return [], "Processing not stated", "No feature-row composition available for this candidate."

    names = material_lookup(materials)
    items: list[dict[str, str]] = []
    for role in ["matrix", "reinforcement", "additive", "coating", "plasticizer"]:
        for material_id, wt_percent in component_values(row, role):
            items.append(
                {
                    "role": role_label(role),
                    "material": names.get(material_id, material_id),
                    "material_id": material_id,
                    "wt_percent": f"{wt_percent:g}",
                }
            )

    component_ids = {item["material_id"] for item in items}
    if clean(row.get("source_paper_id")) == "P04" and "MAT010" not in component_ids:
        explicit = sum(float(item["wt_percent"]) for item in items if item["wt_percent"])
        if explicit < 100 and "MAT010" in clean(row.get("matrix_material_id")):
            items.insert(
                0,
                {
                    "role": "Matrix",
                    "material": names.get("MAT010", "wood pulp"),
                    "material_id": "MAT010",
                    "wt_percent": f"{100 - explicit:g}",
                },
            )

    method = clean(row.get("processing_method")) or clean(candidate.get("processing_method")) or "Processing not stated"
    return items, processing_shortcut(method), method


def processing_shortcut(method: str) -> str:
    lower = method.lower()
    tags = []
    if "dual-screw" in lower or "twin-screw" in lower:
        tags.append("DSE")
    if "compression" in lower:
        tags.append("CM")
    if "hot pressing" in lower or "hot press" in lower:
        tags.append("HP")
    if "slurry" in lower:
        tags.append("SM")
    if "solvent" in lower or "impregnation" in lower:
        tags.append("SI")
    if "hand lay" in lower:
        tags.append("HL")
    if "two-roll" in lower:
        tags.append("TRM")
    return " + ".join(tags) if tags else method[:36]


def render_recipe_card(items: list[dict[str, str]], processing_label: str, processing_detail: str) -> None:
    st.markdown("### Recommended formulation")
    if not items:
        st.warning("The formulation identity is known, but composition percentages were not explicit enough to show a recipe.")
        return

    formula = " + ".join(f"{item['wt_percent']} wt% {item['material']}" for item in items)
    st.markdown(
        f"""
        <div class="formula-strip">
            <div class="formula-title">Recommended formula</div>
            <div class="formula-line">{formula}</div>
            <div class="formula-process">Processing: {processing_label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="plain-note"><strong>Plain meaning:</strong> the matrix is the main body of the material, '
        "reinforcements carry load or improve stiffness, and additives/coatings tune water, surface, or processing behavior.</div>",
        unsafe_allow_html=True,
    )

    for item in items:
        explanation = role_plain_explanation(item["role"], item["material"])
        family_note = material_family_note(item["material"])
        note = family_note or explanation
        st.markdown(
            f"""
            <div style="display:flex;align-items:center;justify-content:space-between;
                        padding:12px 14px;margin-bottom:8px;border:1px solid #dbe3ea;
                        border-radius:8px;background:#ffffff;">
                <div>
                    <div style="font-size:12px;color:#60717d;text-transform:uppercase;font-weight:800;letter-spacing:.06em;">{item['role']}</div>
                    <div style="font-size:18px;font-weight:800;color:#15232d;">{item['material']}</div>
                    <div style="font-size:13px;color:#536876;max-width:560px;line-height:1.35;">{note}</div>
                </div>
                <div style="font-size:24px;font-weight:900;color:#0e7c66;">{item['wt_percent']} wt%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("Material IDs and traceability", expanded=False):
        trace_rows = [{"role": item["role"], "material": item["material"], "material_id": item["material_id"]} for item in items]
        st.dataframe(pd.DataFrame(trace_rows), hide_index=True, use_container_width=True)
        st.caption("Material IDs are internal links to material_library.csv; the user-facing recommendation should use names and roles.")

    with st.expander(f"Processing route: {processing_label}", expanded=False):
        st.write(processing_detail)
        st.caption("Abbreviations: DSE = dual/twin-screw extrusion, CM = compression molding, HP = hot pressing, SM = slurry mixing, SI = solvent impregnation, HL = hand lay-up, TRM = two-roll milling.")


def local_interpretation(candidate: pd.Series, predictions: pd.DataFrame, estimate: dict[str, object], recipe: list[dict[str, str]]) -> str:
    recipe_text = ", ".join(f"{x['material']} {x['wt_percent']} wt%" for x in recipe) or "composition partly unavailable"
    key_preds = []
    for prop in ["tensile_strength", "water_absorption"]:
        row = predictions[predictions["property"] == prop]
        if not row.empty and pd.notna(row.iloc[0]["prediction"]):
            key_preds.append(f"{row.iloc[0]['label'].lower()} around {row.iloc[0]['prediction']:.3g} {row.iloc[0]['unit']}")
    estimate_text = []
    if not pd.isna(estimate["cost"]):
        estimate_text.append(f"estimated material cost is about ${estimate['cost']:.2f}/kg")
    if not pd.isna(estimate["carbon"]):
        estimate_text.append(f"estimated carbon is about {estimate['carbon']:.2f} kgCO2e/kg")
    return (
        f"This candidate is recommended as a practical screening recipe: {recipe_text}. "
        f"It was prioritized by the baseline ML layer for the inferred requirement weights, with model estimates of "
        f"{', '.join(key_preds) if key_preds else 'a partial property profile'}. "
        f"The rule-based evidence side-check links it to {clean(candidate.get('matched_priorities')) or 'the selected application priorities'}. "
        f"{'; '.join(estimate_text)}. Treat this as a prototype recommendation: the models are trained from the initial 9-paper dataset and need more formulation data before engineering qualification."
    )


def recommendation_basis_text(predictions: pd.DataFrame) -> str:
    ml_count = int(predictions["prediction"].notna().sum()) if "prediction" in predictions else 0
    return (
        "ML-prioritized, evidence-supported. The candidate is ranked mainly by six baseline property models using the chosen priorities; "
        f"rule-based research evidence is shown as support. Current ML coverage: {ml_count}/6 models."
    )


def render_decision_strip(candidate: pd.Series, predictions: pd.DataFrame, estimate: dict[str, object]) -> None:
    ml_count = int(predictions["prediction"].notna().sum())
    cost_label = "Static factors"
    if pd.isna(estimate["cost"]) and pd.isna(estimate["carbon"]):
        cost_label = "Not estimated"
    st.markdown(
        f"""
        <div class="decision-strip">
            <div class="decision-card">
                <strong>1. ML priority score</strong>
                <span>Main recommendation layer. Score: {float(candidate.get('ml_score', 0)):.1f}/100 from model predictions and the parsed requirement weights.</span>
            </div>
            <div class="decision-card">
                <strong>2. Rule evidence support</strong>
                <span>Paper-extracted evidence checks whether the recommendation is grounded. Support: {float(candidate.get('rule_support_score', 0)):.1f}/100.</span>
            </div>
            <div class="decision-card">
                <strong>3. Cost + carbon screen</strong>
                <span>{cost_label}; prototype estimates only, not supplier quotes or certified LCA.</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_advisor_panel(text: str) -> None:
    safe_text = clean_advisor_text(text)
    st.markdown(
        f"""
        <div class="advisor-card">
            <div class="advisor-avatar">MS</div>
            <div class="advisor-title">Material scientist interpretation</div>
            <div class="advisor-copy">{safe_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def clean_advisor_text(text: str) -> str:
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"^\s*[-*]\s+", "", text, flags=re.MULTILINE)
    text = html.escape(text)
    text = re.sub(r"\n{2,}", "<br><br>", text)
    return text.replace("\n", "<br>")


def openai_interpretation(api_key: str, candidate: pd.Series, predictions: pd.DataFrame, estimate: dict[str, object], recipe: list[dict[str, str]]) -> str:
    if not api_key:
        return ""
    try:
        from openai import OpenAI  # type: ignore
    except Exception:
        return ""

    client = OpenAI(api_key=api_key)
    prompt = {
        "candidate": {
            "formulation_code": clean(candidate.get("formulation_code")),
            "material_system": clean(candidate.get("material_system")),
            "matched_priorities": clean(candidate.get("matched_priorities")),
            "recipe": recipe,
            "cost_usd_per_kg": None if pd.isna(estimate["cost"]) else round(float(estimate["cost"]), 3),
            "carbon_kgco2e_per_kg": None if pd.isna(estimate["carbon"]) else round(float(estimate["carbon"]), 3),
        },
        "predictions": predictions[["label", "prediction", "unit", "trust"]].to_dict("records"),
    }
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": "Write concise, human, industrial material-screening interpretation for a non-expert buyer and a material scientist. Use plain text only, no Markdown, no bold markers, no bullet symbols. Explain matrix/reinforcement/additive in plain language when useful. Be honest that the recommendation is ML-prioritized and rule-evidence-supported, and that ML is baseline and needs more data. Do not overclaim.",
            },
            {"role": "user", "content": str(prompt)},
        ],
        temperature=0.4,
        max_tokens=220,
    )
    return response.choices[0].message.content or ""


def load_openai_key() -> str:
    try:
        secret_value = st.secrets.get("OPENAI_API_KEY", "")
        if secret_value:
            return str(secret_value).strip()
    except Exception:
        pass

    if not OPENAI_KEY_FILE.exists():
        return ""
    return OPENAI_KEY_FILE.read_text(encoding="utf-8").strip()


def representative_feature_row(candidate: pd.Series, bundles: dict[str, dict[str, object]]) -> pd.Series | None:
    fid = candidate["formulation_id"]
    for prop in ["tensile_strength", "water_absorption", "flexural_strength", "impact_strength", "hardness", "storage_modulus"]:
        bundle = bundles.get(prop)
        if not bundle:
            continue
        df = bundle["df"]
        match = df[df["formulation_id"] == fid]
        if not match.empty:
            return match.iloc[0]
    return None


def estimate_cost_carbon(candidate: pd.Series, bundles: dict[str, dict[str, object]], cost: pd.DataFrame, carbon: pd.DataFrame) -> dict[str, object]:
    row = representative_feature_row(candidate, bundles)
    if row is None:
        return {"cost": np.nan, "carbon": np.nan, "coverage": "No ML feature row for composition estimate"}

    cost_map = cost.set_index("material_id")["cost_usd_per_kg"].to_dict()
    carbon_map = carbon.set_index("material_id")["carbon_kgco2e_per_kg"].to_dict()
    components: list[tuple[str, float]] = []
    for role in ["matrix", "reinforcement", "additive", "coating", "plasticizer"]:
        components.extend(component_values(row, role))

    if not components:
        return {"cost": np.nan, "carbon": np.nan, "coverage": "Composition percentages unavailable"}

    # Molded pulp/lignin papers state lignin content as an addition level; for
    # prototype costing, use wood pulp as the remaining formulation balance.
    component_ids = {mid for mid, _ in components}
    if clean(row.get("source_paper_id")) == "P04" and "MAT010" not in component_ids:
        explicit_total = sum(value for _, value in components)
        if explicit_total < 100 and "MAT010" in clean(row.get("matrix_material_id")):
            components.append(("MAT010", 100 - explicit_total))

    total_pct = sum(value for _, value in components)
    cost_value = sum((pct / 100) * float(cost_map.get(mid, 0)) for mid, pct in components)
    carbon_value = sum((pct / 100) * float(carbon_map.get(mid, 0)) for mid, pct in components)
    coverage = f"{len(components)} mapped components; {total_pct:g}% explicit composition"
    return {"cost": cost_value, "carbon": carbon_value, "coverage": coverage}


def radar_values(predictions: pd.DataFrame, cost_value: float, carbon_value: float) -> pd.DataFrame:
    items = []
    for prop, spec in MODEL_SPECS.items():
        pred = predictions.loc[predictions["property"] == prop, "prediction"]
        if pred.empty or pd.isna(pred.iloc[0]):
            value = 0.0
        else:
            low, high = spec["range"]
            raw = (float(pred.iloc[0]) - low) / (high - low) if high != low else 0
            raw = max(0, min(1, raw))
            value = 1 - raw if spec.get("lower_is_better") else raw
        label = spec["label"]
        if prop == "water_absorption":
            label = "Water resistance"
        items.append({"metric": label, "score": value * 100})

    cost_score = 0 if pd.isna(cost_value) else max(0, min(100, (1 - cost_value / 20) * 100))
    carbon_score = 0 if pd.isna(carbon_value) else max(0, min(100, (1 - carbon_value / 12) * 100))
    items.extend([{"metric": "Low cost", "score": cost_score}, {"metric": "Low carbon", "score": carbon_score}])
    return pd.DataFrame(items)


def radar_chart(radar_df: pd.DataFrame) -> go.Figure:
    theta = radar_df["metric"].tolist()
    r = radar_df["score"].tolist()
    theta.append(theta[0])
    r.append(r[0])
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=r, theta=theta, fill="toself", name="Candidate profile", line_color="#256d85"))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=False,
        margin=dict(l=24, r=24, t=24, b=24),
        height=430,
    )
    return fig


def property_bar_chart(predictions: pd.DataFrame) -> go.Figure:
    df = predictions.dropna(subset=["prediction"]).copy()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df["label"], y=df["prediction"], marker_color="#31556a", text=df["unit"], textposition="outside"))
    fig.update_layout(height=360, margin=dict(l=20, r=20, t=30, b=80), yaxis_title="Predicted value")
    return fig


def cost_carbon_chart(cost_value: float, carbon_value: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=["Estimated cost ($/kg)", "Estimated carbon (kgCO2e/kg)"],
            y=[0 if pd.isna(cost_value) else cost_value, 0 if pd.isna(carbon_value) else carbon_value],
            marker_color=["#0e7c66", "#7a5c00"],
        )
    )
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=30, b=60))
    return fig


def score_breakdown_chart(candidate: pd.Series) -> go.Figure:
    labels = ["ML priority", "Rule evidence", "Cost/carbon"]
    values = [
        float(candidate.get("ml_score", 0)),
        float(candidate.get("rule_support_score", 0)),
        float(candidate.get("cost_carbon_score", 0)),
    ]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=values, marker_color=["#256d85", "#0e7c66", "#7a5c00"], text=[f"{v:.0f}" for v in values], textposition="outside"))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=20, b=60), yaxis=dict(range=[0, 110], title="Score / 100"))
    return fig


def candidate_scatter_chart(candidates: pd.DataFrame) -> go.Figure:
    df = candidates.head(8).copy()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["estimated_cost_usd_kg"],
            y=df["estimated_carbon_kgco2e_kg"],
            mode="markers+text",
            text=df["formulation_code"],
            textposition="top center",
            marker=dict(
                size=np.maximum(10, df["final_score"].fillna(0) / 3),
                color=df["ml_score"],
                colorscale="Teal",
                showscale=True,
                colorbar=dict(title="ML score"),
                line=dict(width=1, color="#203241"),
            ),
        )
    )
    fig.update_layout(
        height=340,
        margin=dict(l=20, r=20, t=20, b=50),
        xaxis_title="Estimated cost ($/kg)",
        yaxis_title="Estimated carbon (kgCO2e/kg)",
    )
    return fig


def priority_contribution_chart(contributions: list[dict[str, object]]) -> go.Figure:
    df = pd.DataFrame(contributions)
    fig = go.Figure()
    if df.empty:
        fig.update_layout(height=300, annotations=[dict(text="No ML-linked priority contributions available", showarrow=False)])
        return fig
    df = df.sort_values("weighted_points", ascending=True)
    fig.add_trace(
        go.Bar(
            x=df["weighted_points"],
            y=df["priority"],
            orientation="h",
            marker_color="#31556a",
            text=df["score"].map(lambda value: f"{value:.0f}/100"),
            textposition="outside",
        )
    )
    fig.update_layout(height=320, margin=dict(l=20, r=30, t=20, b=40), xaxis_title="Weighted ML contribution")
    return fig


def requirement_response_summary(candidates: pd.DataFrame, contributions: list[dict[str, object]]) -> str:
    if candidates.empty:
        return "No candidate ranking available for the parsed requirement."
    top = candidates.iloc[0]
    if len(candidates) > 1:
        second = candidates.iloc[1]
        gap = float(top["final_score"]) - float(second["final_score"])
        gap_text = f"The nearest alternative is {clean(second.get('formulation_code'))}, about {gap:.1f} score points behind."
    else:
        gap_text = "No close alternative was available in the current extracted dataset."

    if contributions:
        strongest = max(contributions, key=lambda item: float(item.get("weighted_points", 0)))
        priority_text = f"The strongest active ML driver is {strongest['priority']}."
    else:
        priority_text = "Some selected priorities are not yet connected to a trained ML target, so they rely more on evidence and cost/carbon screening."

    return (
        f"The parsed requirement weights drive the ML score and can reorder the Top candidates table. "
        f"The current winner remains {clean(top.get('formulation_code'))} because it still has the highest combined ML-led score. "
        f"{priority_text} {gap_text}"
    )


def tradeoff_text(candidate: pd.Series, estimate: dict[str, object]) -> str:
    text = " ".join(clean(candidate.get(c)) for c in ["material_system", "matrix_material", "reinforcement_material", "additive_material"]).lower()
    parts = []
    if contains_any(text, ["pla", "phb", "phbv"]):
        parts.append("biopolymer matrix supports sustainability positioning")
    if contains_any(text, ["palf", "coir", "sisal", "wood", "cellulose", "hemp"]):
        parts.append("natural fibers add bio-based content but moisture behavior needs testing")
    if "lignin" in text:
        parts.append("lignin may improve stiffness and water stability at suitable loading")
    if contains_any(text, ["epoxy", "polyester resin", "pet", "hdpe"]):
        parts.append("stronger industrial baseline, but sustainability profile depends on resin choice")
    if not pd.isna(estimate["cost"]):
        parts.append("cost/carbon use static prototype factors, not live supplier or certified LCA data")
    return "; ".join(parts) if parts else "Limited extracted evidence for trade-off explanation."


def tests_for_priorities(weights: dict[str, int]) -> str:
    tests = []
    if weights.get("Tensile strength", 0) > 0:
        tests.append("ASTM D638 tensile")
    if weights.get("Flexural strength", 0) > 0 or weights.get("Stiffness", 0) > 0:
        tests.append("ASTM D790 flexural / DMA")
    if weights.get("Impact resistance", 0) > 0:
        tests.append("ASTM D256 impact")
    if weights.get("Water resistance", 0) > 0 or weights.get("Water absorption resistance", 0) > 0:
        tests.append("water absorption and wetting/contact-angle test")
    if weights.get("Hardness", 0) > 0 or weights.get("Surface hardness", 0) > 0:
        tests.append("Shore D hardness")
    if weights.get("Thermal stability", 0) > 0:
        tests.append("TGA/DSC thermal screen")
    return ", ".join(dict.fromkeys(tests or ["basic coupon testing", "water uptake screen", "application-specific validation"]))


def parse_material_brief(brief: str) -> dict[str, object]:
    text = brief.lower().strip()
    if not text:
        return {"valid": False, "message": "Enter a short material or product requirement to run the simulator."}

    allowed_terms = [
        "package",
        "packaging",
        "container",
        "tray",
        "bottle",
        "film",
        "pouch",
        "box",
        "molded",
        "pulp",
        "panel",
        "board",
        "composite",
        "coating",
        "barrier",
        "material",
        "polymer",
        "fiber",
        "plastic",
        "automotive",
        "construction",
        "insulation",
        "acoustic",
        "furniture",
        "protective",
        "gear",
        "water",
        "moisture",
        "strength",
        "stiff",
        "impact",
        "carbon",
        "cost",
        "biodegradable",
        "bio",
    ]
    if not contains_any(text, allowed_terms):
        return {
            "valid": False,
            "message": "This input is only for material/product requirements. Please describe what you want to make, for example: 'a water-resistant food tray with low carbon'.",
        }

    application = "Packaging"
    subcategory = "Food tray"
    reason = "Defaulted to packaging because the brief describes a material/product screening need."

    if contains_any(text, ["coating", "barrier", "repellent", "surface layer", "paper coating"]):
        application = "Coating / barrier layer"
        if contains_any(text, ["water repellent", "repellent"]):
            subcategory = "Water-repellent coating"
        elif "food" in text:
            subcategory = "Food-contact barrier concept"
        elif "paper" in text:
            subcategory = "Paper coating"
        elif contains_any(text, ["biopolymer", "bio polymer", "pla"]):
            subcategory = "Biopolymer coating"
        elif contains_any(text, ["surface", "protection"]):
            subcategory = "Surface protection layer"
        else:
            subcategory = "Moisture barrier coating"
        reason = "Detected coating/barrier language."
    elif contains_any(text, ["automotive", "load-bearing", "load bearing", "structural", "protective gear", "industrial composite"]):
        application = "Structural composite"
        if "automotive" in text:
            subcategory = "Automotive part"
        elif contains_any(text, ["load-bearing", "load bearing"]):
            subcategory = "Lightweight load-bearing component"
        elif "construction" in text:
            subcategory = "Construction component"
        elif "protective" in text:
            subcategory = "Protective gear"
        else:
            subcategory = "General industrial composite"
        reason = "Detected structural composite language."
    elif contains_any(text, ["panel", "board", "furniture", "acoustic", "insulation"]):
        application = "Panel / board"
        if "furniture" in text:
            subcategory = "Furniture board"
        elif "construction" in text:
            subcategory = "Construction board"
        elif "acoustic" in text:
            subcategory = "Acoustic panel"
        elif "insulation" in text:
            subcategory = "Insulation board"
        elif "lightweight" in text:
            subcategory = "Lightweight board"
        else:
            subcategory = "Interior panel"
        reason = "Detected panel/board language."
    elif contains_any(text, ["bottle", "rigid container", "rigid"]):
        subcategory = "Rigid container / bottle"
        reason = "Detected rigid packaging language."
    elif contains_any(text, ["film", "pouch", "flexible"]):
        subcategory = "Flexible film / pouch"
        reason = "Detected flexible packaging language."
    elif contains_any(text, ["paperboard", "box"]):
        subcategory = "Paperboard box"
        reason = "Detected box/paperboard packaging language."
    elif contains_any(text, ["molded pulp", "pulp container"]):
        subcategory = "Molded pulp container"
        reason = "Detected molded-pulp packaging language."
    elif contains_any(text, ["protective packaging", "cushion"]):
        subcategory = "Protective packaging"
        reason = "Detected protective packaging language."
    elif contains_any(text, ["food", "tray"]):
        subcategory = "Food tray"
        reason = "Detected food tray language."

    weights = {parameter: (2 if parameter in {"Cost", "Carbon footprint"} else 3) for parameter in APPLICATIONS[application][subcategory]}
    requirements: list[str] = []

    def boost(names: list[str], value: int, label: str) -> None:
        changed = False
        for name in names:
            if name in weights:
                weights[name] = max(weights[name], value)
                changed = True
        if changed:
            requirements.append(label)

    if contains_any(text, ["water", "moisture", "wet", "waterproof", "barrier"]):
        boost(["Water resistance", "Water absorption resistance", "Moisture barrier", "Wetting time", "Contact angle"], 5, "water/moisture resistance")
    if contains_any(text, ["strong", "strength", "tensile", "load", "load-bearing", "load bearing"]):
        boost(["Tensile strength", "Flexural strength", "Compressive strength"], 5, "strength")
    if contains_any(text, ["stiff", "rigid", "stiffness"]):
        boost(["Stiffness", "Flexural strength"], 5, "stiffness/rigidity")
    if contains_any(text, ["impact", "drop", "shock", "protective", "tough"]):
        boost(["Impact resistance"], 5, "impact resistance")
    if contains_any(text, ["biodegradable", "compost", "compostable", "bio-degradable"]):
        boost(["Biodegradation"], 5, "biodegradation")
    if contains_any(text, ["cheap", "low cost", "cost", "affordable", "price"]):
        boost(["Cost"], 5, "cost")
    if contains_any(text, ["carbon", "co2", "low emission", "sustainable", "eco"]):
        boost(["Carbon footprint", "Bio-based content"], 5, "carbon/sustainability")
    if contains_any(text, ["lightweight", "low weight", "light"]):
        boost(["Low weight"], 5, "low weight")
    if contains_any(text, ["heat", "thermal", "temperature"]):
        boost(["Thermal stability"], 5, "thermal stability")
    if contains_any(text, ["hard", "scratch", "abrasion"]):
        boost(["Hardness", "Surface hardness", "Surface stability"], 5, "surface hardness")
    if contains_any(text, ["flexible", "flexibility", "bend"]):
        boost(["Flexibility"], 5, "flexibility")

    return {
        "valid": True,
        "application": application,
        "subcategory": subcategory,
        "weights": weights,
        "requirements": requirements or ["balanced baseline priorities"],
        "reason": reason,
        "mentions_cost": contains_any(text, ["cheap", "low cost", "cost", "affordable", "price", "budget"]),
        "mentions_carbon": contains_any(text, ["carbon", "co2", "low emission", "sustainable", "eco", "footprint"]),
        "mentions_water": contains_any(text, ["water", "moisture", "wet", "waterproof", "barrier"]),
        "mentions_strength": contains_any(text, ["strong", "strength", "tensile", "load", "load-bearing", "load bearing", "stiff", "rigid"]),
    }


def render_brief_input() -> tuple[dict[str, object], bool]:
    st.markdown('<div class="section-label">Natural requirement brief</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="brief-panel">
            <h3>Material brief</h3>
            <p>Type what you are trying to make. Missing details use sensible default values, so a short sentence is enough to run the simulator.</p>
            <div class="hint-row">
                <span class="hint-chip">water-resistant food tray</span>
                <span class="hint-chip">low-carbon rigid container</span>
                <span class="hint-chip">stiff furniture board</span>
                <span class="hint-chip">moisture barrier paper coating</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    brief = st.text_area(
        "Material brief",
        placeholder="Example: I want to make a biodegradable food tray with strong water resistance, good stiffness, low cost, and low carbon footprint.",
        height=150,
        label_visibility="visible",
    )
    parsed = parse_material_brief(brief)

    if parsed.get("valid"):
        assumed = []
        if not parsed.get("mentions_cost"):
            assumed.append("cost = normal")
        if not parsed.get("mentions_carbon"):
            assumed.append("carbon = normal")
        if not parsed.get("mentions_water"):
            assumed.append("water/moisture = normal")
        if not parsed.get("mentions_strength"):
            assumed.append("strength/stiffness = normal")
        parsed["default_assumptions"] = assumed
        if assumed:
            st.caption(f"Missing details will use defaults: {', '.join(assumed)}.")

    run = st.button("Generate ML material recommendation", type="primary", use_container_width=True)
    return parsed, run


def render_guided_input() -> tuple[str, str, dict[str, int], bool]:
    st.markdown('<div class="section-label">Guided setup</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([0.45, 0.55])
    with c1:
        application = st.selectbox("Application", list(APPLICATIONS.keys()), index=0)
    with c2:
        subcategory = st.selectbox("Product type", list(APPLICATIONS[application].keys()), index=0)

    st.markdown('<div class="section-label">Performance priorities</div>', unsafe_allow_html=True)
    weights: dict[str, int] = {}
    cols = st.columns(4)
    for idx, parameter in enumerate(APPLICATIONS[application][subcategory]):
        with cols[idx % 4]:
            default = 3 if parameter not in {"Cost", "Carbon footprint"} else 2
            weights[parameter] = st.slider(parameter, 0, 5, default, key=f"{application}_{subcategory}_{parameter}")

    run = st.button("Run guided material simulation", type="primary", use_container_width=True)
    return application, subcategory, weights, run


def material_options(materials: pd.DataFrame) -> list[str]:
    options = []
    for _, row in materials.sort_values("material_name").iterrows():
        options.append(f"{row['material_name']} ({row['material_id']})")
    return options


def material_option_map(materials: pd.DataFrame) -> dict[str, str]:
    return {material_id_from_option(option): option for option in material_options(materials)}


def material_id_from_option(option: str) -> str:
    match = re.search(r"\((MAT\d+)\)$", option)
    return match.group(1) if match else ""


def render_experiment_input(materials: pd.DataFrame) -> tuple[str, str, dict[str, int], list[dict[str, object]], str, bool]:
    st.markdown('<div class="section-label">Experiment mode</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="brief-panel">
            <h3>Build a custom formulation</h3>
            <p>Select materials from the current BioForge library, assign roles and wt%, then generate an ML-estimated screening report. This mode is for prototype formulation exploration, not direct paper evidence.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([0.45, 0.55])
    with c1:
        application = st.selectbox("Target application", list(APPLICATIONS.keys()), index=0, key="experiment_application")
    with c2:
        subcategory = st.selectbox("Target product type", list(APPLICATIONS[application].keys()), index=0, key="experiment_subcategory")

    weights = {parameter: (2 if parameter in {"Cost", "Carbon footprint"} else 3) for parameter in APPLICATIONS[application][subcategory]}
    for field in ["Water resistance", "Water absorption resistance", "Stiffness", "Flexural strength", "Tensile strength"]:
        if field in weights:
            weights[field] = max(weights[field], 4)

    options = material_options(materials)
    option_by_id = material_option_map(materials)
    default_matrix = material_id_from_option(next((opt for opt in options if "wood pulp" in opt.lower()), options[0]))
    default_additive = material_id_from_option(next((opt for opt in options if "alkaline lignin" in opt.lower()), options[0]))
    role_choices = ["matrix", "reinforcement", "additive", "coating", "plasticizer"]
    processing_choices = [
        "slurry mixing, dehydration, and hot pressing",
        "dual-screw extrusion and compression molding",
        "compression molding",
        "hot pressing",
        "hand lay-up",
        "solvent impregnation",
        "two-roll milling",
    ]

    if "experiment_components" not in st.session_state:
        st.session_state.experiment_components = [
            {"role": "matrix", "material_id": default_matrix, "wt_percent": 80.0},
            {"role": "additive", "material_id": default_additive, "wt_percent": 20.0},
        ]

    st.markdown("### Formulation workbench")
    st.caption("Add only the components you need. The live preview and checks update before the report runs.")
    components: list[dict[str, object]] = []
    st.markdown('<div class="workbench-shell">', unsafe_allow_html=True)
    for idx, component in enumerate(st.session_state.experiment_components):
        cols = st.columns([0.19, 0.49, 0.16, 0.08, 0.08])
        with cols[0]:
            role = st.selectbox("Role", role_choices, index=role_choices.index(component.get("role", "matrix")), key=f"exp_role_{idx}")
        with cols[1]:
            selected_option = option_by_id.get(clean(component.get("material_id")), options[0])
            material = st.selectbox("Material", options, index=options.index(selected_option), key=f"exp_material_{idx}")
        with cols[2]:
            wt = st.number_input("wt%", min_value=0.0, max_value=100.0, value=float(component.get("wt_percent", 0.0)), step=2.5, key=f"exp_wt_{idx}")
        with cols[3]:
            duplicate = st.button("Copy", key=f"exp_copy_{idx}", use_container_width=True)
        with cols[4]:
            remove = st.button("Remove", key=f"exp_remove_{idx}", use_container_width=True)
        updated = {"role": role, "material_id": material_id_from_option(material), "wt_percent": float(wt)}
        st.session_state.experiment_components[idx] = updated
        if duplicate:
            st.session_state.experiment_components.insert(idx + 1, updated.copy())
            st.rerun()
        if remove and len(st.session_state.experiment_components) > 1:
            st.session_state.experiment_components.pop(idx)
            st.rerun()
        if wt > 0:
            components.append(updated)

    add_cols = st.columns([0.25, 0.25, 0.5])
    with add_cols[0]:
        if st.button("Add component", type="secondary", use_container_width=True):
            st.session_state.experiment_components.append({"role": "reinforcement", "material_id": material_id_from_option(options[0]), "wt_percent": 0.0})
            st.rerun()
    with add_cols[1]:
        if st.button("Reset formula", use_container_width=True):
            st.session_state.experiment_components = [
                {"role": "matrix", "material_id": default_matrix, "wt_percent": 80.0},
                {"role": "additive", "material_id": default_additive, "wt_percent": 20.0},
            ]
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    processing = st.selectbox("Processing route", processing_choices, index=0, key="experiment_processing")
    total_wt = sum(float(item["wt_percent"]) for item in components)
    preview_items = experiment_recipe_items(components, materials)
    preview = " + ".join(f"{item['wt_percent']} wt% {item['material']}" for item in preview_items) or "No positive wt% components yet"
    ready_checks = [
        ("Total composition", f"{total_wt:g} wt%", math.isclose(total_wt, 100.0, abs_tol=0.5)),
        ("Matrix present", "yes" if any(item["role"] == "matrix" for item in components) else "missing", any(item["role"] == "matrix" for item in components)),
        ("At least two components", str(len(components)), len(components) >= 2),
        ("Processing route", processing_shortcut(processing), bool(processing)),
    ]

    preview_col, chart_col = st.columns([0.56, 0.44])
    with preview_col:
        st.markdown(
            f"""
            <div class="formula-strip">
                <div class="formula-title">Live formula preview</div>
                <div class="formula-line">{html.escape(preview)}</div>
                <div class="formula-process">Processing: {html.escape(processing_shortcut(processing))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown('<div class="readiness-list">', unsafe_allow_html=True)
        for label, value, ok in ready_checks:
            cls = "check-row" if ok else "check-row warn"
            st.markdown(f'<div class="{cls}"><span>{label}</span><strong>{value}</strong></div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with chart_col:
        st.plotly_chart(composition_donut_chart(preview_items), use_container_width=True)

    run = st.button("Generate experiment report", type="primary", use_container_width=True)
    return application, subcategory, weights, components, processing, run


def synthetic_feature_row(
    components: list[dict[str, object]],
    processing: str,
    application: str,
    subcategory: str,
    materials: pd.DataFrame,
) -> pd.Series:
    material_table = materials.set_index("material_id")
    row: dict[str, object] = {
        "formulation_id": "EXP001",
        "source_paper_id": "EXPERIMENT",
        "source_paper_title": "User-defined experiment mode formulation",
        "application_domain": DOMAIN_HINTS.get(application, {"unknown"}).__iter__().__next__() if DOMAIN_HINTS.get(application) else "unknown",
        "material_system": "",
        "formulation_code": "CUSTOM-EXP",
        "processing_method": processing,
        "confidence_level": "Low",
        "notes": "Synthetic experiment-mode formulation; predictions are model estimates without direct paper validation.",
    }
    for role in ["matrix", "reinforcement", "additive", "coating", "plasticizer"]:
        role_components = [item for item in components if item["role"] == role]
        names = []
        ids = []
        weights = []
        for item in role_components:
            mid = clean(item["material_id"])
            if not mid or mid not in material_table.index:
                continue
            ids.append(mid)
            names.append(clean(material_table.loc[mid, "material_name"]))
            weights.append(float(item["wt_percent"]))
        row[f"{role}_material"] = "; ".join(names)
        row[f"{role}_material_id"] = "; ".join(ids)
        row[f"{role}_wt_percent"] = "; ".join(f"{value:g}" for value in weights)

    all_names = []
    for item in components:
        mid = clean(item["material_id"])
        if mid in material_table.index:
            all_names.append(clean(material_table.loc[mid, "material_name"]))
    row["material_system"] = "-".join(name.split()[0].replace("/", "_") for name in all_names) or "custom formulation"
    text = " ".join(all_names).lower()

    numeric_defaults = {
        "coating_concentration_numeric": np.nan,
        "processing_temperature_c": np.nan,
        "pressure_mpa": np.nan,
        "processing_time_min": np.nan,
        "screw_speed_rpm": np.nan,
        "feeding_rate_numeric": np.nan,
        "has_fiber": int(any(item["role"] == "reinforcement" for item in components)),
        "has_lignin": int("lignin" in text),
        "has_coating": int(any(item["role"] == "coating" for item in components)),
        "has_plasticizer": int(any(item["role"] == "plasticizer" for item in components)),
        "has_biopolymer_matrix": int(contains_any(text, ["pla", "phb", "phbv", "pha", "starch", "wood pulp", "cellulose"])),
        "has_pet_hdpe": int(contains_any(text, ["pet", "hdpe"])),
        "has_epoxy": int("epoxy" in text),
        "has_polyester_resin": int("polyester resin" in text),
        "has_cellulose": int("cellulose" in text or "wood pulp" in text),
        "has_wood_fiber": int(contains_any(text, ["wood fiber", "wood pulp", "thermomechanical pulp"])),
        "num_material_components": len(components),
    }
    row.update(numeric_defaults)
    row["coating_concentration"] = ""
    row["feeding_rate"] = ""

    role_totals = {role: sum(float(item["wt_percent"]) for item in components if item["role"] == role) for role in ["matrix", "reinforcement", "additive", "coating", "plasticizer"]}
    matrix_total = role_totals["matrix"]
    row["fiber_to_matrix_ratio"] = role_totals["reinforcement"] / matrix_total if matrix_total else np.nan
    row["additive_to_matrix_ratio"] = role_totals["additive"] / matrix_total if matrix_total else np.nan

    specific_cols = {
        "sisal_wt_percent": ["sisal"],
        "sorghum_bicolor_wt_percent": ["sorghum"],
        "coconut_coir_wt_percent": ["coconut coir"],
        "PALF_wt_percent": ["palf", "pineapple leaf"],
        "coir_wt_percent": ["coir"],
        "wood_fiber_wt_percent": ["wood fiber", "thermomechanical pulp", "wood pulp"],
        "hemp_fiber_wt_percent": ["hemp"],
        "cellulose_fiber_wt_percent": ["cellulose"],
        "lignin_wt_percent": ["lignin"],
        "PLA_wt_percent": ["pla"],
        "PHB_wt_percent": ["phb"],
        "PHBV_wt_percent": ["phbv"],
        "epoxy_wt_percent": ["epoxy"],
        "polyester_resin_wt_percent": ["polyester resin"],
        "PET_HDPE_wt_percent": ["pet", "hdpe"],
    }
    for col, terms in specific_cols.items():
        total = 0.0
        for item in components:
            mid = clean(item["material_id"])
            name = clean(material_table.loc[mid, "material_name"]).lower() if mid in material_table.index else ""
            if contains_any(name, terms):
                total += float(item["wt_percent"])
        row[col] = total

    row["total_natural_fiber_wt_percent"] = sum(
        row[col]
        for col in ["sisal_wt_percent", "sorghum_bicolor_wt_percent", "coconut_coir_wt_percent", "PALF_wt_percent", "coir_wt_percent", "wood_fiber_wt_percent", "hemp_fiber_wt_percent"]
    )
    row["total_cellulose_based_wt_percent"] = row["wood_fiber_wt_percent"] + row["cellulose_fiber_wt_percent"]
    row["total_lignocellulosic_wt_percent"] = row["total_natural_fiber_wt_percent"] + row["lignin_wt_percent"]
    row["total_biopolymer_matrix_wt_percent"] = row["PLA_wt_percent"] + row["PHB_wt_percent"] + row["PHBV_wt_percent"]
    return pd.Series(row)


def predict_experiment(feature_row: pd.Series, bundles: dict[str, dict[str, object]]) -> pd.DataFrame:
    rows = []
    for prop, spec in MODEL_SPECS.items():
        bundle = bundles.get(prop)
        if not bundle:
            continue
        X = pd.DataFrame([feature_row.to_dict()])
        for col in bundle["X_columns"]:
            if col not in X.columns:
                X[col] = np.nan
        X = X[bundle["X_columns"]].copy()
        numeric_cols = set(bundle.get("numeric_columns", []))
        for col in X.columns:
            if col in numeric_cols:
                X[col] = pd.to_numeric(X[col], errors="coerce")
            else:
                X[col] = X[col].astype("object").where(X[col].notna(), "")
        pred = float(bundle["model"].predict(X)[0])
        rows.append(
            {
                "property": prop,
                "label": spec["label"],
                "prediction": pred,
                "unit": spec["unit"],
                "trust": "Experimental custom estimate",
                "model_source": bundle["source"],
            }
        )
    return pd.DataFrame(rows)


def estimate_experiment_cost_carbon(components: list[dict[str, object]], cost: pd.DataFrame, carbon: pd.DataFrame) -> dict[str, object]:
    cost_map = cost.set_index("material_id")["cost_usd_per_kg"].to_dict()
    carbon_map = carbon.set_index("material_id")["carbon_kgco2e_per_kg"].to_dict()
    total = sum(float(item["wt_percent"]) for item in components)
    if total <= 0:
        return {"cost": np.nan, "carbon": np.nan, "coverage": "No positive composition entered"}
    cost_value = sum((float(item["wt_percent"]) / 100) * float(cost_map.get(clean(item["material_id"]), 0)) for item in components)
    carbon_value = sum((float(item["wt_percent"]) / 100) * float(carbon_map.get(clean(item["material_id"]), 0)) for item in components)
    return {"cost": cost_value, "carbon": carbon_value, "coverage": f"{len(components)} mapped components; {total:g}% user-entered composition"}


def experiment_recipe_items(components: list[dict[str, object]], materials: pd.DataFrame) -> list[dict[str, str]]:
    names = material_lookup(materials)
    return [
        {
            "role": role_label(clean(item["role"])),
            "material": names.get(clean(item["material_id"]), clean(item["material_id"])),
            "material_id": clean(item["material_id"]),
            "wt_percent": f"{float(item['wt_percent']):g}",
        }
        for item in components
    ]


def composition_donut_chart(recipe: list[dict[str, str]]) -> go.Figure:
    fig = go.Figure()
    if not recipe:
        fig.update_layout(height=260, annotations=[dict(text="No composition", showarrow=False)])
        return fig
    fig.add_trace(
        go.Pie(
            labels=[item["material"] for item in recipe],
            values=[float(item["wt_percent"]) for item in recipe],
            hole=0.55,
            marker=dict(colors=["#31556a", "#0e7c66", "#b47b20", "#8b5a70", "#5d6f7f", "#738f3d"]),
            textinfo="percent",
        )
    )
    fig.update_layout(height=280, margin=dict(l=10, r=10, t=15, b=15), showlegend=True)
    return fig


def prediction_value(predictions: pd.DataFrame, prop: str) -> float | None:
    row = predictions[predictions["property"] == prop]
    if row.empty or pd.isna(row.iloc[0]["prediction"]):
        return None
    return float(row.iloc[0]["prediction"])


def experiment_fit_assessment(predictions: pd.DataFrame, estimate: dict[str, object], application: str, subcategory: str) -> dict[str, object]:
    tensile = prediction_value(predictions, "tensile_strength")
    water = prediction_value(predictions, "water_absorption")
    flexural = prediction_value(predictions, "flexural_strength")
    impact = prediction_value(predictions, "impact_strength")
    stiffness = prediction_value(predictions, "storage_modulus")
    cost_value = estimate.get("cost", np.nan)
    carbon_value = estimate.get("carbon", np.nan)

    positive = []
    risks = []
    if tensile is not None and tensile >= 30:
        positive.append("solid baseline tensile-strength estimate")
    elif tensile is not None:
        risks.append("tensile strength may be modest")
    if water is not None and water <= 35:
        positive.append("water absorption estimate is comparatively controlled")
    elif water is not None:
        risks.append("water uptake may need coating or formulation tuning")
    if flexural is not None and flexural >= 25:
        positive.append("useful flexural-strength signal")
    if impact is not None and impact < 0.08:
        risks.append("impact resistance may be limited")
    if stiffness is not None and stiffness >= 1500:
        positive.append("stiffness estimate supports rigid applications")
    if not pd.isna(cost_value) and float(cost_value) <= 3:
        positive.append("low estimated material cost")
    if not pd.isna(carbon_value) and float(carbon_value) <= 2:
        positive.append("low estimated carbon intensity")

    score = 0
    score += 2 if tensile is not None and tensile >= 30 else 0
    score += 2 if water is not None and water <= 35 else 0
    score += 1 if flexural is not None and flexural >= 25 else 0
    score += 1 if stiffness is not None and stiffness >= 1500 else 0
    score += 1 if not pd.isna(cost_value) and float(cost_value) <= 3 else 0
    score += 1 if not pd.isna(carbon_value) and float(carbon_value) <= 2 else 0

    if score >= 6:
        fit = "Likely fit"
        tone = "The model estimates are directionally favorable for this target, assuming lab validation confirms water and mechanical behavior."
    elif score >= 3:
        fit = "Conditional fit"
        tone = "The formulation is promising, but one or more risk areas should be validated before treating it as application-ready."
    else:
        fit = "Not fit yet"
        tone = "The current model estimates suggest this formulation needs redesign before it is a strong match for the target."

    best_use = subcategory
    if application == "Packaging" and water is not None and water > 45:
        best_use = "dry-contact packaging prototype"
    if application == "Structural composite" and (tensile is None or tensile < 35):
        best_use = "non-load-bearing composite concept"

    return {
        "fit": fit,
        "best_use": best_use,
        "summary": tone,
        "positives": positive or ["clear composition and processing route are available for screening"],
        "risks": risks or ["main uncertainty is model confidence from the small 9-paper dataset"],
    }


def fit_matrix(predictions: pd.DataFrame, estimate: dict[str, object]) -> pd.DataFrame:
    tensile = prediction_value(predictions, "tensile_strength") or 0
    water = prediction_value(predictions, "water_absorption") or 100
    flexural = prediction_value(predictions, "flexural_strength") or 0
    impact = prediction_value(predictions, "impact_strength") or 0
    stiffness = prediction_value(predictions, "storage_modulus") or 0

    rows = [
        ("Food tray", water <= 40 and flexural >= 20, "water uptake and flexural screen"),
        ("Rigid container", tensile >= 35 and stiffness >= 1200, "stiffness and tensile screen"),
        ("Flexible pouch", tensile >= 25 and stiffness < 2200, "tensile/flexibility proxy"),
        ("Interior panel", flexural >= 25 and stiffness >= 1200, "flexural and stiffness screen"),
        ("Structural composite", tensile >= 45 and flexural >= 35 and impact >= 0.1, "higher mechanical threshold"),
        ("Barrier coating", water <= 30, "water absorption proxy"),
    ]
    output = []
    for application, ok, basis in rows:
        output.append(
            {
                "application": application,
                "fit_signal": "likely fit" if ok else "not fit yet",
                "basis": basis,
            }
        )
    return pd.DataFrame(output)


def suggested_experiment_variants(recipe: list[dict[str, str]], predictions: pd.DataFrame) -> pd.DataFrame:
    water = prediction_value(predictions, "water_absorption")
    impact = prediction_value(predictions, "impact_strength")
    has_lignin = any("lignin" in item["material"].lower() for item in recipe)
    suggestions = []
    if has_lignin:
        suggestions.append(
            {
                "variant": "Lignin loading sweep",
                "suggestion": "Compare current lignin level against 10, 15, and 20 wt% to find the best water/stiffness balance.",
                "why": "Lignin can help stiffness and water response, but too much may affect brittleness or processability.",
            }
        )
    if water is not None and water > 35:
        suggestions.append(
            {
                "variant": "Barrier improvement",
                "suggestion": "Add a thin PLA or wax-type coating as a separate barrier experiment.",
                "why": "The model indicates water uptake may be a risk for wet packaging conditions.",
            }
        )
    if impact is not None and impact < 0.09:
        suggestions.append(
            {
                "variant": "Toughness improvement",
                "suggestion": "Introduce a natural fiber reinforcement or reduce brittle additive loading.",
                "why": "Impact prediction is modest, so toughness should be checked before protective or drop-sensitive uses.",
            }
        )
    suggestions.append(
        {
            "variant": "Validation baseline",
            "suggestion": "Prepare 3 coupon sets and test tensile, flexural, water absorption, and thickness swelling.",
            "why": "The ML layer is a screening signal; lab data is needed to lock the formulation.",
        }
    )
    return pd.DataFrame(suggestions)


def render_experiment_verdict(assessment: dict[str, object]) -> None:
    positives = "; ".join(assessment.get("positives", [])[:3])
    risks = "; ".join(assessment.get("risks", [])[:3])
    st.markdown(
        f"""
        <div class="verdict-card">
            <div class="verdict-kicker">AI material verdict</div>
            <div class="verdict-main">{html.escape(str(assessment['fit']))}</div>
            <div class="verdict-copy">
                Best fit: {html.escape(str(assessment['best_use']))}. {html.escape(str(assessment['summary']))}<br>
                Strengths: {html.escape(positives)}.<br>
                Watch-outs: {html.escape(risks)}.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_parsed_requirement(parsed: dict[str, object]) -> None:
    weights = parsed.get("weights", {})
    lines = [
        f"application: {parsed.get('application')}",
        f"product_type: {parsed.get('subcategory')}",
        f"requirements: {', '.join(parsed.get('requirements', []))}",
        "priority_weights:",
    ]
    if isinstance(weights, dict):
        for key, value in weights.items():
            lines.append(f"  {key}: {value}")
    lines.append(f"routing_note: {parsed.get('reason')}")
    st.markdown(
        f"""
        <div class="parsed-box">
            <div class="formula-title">Parsed requirement format</div>
            <code>{html.escape(chr(10).join(lines))}</code>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.markdown(
        """
        <div class="hero">
            <span class="status-pill">Prototype</span>
            <span class="warning-pill">Baseline ML · needs more formulation data</span>
            <h1>BIO Material Simulation V0.1</h1>
            <p>Natural-language material screening dashboard combining baseline ML models, research evidence, and static cost/carbon estimates.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def parse_material_brief_enhanced(brief: str) -> dict[str, object]:
    parsed = parse_material_brief(brief)
    if not parsed.get("valid"):
        return parsed

    text = brief.lower()
    constraints: dict[str, float] = {}
    cost_match = re.search(r"(?:max(?:imum)?|under|below|less than|<=?)\s*\$?\s*(\d+(?:\.\d+)?)\s*(?:/kg|per kg|usd|dollars?)?", text)
    carbon_match = re.search(
        r"(?:max(?:imum)?|under|below|less than|<=?)\s*(\d+(?:\.\d+)?)\s*(?:kg\s*co2e|kgco2e|co2e|carbon)",
        text,
    )
    if cost_match and contains_any(text, ["cost", "$", "usd", "price", "dollar"]):
        constraints["max_cost"] = float(cost_match.group(1))
    if carbon_match:
        constraints["max_carbon"] = float(carbon_match.group(1))
    parsed["constraints"] = constraints
    return parsed


def show_brief_input() -> tuple[dict[str, object] | None, bool]:
    st.markdown("### Define your material need")
    brief = st.text_area(
        "Describe what you are trying to make",
        height=120,
        placeholder="Example: stiff, water-resistant food tray with low cost and low carbon.",
        key="brief_lab_text",
    )
    if not brief:
        return None, False

    parsed = parse_material_brief_enhanced(brief)
    if not parsed.get("valid"):
        st.error(str(parsed.get("message", "Unrecognised requirement.")))
        return None, False

    constraints = parsed.get("constraints", {}) if isinstance(parsed.get("constraints"), dict) else {}
    with st.expander("Review detected priorities and constraints", expanded=True):
        c1, c2 = st.columns(2)
        app_keys = list(APPLICATIONS.keys())
        with c1:
            application = st.selectbox(
                "Application",
                app_keys,
                index=app_keys.index(str(parsed["application"])),
                key="brief_lab_application",
            )
        subcategories = list(APPLICATIONS[application].keys())
        parsed_subcategory = str(parsed.get("subcategory"))
        with c2:
            subcategory = st.selectbox(
                "Product type",
                subcategories,
                index=subcategories.index(parsed_subcategory) if parsed_subcategory in subcategories else 0,
                key="brief_lab_subcategory",
            )

        st.caption("Adjust priority sliders: 0 = ignore, 5 = critical.")
        override = st.session_state.pop("brief_weight_override", None) if "brief_weight_override" in st.session_state else None
        weights: dict[str, int] = {}
        cols = st.columns(4)
        for idx, priority in enumerate(APPLICATIONS[application][subcategory]):
            default_weight = int((override or parsed["weights"]).get(priority, 3))
            with cols[idx % 4]:
                weights[priority] = st.slider(
                    priority,
                    0,
                    5,
                    max(0, min(5, default_weight)),
                    key=f"brief_lab_{application}_{subcategory}_{priority}",
                )

        c3, c4 = st.columns(2)
        with c3:
            max_cost = st.number_input(
                "Max cost ($/kg)",
                min_value=0.0,
                value=float(constraints.get("max_cost", 10.0)),
                step=0.5,
                key="brief_lab_max_cost",
            )
        with c4:
            max_carbon = st.number_input(
                "Max carbon (kgCO2e/kg)",
                min_value=0.0,
                value=float(constraints.get("max_carbon", 5.0)),
                step=0.5,
                key="brief_lab_max_carbon",
            )

        st.caption(f"Detected needs: {', '.join(parsed.get('requirements', []))}")

    confirmed = {
        "application": application,
        "subcategory": subcategory,
        "weights": weights,
        "max_cost": max_cost,
        "max_carbon": max_carbon,
        "detected": parsed.get("requirements", []),
    }
    run = st.button("Generate ML recommendations", type="primary", use_container_width=True)
    return confirmed, run


def refine_buttons(current_weights: dict[str, int]) -> dict[str, int] | None:
    st.markdown("**Refine your requirement:**")
    cols = st.columns(4)
    with cols[0]:
        if st.button("Cheaper", use_container_width=True):
            new = current_weights.copy()
            new["Cost"] = min(5, new.get("Cost", 2) + 2)
            return new
    with cols[1]:
        if st.button("More bio-based", use_container_width=True):
            new = current_weights.copy()
            new["Bio-based content"] = 5
            new["Carbon footprint"] = min(5, new.get("Carbon footprint", 2) + 2)
            return new
    with cols[2]:
        if st.button("Stronger", use_container_width=True):
            new = current_weights.copy()
            for key in ["Tensile strength", "Flexural strength", "Stiffness"]:
                if key in new:
                    new[key] = min(5, new[key] + 2)
            return new
    with cols[3]:
        if st.button("Water resistant", use_container_width=True):
            new = current_weights.copy()
            for key in ["Water resistance", "Water absorption resistance", "Moisture barrier"]:
                if key in new:
                    new[key] = min(5, new[key] + 2)
            return new
    return None


def candidate_record(
    candidate: pd.Series,
    predictions: pd.DataFrame,
    estimate: dict[str, object],
    source: str = "Brief Lab",
) -> dict[str, object]:
    record = candidate.to_dict()
    record["predictions"] = predictions.copy()
    record["cost"] = estimate.get("cost", np.nan)
    record["carbon"] = estimate.get("carbon", np.nan)
    record["estimated_cost_usd_kg"] = estimate.get("cost", record.get("estimated_cost_usd_kg", np.nan))
    record["estimated_carbon_kgco2e_kg"] = estimate.get("carbon", record.get("estimated_carbon_kgco2e_kg", np.nan))
    record["source"] = source
    return record


def run_brief_lab_screen(
    confirmed: dict[str, object],
    formulations: pd.DataFrame,
    materials: pd.DataFrame,
    bundles: dict[str, dict[str, object]],
    cost: pd.DataFrame,
    carbon: pd.DataFrame,
) -> None:
    weights = dict(confirmed["weights"])
    candidates = build_candidates(formulations, str(confirmed["application"]), weights)
    if candidates.empty:
        st.warning("No candidate formulations found.")
        return

    ranked, pred_map, est_map, contrib_map = rank_candidates_ml_led(candidates, bundles, cost, carbon, weights)
    max_cost = float(confirmed.get("max_cost", 0) or 0)
    max_carbon = float(confirmed.get("max_carbon", 0) or 0)
    if max_cost > 0:
        ranked = ranked[ranked["estimated_cost_usd_kg"].isna() | (ranked["estimated_cost_usd_kg"] <= max_cost)]
    if max_carbon > 0:
        ranked = ranked[ranked["estimated_carbon_kgco2e_kg"].isna() | (ranked["estimated_carbon_kgco2e_kg"] <= max_carbon)]

    if ranked.empty:
        st.warning("No formulation meets all constraints. Try relaxing cost or carbon limits.")
        return

    top8 = ranked.head(8).reset_index(drop=True)
    stored = []
    for _, row in top8.iterrows():
        fid = clean(row.get("formulation_id"))
        stored.append(candidate_record(row, pred_map[fid], est_map[fid], "Brief Lab"))
    st.session_state.last_recommendations = stored
    st.session_state.last_predictions = stored[0]["predictions"]
    st.session_state.last_estimate = {"cost": stored[0]["cost"], "carbon": stored[0]["carbon"]}
    st.session_state.last_weights = weights

    top = top8.iloc[0]
    top_id = clean(top.get("formulation_id"))
    predictions = pred_map[top_id]
    estimate = est_map[top_id]
    contributions = contrib_map[top_id]
    recipe, processing_label, processing_detail = formulation_recipe(top, bundles, materials)
    radar_df = radar_values(predictions, estimate["cost"], estimate["carbon"])

    st.subheader(f"Top recommendation: {top['formulation_code']}")
    st.caption(f"{confirmed['application']} / {confirmed['subcategory']} - nearest evidence: {top['source_paper_id']}")
    st.info(recommendation_basis_text(predictions))
    st.caption(requirement_response_summary(top8, contributions))
    render_decision_strip(top, predictions, estimate)

    chart_col, recipe_col = st.columns([0.38, 0.62])
    with chart_col:
        st.markdown("### Performance spider")
        st.plotly_chart(radar_chart(radar_df), use_container_width=True)
        m1, m2 = st.columns(2)
        m1.metric("ML-led score", f"{top['final_score']:.1f}/100")
        m2.metric("ML coverage", f"{predictions['prediction'].notna().sum()}/6")
        m3, m4 = st.columns(2)
        m3.metric("Cost", "N/A" if pd.isna(estimate["cost"]) else f"${estimate['cost']:.2f}/kg")
        m4.metric("Carbon", "N/A" if pd.isna(estimate["carbon"]) else f"{estimate['carbon']:.2f} kgCO2e/kg")
    with recipe_col:
        render_recipe_card(recipe, processing_label, processing_detail)

    new_weights = refine_buttons(weights)
    if new_weights:
        st.session_state.brief_weight_override = new_weights
        st.rerun()

    t1, t2 = st.columns([0.45, 0.55])
    with t1:
        st.markdown("### Requirement influence")
        st.plotly_chart(priority_contribution_chart(contributions), use_container_width=True)
    with t2:
        st.markdown("### Alternative candidates")
        st.dataframe(
            top8[
                [
                    "formulation_code",
                    "material_system",
                    "final_score",
                    "ml_score",
                    "estimated_cost_usd_kg",
                    "estimated_carbon_kgco2e_kg",
                    "matched_priorities",
                ]
            ],
            hide_index=True,
            use_container_width=True,
        )


def design_studio(
    bundles: dict[str, dict[str, object]],
    formulations: pd.DataFrame,
    materials: pd.DataFrame,
    cost: pd.DataFrame,
    carbon: pd.DataFrame,
) -> None:
    st.header("Design Studio")
    st.markdown("Create a new bio-material formulation by specifying property targets or editing a known recipe.")
    mode = st.radio("Mode", ["Target-driven design", "Start from a template"], horizontal=True)

    if mode == "Target-driven design":
        st.subheader("Enter performance targets")
        c1, c2, c3 = st.columns(3)
        targets = {}
        with c1:
            targets["tensile_strength"] = st.number_input("Tensile strength (MPa)", 0.0, 100.0, 35.0)
            targets["impact_strength"] = st.number_input("Impact strength (kJ/m2)", 0.0, 10.0, 0.08)
        with c2:
            targets["water_absorption"] = st.number_input("Water absorption (%)", 0.0, 100.0, 25.0)
            targets["storage_modulus"] = st.number_input("Storage modulus (MPa)", 0.0, 10000.0, 1500.0)
        with c3:
            targets["flexural_strength"] = st.number_input("Flexural strength (MPa)", 0.0, 100.0, 30.0)
            targets["cost"] = st.number_input("Max cost ($/kg)", 0.0, 20.0, 4.0)

        if st.button("Generate novel formulation", type="primary"):
            weights = {"Tensile strength": 3, "Water resistance": 3, "Flexural strength": 3, "Cost": 2}
            candidates = build_candidates(formulations, "Packaging", weights)
            ranked, pred_map, est_map, _ = rank_candidates_ml_led(candidates, bundles, cost, carbon, weights)
            if ranked.empty:
                st.error("No base candidates available for generation.")
                return
            scored = []
            for _, row in ranked.iterrows():
                fid = clean(row.get("formulation_id"))
                preds = pred_map[fid]
                estimate = est_map[fid]
                distance = 0.0
                for prop in ["tensile_strength", "water_absorption", "flexural_strength", "impact_strength", "storage_modulus"]:
                    value = prediction_value(preds, prop)
                    if value is None:
                        continue
                    spec = MODEL_SPECS[prop]
                    span = max(1.0, float(spec["range"][1] - spec["range"][0]))
                    distance += abs(value - float(targets[prop])) / span
                if not pd.isna(estimate["cost"]):
                    distance += max(0.0, float(estimate["cost"]) - float(targets["cost"])) / 20
                scored.append((distance, row, preds, estimate))
            _, base, preds, estimate = sorted(scored, key=lambda item: item[0])[0]
            generated_id = f"GEN-{len(st.session_state.generated_candidates) + 1}"
            generated = candidate_record(base, preds, estimate, "Design Studio")
            generated["formulation_id"] = generated_id
            generated["formulation_code"] = generated_id
            generated["source_paper_id"] = "GENERATED"
            st.session_state.generated_candidates.append(generated)
            st.success(f"Generated {generated_id} from the closest literature-backed formulation.")
            st.plotly_chart(radar_chart(radar_values(preds, estimate["cost"], estimate["carbon"])), use_container_width=True)
    else:
        st.subheader("Start from a known bio-material recipe")
        template_components = {
            "PLA + 20% wood fiber": [("matrix", "PLA", 80.0), ("reinforcement", "wood", 20.0)],
            "PHB + 10% lignin": [("matrix", "PHB", 90.0), ("additive", "lignin", 10.0)],
            "Wood pulp + lignin": [("matrix", "wood pulp", 80.0), ("additive", "lignin", 20.0)],
            "Epoxy + sisal fiber": [("matrix", "epoxy", 70.0), ("reinforcement", "sisal", 30.0)],
        }
        template = st.selectbox("Choose a template", list(template_components.keys()))
        material_options_by_name = material_options(materials)
        components = []
        for idx, (role, name_hint, default_pct) in enumerate(template_components[template]):
            match = next((option for option in material_options_by_name if name_hint.lower() in option.lower()), material_options_by_name[0])
            c1, c2 = st.columns([0.7, 0.3])
            with c1:
                material = st.selectbox(f"{role_label(role)} material", material_options_by_name, index=material_options_by_name.index(match), key=f"template_mat_{idx}")
            with c2:
                wt = st.slider(f"{role_label(role)} wt%", 0.0, 100.0, default_pct, step=2.5, key=f"template_wt_{idx}")
            components.append({"role": role, "material_id": material_id_from_option(material), "wt_percent": wt})
        total = sum(float(item["wt_percent"]) for item in components)
        if not math.isclose(total, 100.0, abs_tol=0.5):
            st.warning(f"Composition sums to {total:g}%; adjust to 100% for a cleaner estimate.")
        processing = st.selectbox(
            "Processing route",
            ["compression molding", "dual-screw extrusion and compression molding", "slurry mixing, dehydration, and hot pressing", "hot pressing"],
        )
        if st.button("Estimate properties", type="primary"):
            feature_row = synthetic_feature_row(components, processing, "Packaging", "Food tray", materials)
            predictions = predict_experiment(feature_row, bundles)
            estimate = estimate_experiment_cost_carbon(components, cost, carbon)
            recipe = experiment_recipe_items(components, materials)
            top = pd.Series(
                {
                    "formulation_id": f"GEN-{len(st.session_state.generated_candidates) + 1}",
                    "formulation_code": f"GEN-{len(st.session_state.generated_candidates) + 1}",
                    "material_system": feature_row.get("material_system", "template formulation"),
                    "source_paper_id": "TEMPLATE",
                    "source_paper_title": "Design Studio template",
                    "matched_priorities": "template estimate",
                }
            )
            st.session_state.generated_candidates.append(candidate_record(top, predictions, estimate, "Template"))
            render_recipe_card(recipe, processing_shortcut(processing), processing)
            st.plotly_chart(radar_chart(radar_values(predictions, estimate["cost"], estimate["carbon"])), use_container_width=True)


def render_custom_formulation_result(result: dict[str, object]) -> None:
    candidate = result["candidate"]
    predictions = result["predictions"]
    estimate = result["estimate"]
    recipe = result["recipe"]
    processing = str(result["processing"])
    application = str(result["application"])
    subcategory = str(result["subcategory"])
    contributions = result["contributions"]
    assessment = result["assessment"]

    if not isinstance(candidate, pd.Series):
        candidate = pd.Series(candidate)
    if not isinstance(predictions, pd.DataFrame):
        predictions = pd.DataFrame(predictions)
    if not isinstance(estimate, dict):
        estimate = {"cost": np.nan, "carbon": np.nan, "coverage": "Estimate unavailable"}
    if not isinstance(recipe, list):
        recipe = []
    if not isinstance(contributions, list):
        contributions = []
    if not isinstance(assessment, dict):
        assessment = experiment_fit_assessment(predictions, estimate, application, subcategory)

    st.success("Custom simulation saved to Compare.")
    st.subheader(f"{candidate.get('formulation_code', 'CUSTOM')} - Custom Formulation")
    st.caption(f"{application} / {subcategory} - {processing_shortcut(processing)}")
    render_experiment_verdict(assessment)

    summary_col, recipe_col = st.columns([0.4, 0.6])
    with summary_col:
        st.markdown("### Summary")
        m1, m2 = st.columns(2)
        m1.metric("ML estimate", f"{float(candidate.get('final_score', 0)):.1f}/100")
        m2.metric("Coverage", f"{predictions['prediction'].notna().sum()}/6")
        m3, m4 = st.columns(2)
        m3.metric("Cost", "N/A" if pd.isna(estimate["cost"]) else f"${estimate['cost']:.2f}/kg")
        m4.metric("Carbon", "N/A" if pd.isna(estimate["carbon"]) else f"{estimate['carbon']:.2f} kgCO2e/kg")
        st.caption(str(estimate.get("coverage", "")))
    with recipe_col:
        render_recipe_card(recipe, processing_shortcut(processing), processing)

    chart_a, chart_b = st.columns([0.42, 0.58])
    with chart_a:
        st.markdown("### Performance spider")
        st.plotly_chart(radar_chart(radar_values(predictions, estimate["cost"], estimate["carbon"])), use_container_width=True)
    with chart_b:
        st.markdown("### Predicted properties")
        st.plotly_chart(property_bar_chart(predictions), use_container_width=True)

    score_a, score_b = st.columns([0.42, 0.58])
    with score_a:
        st.markdown("### Score breakdown")
        st.plotly_chart(score_breakdown_chart(candidate), use_container_width=True)
    with score_b:
        st.markdown("### Requirement influence")
        st.plotly_chart(priority_contribution_chart(contributions), use_container_width=True)

    fit_a, fit_b = st.columns([0.48, 0.52])
    with fit_a:
        st.markdown("### Fit / not-fit matrix")
        st.dataframe(fit_matrix(predictions, estimate), hide_index=True, use_container_width=True)
    with fit_b:
        st.markdown("### Suggested next experiments")
        st.dataframe(suggested_experiment_variants(recipe, predictions), hide_index=True, use_container_width=True)


def custom_formulation_tab(
    bundles: dict[str, dict[str, object]],
    materials: pd.DataFrame,
    cost: pd.DataFrame,
    carbon: pd.DataFrame,
) -> None:
    st.header("Custom Formulation Builder")
    st.markdown("Design your own bio-material recipe and run the baseline ML screening models.")

    c1, c2 = st.columns([0.45, 0.55])
    with c1:
        application = st.selectbox("Target application", list(APPLICATIONS.keys()), key="cf_app")
    with c2:
        subcategory = st.selectbox("Product type", list(APPLICATIONS[application].keys()), key="cf_sub")

    weights = {parameter: (2 if parameter in {"Cost", "Carbon footprint"} else 3) for parameter in APPLICATIONS[application][subcategory]}
    processing_choices = [
        "slurry mixing, dehydration, and hot pressing",
        "dual-screw extrusion and compression molding",
        "compression molding",
        "hot pressing",
        "hand lay-up",
        "solvent impregnation",
        "two-roll milling",
    ]
    processing = st.selectbox("Processing route", processing_choices, key="cf_proc")

    options = material_options(materials)
    option_by_id = material_option_map(materials)
    default_matrix = material_id_from_option(next((option for option in options if "wood pulp" in option.lower()), options[0]))
    default_additive = material_id_from_option(next((option for option in options if "alkaline lignin" in option.lower()), options[0]))
    role_choices = ["matrix", "reinforcement", "additive", "coating", "plasticizer"]

    if "cf_components" not in st.session_state:
        st.session_state.cf_components = [
            {"role": "matrix", "material_id": default_matrix, "wt_percent": 80.0},
            {"role": "additive", "material_id": default_additive, "wt_percent": 20.0},
        ]

    st.markdown("### Composition workbench")
    components: list[dict[str, object]] = []
    st.markdown('<div class="workbench-shell">', unsafe_allow_html=True)
    for idx, component in enumerate(st.session_state.cf_components):
        cols = st.columns([0.19, 0.49, 0.16, 0.08, 0.08])
        with cols[0]:
            role = st.selectbox(
                "Role",
                role_choices,
                index=role_choices.index(component.get("role", "matrix")),
                key=f"cf_role_{idx}",
            )
        with cols[1]:
            selected_option = option_by_id.get(clean(component.get("material_id")), options[0])
            material = st.selectbox(
                "Material",
                options,
                index=options.index(selected_option),
                key=f"cf_material_{idx}",
            )
        with cols[2]:
            wt_percent = st.number_input(
                "wt%",
                min_value=0.0,
                max_value=100.0,
                value=float(component.get("wt_percent", 0.0)),
                step=2.5,
                key=f"cf_wt_{idx}",
            )
        with cols[3]:
            duplicate = st.button("Copy", key=f"cf_copy_{idx}", use_container_width=True)
        with cols[4]:
            remove = st.button("Remove", key=f"cf_remove_{idx}", use_container_width=True)

        updated = {"role": role, "material_id": material_id_from_option(material), "wt_percent": float(wt_percent)}
        st.session_state.cf_components[idx] = updated
        if duplicate:
            st.session_state.cf_components.insert(idx + 1, updated.copy())
            st.rerun()
        if remove and len(st.session_state.cf_components) > 1:
            st.session_state.cf_components.pop(idx)
            st.rerun()
        if wt_percent > 0:
            components.append(updated)

    add_cols = st.columns([0.22, 0.22, 0.56])
    with add_cols[0]:
        if st.button("Add component", key="cf_add_component", use_container_width=True):
            st.session_state.cf_components.append(
                {"role": "reinforcement", "material_id": material_id_from_option(options[0]), "wt_percent": 0.0}
            )
            st.rerun()
    with add_cols[1]:
        if st.button("Reset formula", key="cf_reset_formula", use_container_width=True):
            st.session_state.cf_components = [
                {"role": "matrix", "material_id": default_matrix, "wt_percent": 80.0},
                {"role": "additive", "material_id": default_additive, "wt_percent": 20.0},
            ]
            st.session_state.pop("last_custom_result", None)
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    total_wt = sum(float(item["wt_percent"]) for item in components)
    recipe = experiment_recipe_items(components, materials)
    preview = " + ".join(f"{item['wt_percent']} wt% {item['material']}" for item in recipe) or "No positive wt% components yet"
    ready_checks = [
        ("Total composition", f"{total_wt:g} wt%", math.isclose(total_wt, 100.0, abs_tol=0.5)),
        ("Matrix present", "yes" if any(item["role"] == "matrix" for item in components) else "missing", any(item["role"] == "matrix" for item in components)),
        ("At least two components", str(len(components)), len(components) >= 2),
        ("Processing route", processing_shortcut(processing), bool(processing)),
    ]

    preview_col, chart_col = st.columns([0.56, 0.44])
    with preview_col:
        st.markdown(
            f"""
            <div class="formula-strip">
                <div class="formula-title">Live formula preview</div>
                <div class="formula-line">{html.escape(preview)}</div>
                <div class="formula-process">Processing: {html.escape(processing_shortcut(processing))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown('<div class="readiness-list">', unsafe_allow_html=True)
        for label, value, ok in ready_checks:
            cls = "check-row" if ok else "check-row warn"
            st.markdown(f'<div class="{cls}"><span>{label}</span><strong>{value}</strong></div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with chart_col:
        st.plotly_chart(composition_donut_chart(recipe), use_container_width=True)

    if st.button("Run custom simulation", type="primary", use_container_width=True):
        if not math.isclose(total_wt, 100.0, abs_tol=0.5):
            st.error("Total composition must be 100 wt% before simulation.")
            return
        if not any(item["role"] == "matrix" for item in components):
            st.error("Add at least one matrix component before simulation.")
            return
        if len(components) < 2:
            st.error("Add at least two positive wt% components before simulation.")
            return

        with st.spinner("Creating synthetic feature row and predicting properties..."):
            feature_row = synthetic_feature_row(components, processing, application, subcategory, materials)
            predictions = predict_experiment(feature_row, bundles)
            estimate = estimate_experiment_cost_carbon(components, cost, carbon)
            ml_score, contributions = ml_score_from_predictions(predictions, weights)
            static_score = static_fit_score(float(estimate["cost"]), float(estimate["carbon"]), weights)
            final_score = 0.85 * ml_score + 0.15 * static_score
            custom_number = len([c for c in st.session_state.generated_candidates if c.get("source") == "Custom Formulation"]) + 1
            candidate = pd.Series(
                {
                    "formulation_id": f"CUSTOM-{custom_number}",
                    "formulation_code": f"CUSTOM-{custom_number}",
                    "material_system": feature_row.get("material_system", "custom formulation"),
                    "source_paper_id": "CUSTOM",
                    "source_paper_title": "User-defined custom formulation",
                    "matched_priorities": ", ".join(weights.keys()),
                    "matrix_material": feature_row.get("matrix_material", ""),
                    "reinforcement_material": feature_row.get("reinforcement_material", ""),
                    "additive_material": feature_row.get("additive_material", ""),
                    "coating_material": feature_row.get("coating_material", ""),
                    "plasticizer_material": feature_row.get("plasticizer_material", ""),
                    "ml_score": ml_score,
                    "rule_support_score": 0.0,
                    "cost_carbon_score": static_score,
                    "final_score": final_score,
                }
            )
            record = candidate_record(candidate, predictions, estimate, "Custom Formulation")
            record["recipe"] = recipe
            record["processing"] = processing
            st.session_state.generated_candidates.append(record)
            result = {
                "candidate": candidate,
                "predictions": predictions,
                "estimate": estimate,
                "recipe": recipe,
                "processing": processing,
                "application": application,
                "subcategory": subcategory,
                "contributions": contributions,
                "assessment": experiment_fit_assessment(predictions, estimate, application, subcategory),
            }
            st.session_state.last_custom_result = result

    if st.session_state.get("last_custom_result"):
        render_custom_formulation_result(st.session_state.last_custom_result)


def compare_tab() -> None:
    st.header("Compare Candidates")
    pool = []
    pool.extend(st.session_state.get("last_recommendations", []))
    pool.extend(st.session_state.get("generated_candidates", []))
    pool.extend(st.session_state.get("favorites", []))
    if not pool:
        st.info("No candidates available yet. Run Brief Lab or Design Studio first.")
        return

    labels = [f"{candidate.get('formulation_code', 'N/A')} - {candidate.get('source', 'saved')}" for candidate in pool]
    selected = st.multiselect("Select up to 5 candidates to compare", labels, max_selections=5)
    if not selected:
        return
    selected_data = [pool[labels.index(label)] for label in selected]

    fig = go.Figure()
    for candidate in selected_data:
        preds = candidate.get("predictions")
        if isinstance(preds, pd.DataFrame) and not preds.empty:
            radar_df = radar_values(preds, float(candidate.get("cost", np.nan)), float(candidate.get("carbon", np.nan)))
            fig.add_trace(
                go.Scatterpolar(
                    r=radar_df["score"],
                    theta=radar_df["metric"],
                    fill="toself",
                    name=clean(candidate.get("formulation_code")),
                )
            )
    fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])), height=460)
    st.plotly_chart(fig, use_container_width=True)

    rows = []
    for candidate in selected_data:
        preds = candidate.get("predictions")
        row = {"Candidate": candidate.get("formulation_code", "N/A"), "System": candidate.get("material_system", "N/A")}
        if isinstance(preds, pd.DataFrame):
            for prop in ["tensile_strength", "water_absorption", "flexural_strength", "storage_modulus"]:
                value = prediction_value(preds, prop)
                row[MODEL_SPECS[prop]["label"]] = "N/A" if value is None else f"{value:.2g}"
        cost_value = candidate.get("cost", np.nan)
        carbon_value = candidate.get("carbon", np.nan)
        row["Est. cost ($/kg)"] = "N/A" if pd.isna(cost_value) else f"{float(cost_value):.2f}"
        row["Est. carbon (kgCO2e/kg)"] = "N/A" if pd.isna(carbon_value) else f"{float(carbon_value):.2f}"
        rows.append(row)
    st.subheader("Property scorecard")
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def summarize_extracted_formulations(formulations: pd.DataFrame, paper_title: str) -> pd.DataFrame:
    if formulations.empty or not paper_title:
        return pd.DataFrame()
    subset = formulations[formulations["source_paper_title"].fillna("") == paper_title].copy()
    if subset.empty:
        return pd.DataFrame()

    rows = []
    for formulation_id, group in subset.groupby("formulation_id", sort=True):
        first = group.iloc[0]
        properties = []
        for _, item in group.iterrows():
            value = clean(item.get("measured_property_value"))
            unit = clean(item.get("measured_property_unit"))
            prop = clean(item.get("measured_property_name"))
            if prop:
                properties.append(f"{prop}: {value} {unit}".strip())
        rows.append(
            {
                "formulation_id": formulation_id,
                "code": clean(first.get("formulation_code")),
                "material_system": clean(first.get("material_system")),
                "matrix": clean(first.get("matrix_material")),
                "reinforcement": clean(first.get("reinforcement_material")),
                "additive": clean(first.get("additive_material")),
                "coating": clean(first.get("coating_material")),
                "plasticizer": clean(first.get("plasticizer_material")),
                "processing": clean(first.get("processing_method")),
                "extracted_properties": "; ".join(properties),
            }
        )
    return pd.DataFrame(rows)


def render_research_source_library(formulations: pd.DataFrame) -> None:
    sources = load_research_source_table()
    expanded = bool(st.session_state.pop("show_research_sources", False)) if "show_research_sources" in st.session_state else False
    st.subheader("Research source library")
    if expanded:
        st.success("Research source table is shown below. The access/download column is hidden.")
    if sources.empty:
        st.info("No readable research source table found.")
        return

    display_cols = [
        "Paper Title",
        "Authors",
        "Published Date",
        "DOI",
        "Source Link",
        "Target Application",
        "Material System",
        "Available Inputs",
        "Available Outputs",
        "Has Extractable Table",
        "Number Of Possible Rows",
        "Summary",
        "Notes",
    ]
    display_cols = [col for col in display_cols if col in sources.columns]
    table = sources[display_cols].copy()
    table["extracted_formulations"] = table["Paper Title"].map(
        lambda title: int(formulations[formulations["source_paper_title"].fillna("") == title]["formulation_id"].nunique())
    )
    table["extracted_material_systems"] = table["Paper Title"].map(
        lambda title: "; ".join(
            formulations[formulations["source_paper_title"].fillna("") == title]["material_system"]
            .dropna()
            .drop_duplicates()
            .head(6)
            .astype(str)
            .tolist()
        )
    )

    st.caption("Loaded from the readable Elicit table. The access/download column is hidden; extracted formulation details come from formulation_dataset.csv.")
    st.dataframe(table, hide_index=True, use_container_width=True)

    titles = table["Paper Title"].tolist()
    selected_title = st.selectbox("Inspect extracted formulations from a paper", titles, key="research_source_detail")
    selected = sources[sources["Paper Title"] == selected_title].iloc[0]
    link = clean(selected.get("DOI")) or clean(selected.get("Source Link"))
    if link:
        st.markdown(f"**DOI / source:** {link}")
    if clean(selected.get("Summary")):
        st.write(clean(selected.get("Summary")))

    extracted = summarize_extracted_formulations(formulations, selected_title)
    if extracted.empty:
        st.warning("No formulation rows from this paper are currently present in formulation_dataset.csv.")
    else:
        st.markdown("#### Extracted formulation and material rows")
        st.dataframe(extracted, hide_index=True, use_container_width=True)


def evidence_explorer(formulations: pd.DataFrame, materials: pd.DataFrame, bundles: dict[str, dict[str, object]]) -> None:
    st.header("Evidence Explorer")
    render_research_source_library(formulations)
    st.markdown("---")

    all_ids = sorted(formulations["formulation_id"].dropna().unique().tolist())
    selected_id = st.selectbox("Choose a formulation to explore", all_ids)
    subset = formulations[formulations["formulation_id"] == selected_id].copy()
    if subset.empty:
        st.info("No evidence rows found for that formulation.")
        return

    st.write(f"### Formulation {selected_id}")
    base_cols = [
        "source_paper_id",
        "source_paper_title",
        "material_system",
        "matrix_material",
        "reinforcement_material",
        "additive_material",
        "coating_material",
    ]
    available_base = [col for col in base_cols if col in subset.columns]
    st.dataframe(subset[available_base].head(1), hide_index=True, use_container_width=True)
    evidence_cols = ["measured_property_name", "measured_property_value", "measured_property_unit", "test_standard", "confidence_level", "notes"]
    st.dataframe(subset[[col for col in evidence_cols if col in subset.columns]], hide_index=True, use_container_width=True)

    st.write("#### Most similar formulations in the current database")
    domain = clean(subset.iloc[0].get("application_domain"))
    similar = formulations[(formulations["application_domain"] == domain) & (formulations["formulation_id"] != selected_id)]
    if similar.empty:
        similar = formulations[formulations["formulation_id"] != selected_id]
    similar = similar.drop_duplicates("formulation_id").head(5)
    st.dataframe(
        similar[["formulation_id", "material_system", "measured_property_name", "measured_property_value"]],
        hide_index=True,
        use_container_width=True,
    )


def generate_pdf_report(
    recommendation: dict[str, object],
    predictions: pd.DataFrame,
    cost_est: float,
    carbon_est: float,
    recipe: list[dict[str, str]],
    processing: str,
) -> Path:
    if FPDF is None:
        raise RuntimeError("fpdf2 is not installed. Run pip install -r requirements.txt and restart Streamlit.")

    report_path = DATA_DIR / "report.pdf"
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "BioMaterial Screening Report", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, f"Candidate: {recommendation.get('formulation_code', 'N/A')}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"Material system: {recommendation.get('material_system', 'N/A')}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"Estimated cost: {'N/A' if pd.isna(cost_est) else f'${cost_est:.2f}/kg'}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"Estimated carbon: {'N/A' if pd.isna(carbon_est) else f'{carbon_est:.2f} kgCO2e/kg'}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"Processing: {processing}", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 10, "Recipe", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    for item in recipe:
        pdf.multi_cell(0, 7, f"{item['role']}: {item['material']} - {item['wt_percent']} wt%")

    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 10, "Predicted Properties", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    for _, row in predictions.dropna(subset=["prediction"]).iterrows():
        pdf.multi_cell(0, 7, f"{row['label']}: {float(row['prediction']):.2f} {row['unit']} ({row['trust']})")

    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(0, 7, "Disclaimer: This is an ML screening estimate, not a certified material qualification.")
    pdf.output(str(report_path))
    return report_path


def reports_tab(bundles: dict[str, dict[str, object]], materials: pd.DataFrame) -> None:
    st.header("Reports")
    recommendations = st.session_state.get("last_recommendations", [])
    if not recommendations:
        st.info("No recommendation available. Run Brief Lab first.")
        return

    top = recommendations[0]
    st.write(f"Top candidate: **{top.get('formulation_code', 'N/A')}**")
    predictions = top.get("predictions")
    if not isinstance(predictions, pd.DataFrame):
        predictions = st.session_state.get("last_predictions", pd.DataFrame())
    recipe, processing_label, _ = formulation_recipe(pd.Series(top), bundles, materials)
    cost_est = float(top.get("cost", top.get("estimated_cost_usd_kg", np.nan)))
    carbon_est = float(top.get("carbon", top.get("estimated_carbon_kgco2e_kg", np.nan)))

    if st.button("Generate PDF report", type="primary"):
        try:
            report_file = generate_pdf_report(top, predictions, cost_est, carbon_est, recipe, processing_label)
        except RuntimeError as exc:
            st.error(str(exc))
            return
        with report_file.open("rb") as handle:
            st.download_button("Download report", handle, file_name="biomaterial_report.pdf", mime="application/pdf")


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="MS", layout="wide")
    inject_css()
    formulations, materials, cost, carbon = load_static_tables()
    bundles = load_or_train_models()

    for key, default in {
        "favorites": [],
        "last_recommendations": [],
        "generated_candidates": [],
        "last_predictions": None,
        "last_estimate": None,
        "last_weights": {},
        "last_custom_result": None,
    }.items():
        if key not in st.session_state:
            st.session_state[key] = default

    render_header()
    with st.sidebar:
        st.title("BioMaterial Co-Pilot")
        st.markdown("### Quick tools")
        if st.button("Save top to favorites", use_container_width=True):
            if st.session_state.last_recommendations:
                fav = st.session_state.last_recommendations[0]
                exists = any(item.get("formulation_code") == fav.get("formulation_code") for item in st.session_state.favorites)
                if not exists:
                    st.session_state.favorites.append(fav)
                    st.success("Saved to favorites.")
                else:
                    st.info("Already in favorites.")
            else:
                st.warning("No candidate to save yet.")
        st.markdown("---")
        st.markdown("### System status")
        st.metric("Research papers", formulations["source_paper_id"].nunique())
        if st.button("View research papers", use_container_width=True):
            st.session_state.show_research_sources = True
            st.info("Open Evidence Explorer to see the paper table and extracted formulation rows.")
        st.metric("Formulation rows", len(formulations))
        st.metric("Material records", len(materials))
        st.metric("ML property models", len(bundles))
        st.caption("ML predictions are baseline screening estimates trained from the initial 9-paper research dataset.")
        openai_key = load_openai_key()
        if openai_key:
            st.success("AI interpretation enabled")
        else:
            st.caption("AI interpretation uses local fallback until openai_key.txt is added.")

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        ["Brief Lab", "Custom Formulation", "Design Studio", "Compare", "Evidence Explorer", "Reports"]
    )

    with tab1:
        st.header("Brief Lab - Natural Language Material Screening")
        confirmed, run = show_brief_input()
        if run and confirmed:
            with st.spinner("Screening bio-material candidates..."):
                run_brief_lab_screen(confirmed, formulations, materials, bundles, cost, carbon)
        elif st.session_state.last_recommendations:
            st.info("Last recommendation is available in Compare and Reports. Generate again to refresh it.")

    with tab2:
        custom_formulation_tab(bundles, materials, cost, carbon)

    with tab3:
        design_studio(bundles, formulations, materials, cost, carbon)

    with tab4:
        compare_tab()

    with tab5:
        evidence_explorer(formulations, materials, bundles)

    with tab6:
        reports_tab(bundles, materials)


if __name__ == "__main__":
    main()
