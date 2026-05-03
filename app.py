from __future__ import annotations

import sys
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fifa21_ml.data import load_raw_data
from fifa21_ml.features import prepare_model_data
from fifa21_ml.modeling import train_classification_models, train_regression_models


st.set_page_config(page_title="FIFA 21 ML Project", layout="wide")
sns.set_theme(style="whitegrid")


@st.cache_data(show_spinner="Loading FIFA 21 dataset...")
def load_prepared_data(data_path: str | None = None):
    raw = load_raw_data(data_path)
    prepared = prepare_model_data(raw)
    return raw, prepared


def sample_rows(df: pd.DataFrame, size: int, random_state: int = 42) -> pd.DataFrame:
    return df.sample(min(size, len(df)), random_state=random_state)


st.title("FIFA 21 Player Rating Machine Learning Project")
st.caption("Dataset cleaning, exploratory analysis, and model evaluation")

with st.sidebar:
    st.header("Project")
    st.info(
        """
        **Students Info**

        - Donia Ali (ID: 23101564)
        - Vera (ID: 23100810)
        - Adel (ID: 23101870)
        """
    )
    local_data_path = st.text_input(
        "Optional local CSV path",
        value=os.getenv("FIFA21_DATA_PATH", ""),
        placeholder="data/raw/fifa21_raw_data.csv",
    )

raw_df, prepared = load_prepared_data(local_data_path or None)
df = prepared.cleaned

st.header("Data Overview")
metric_cols = st.columns(4)
metric_cols[0].metric("Raw Rows", f"{raw_df.shape[0]:,}")
metric_cols[1].metric("Raw Columns", f"{raw_df.shape[1]:,}")
metric_cols[2].metric("Cleaned Rows", f"{df.shape[0]:,}")
metric_cols[3].metric("Model Features", f"{prepared.X.shape[1]:,}")

st.dataframe(
    df[["Name", "Age", "Overall", "Value", "Wage", "Preferred Foot"]].head(10),
    use_container_width=True,
)

st.header("Exploratory Data Analysis")
left, right = st.columns(2)

with left:
    st.subheader("Age vs Overall")
    fig, ax = plt.subplots()
    sns.lineplot(data=df.head(100), x="Age", y="Overall", ax=ax)
    st.pyplot(fig)

    st.subheader("Overall Rating Distribution")
    fig, ax = plt.subplots()
    sns.histplot(df["Overall"], bins=20, kde=True, ax=ax)
    st.pyplot(fig)

    st.subheader("Preferred Foot Share")
    fig, ax = plt.subplots()
    df["Preferred Foot"].value_counts().plot.pie(autopct="%1.1f%%", ax=ax)
    ax.set_ylabel("")
    st.pyplot(fig)

    st.subheader("Value vs Overall")
    fig, ax = plt.subplots()
    sns.scatterplot(data=sample_rows(df, 500), x="Value", y="Overall", ax=ax)
    st.pyplot(fig)

with right:
    st.subheader("Age Trend")
    fig, ax = plt.subplots()
    df["Age"].value_counts().sort_index().plot.area(ax=ax)
    ax.set_xlabel("Age")
    ax.set_ylabel("Players")
    st.pyplot(fig)

    st.subheader("Preferred Foot Count")
    fig, ax = plt.subplots()
    sns.countplot(x="Preferred Foot", data=df, ax=ax)
    st.pyplot(fig)

    st.subheader("Overall Rating Box Plot")
    fig, ax = plt.subplots()
    sns.boxplot(x=df["Overall"], ax=ax)
    st.pyplot(fig)

    st.subheader("Age, Overall, and Wage")
    fig, ax = plt.subplots()
    bubble_df = sample_rows(df, 100)
    ax.scatter(
        bubble_df["Age"],
        bubble_df["Overall"],
        s=(bubble_df["Wage"].clip(lower=0) / 500).clip(lower=10, upper=500),
        alpha=0.5,
    )
    ax.set_xlabel("Age")
    ax.set_ylabel("Overall")
    st.pyplot(fig)

st.header("Model Evaluation")

with st.spinner("Training models..."):
    regression_results = train_regression_models(prepared.X, prepared.y_regression)
    classification_results = train_classification_models(prepared.X, prepared.y_classification)

reg_col, clf_col = st.columns(2)
with reg_col:
    st.subheader("Regression: Predict Overall")
    st.dataframe(regression_results, use_container_width=True, hide_index=True)

with clf_col:
    st.subheader("Classification: Predict Preferred Foot")
    st.dataframe(classification_results, use_container_width=True, hide_index=True)
