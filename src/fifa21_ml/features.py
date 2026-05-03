from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder


FEATURE_COLUMNS = [
    "Age",
    "Value",
    "Wage",
    "Attacking",
    "Skill",
    "Movement",
    "Power",
    "Mentality",
    "Defending",
    "Goalkeeping",
]


@dataclass(frozen=True)
class PreparedData:
    cleaned: pd.DataFrame
    X: pd.DataFrame
    y_regression: pd.Series
    y_classification: pd.Series
    label_encoder: LabelEncoder


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.columns = (
        cleaned.columns.str.strip()
        .str.replace("\u2193", "", regex=False)
        .str.replace("\u00e2\u2020\u201c", "", regex=False)
    )
    cleaned.rename(columns={"OVA": "Overall", "foot": "Preferred Foot"}, inplace=True)
    return cleaned


def clean_money(value: object) -> float:
    """Convert values such as EUR1.5M, EUR750K, or 1200 into floats."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)

    text = str(value).strip()
    text = (
        text.replace("\u20ac", "")
        .replace("\u00e2\u201a\u00ac", "")
        .replace("EUR", "")
        .replace("$", "")
        .replace("\u00a3", "")
        .replace(",", "")
        .strip()
    )
    match = re.fullmatch(r"([-+]?\d*\.?\d+)\s*([KkMmBb]?)", text)
    if not match:
        return np.nan

    number = float(match.group(1))
    suffix = match.group(2).upper()
    multiplier = {"": 1, "K": 1_000, "M": 1_000_000, "B": 1_000_000_000}[suffix]
    return number * multiplier


def clean_dataset(raw: pd.DataFrame) -> pd.DataFrame:
    df = clean_column_names(raw)

    required = {"Value", "Wage", "Overall", "Preferred Foot", *FEATURE_COLUMNS}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    df["Value"] = df["Value"].apply(clean_money)
    df["Wage"] = df["Wage"].apply(clean_money)

    imputer = SimpleImputer(strategy="median")
    df[["Value", "Wage", "Overall"]] = imputer.fit_transform(df[["Value", "Wage", "Overall"]])

    df.drop_duplicates(inplace=True)

    q1 = df["Overall"].quantile(0.25)
    q3 = df["Overall"].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return df[df["Overall"].between(lower, upper)].copy()


def prepare_model_data(raw: pd.DataFrame) -> PreparedData:
    cleaned = clean_dataset(raw)

    label_encoder = LabelEncoder()
    preferred_foot = cleaned["Preferred Foot"].astype(str)
    y_classification = pd.Series(
        label_encoder.fit_transform(preferred_foot),
        index=cleaned.index,
        name="Preferred Foot",
    )

    X = cleaned[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce").fillna(0)
    y_regression = cleaned["Overall"].astype(float)

    return PreparedData(
        cleaned=cleaned,
        X=X,
        y_regression=y_regression,
        y_classification=y_classification,
        label_encoder=label_encoder,
    )
