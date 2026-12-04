"""Cleaning + feature pipeline.

`perceived_productivity_score` is intentionally NOT a model input anymore:
it is a self-rating of the very thing we predict, so it leaks the answer and
makes the model useless for "what should I change?" questions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "actual_productivity_score"
TARGET_DISPLAY = "Expected productivity"

EXCLUDED_FEATURES = ["perceived_productivity_score"]

NUMERIC_FEATURES = [
    "age", "daily_social_media_time", "number_of_notifications",
    "work_hours_per_day", "stress_level", "sleep_hours",
    "screen_time_before_sleep", "breaks_during_work",
    "coffee_consumption_per_day", "days_feeling_burnout_per_month",
    "weekly_offline_hours", "job_satisfaction_score",
]
BOOLEAN_FEATURES = ["uses_focus_apps", "has_digital_wellbeing_enabled"]
CATEGORICAL_FEATURES = ["gender", "job_type", "social_platform_preference"]
ENGINEERED_FEATURES = [
    "sleep_deficit", "stress_x_burnout", "stress_x_work",
    "notif_per_work_hour", "digital_load", "recovery_index",
]
RAW_FEATURES = NUMERIC_FEATURES + BOOLEAN_FEATURES + CATEGORICAL_FEATURES
ALL_FEATURES = RAW_FEATURES  # what the app / user must supply


def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = out.dropna(subset=[TARGET])
    for c in BOOLEAN_FEATURES:
        out[c] = out[c].astype(str).str.lower().map(
            {"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0, "yes": 1, "no": 0}
        )
    for c in CATEGORICAL_FEATURES:
        out[c] = out[c].astype("object").where(out[c].notna(), None)
        out[c] = out[c].map(lambda v: str(v).strip() if v is not None else "Other")
        out[c] = out[c].replace({"": "Other", "nan": "Other", "None": "Other"})
    out = out.drop(columns=[c for c in EXCLUDED_FEATURES if c in out.columns])
    return out.reset_index(drop=True)


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Domain features. NaN-safe; used as the first pipeline step."""
    X = X.copy()
    sleep = pd.to_numeric(X["sleep_hours"], errors="coerce")
    work = pd.to_numeric(X["work_hours_per_day"], errors="coerce")
    social = pd.to_numeric(X["daily_social_media_time"], errors="coerce")
    X["sleep_deficit"] = (7.5 - sleep).clip(lower=0)
    X["stress_x_burnout"] = X["stress_level"] * X["days_feeling_burnout_per_month"]
    X["stress_x_work"] = X["stress_level"] * work
    X["notif_per_work_hour"] = X["number_of_notifications"] / work.clip(lower=1)
    X["digital_load"] = social + X["screen_time_before_sleep"]
    X["recovery_index"] = sleep + X["weekly_offline_hours"] / 7 + X["breaks_during_work"] / 2
    return X


def build_preprocessor() -> Pipeline:
    """Raw frame -> engineered frame -> impute/scale/one-hot matrix."""
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    boo = Pipeline([("imp", SimpleImputer(strategy="most_frequent"))])
    cat = Pipeline([
        ("imp", SimpleImputer(strategy="constant", fill_value="Other")),
        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    ct = ColumnTransformer([
        ("num", num, NUMERIC_FEATURES + ENGINEERED_FEATURES),
        ("bool", boo, BOOLEAN_FEATURES),
        ("cat", cat, CATEGORICAL_FEATURES),
    ])
    return Pipeline([("features", FunctionTransformer(add_features, validate=False)), ("ct", ct)])


def split_xy(df: pd.DataFrame):
    return df[RAW_FEATURES].copy(), df[TARGET].astype(float)
