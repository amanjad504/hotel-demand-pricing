"""Booking-level cancellation probability.

Only information available *at booking time* is used. Columns that are filled in
later (``reservation_status``, ``assigned_room_type``, ``booking_changes``,
``days_in_waiting_list``) leak the outcome and are excluded on purpose; many
public notebooks on this dataset report inflated scores because they keep them.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .forecast import SPLIT_DATE

NUMERIC = [
    "lead_time", "nights", "stays_in_weekend_nights", "adults", "children", "babies",
    "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled",
    "adr", "required_car_parking_spaces", "total_of_special_requests",
    "arrival_month", "arrival_dow", "has_agent", "has_company",
]
CATEGORICAL = [
    "hotel", "meal", "country_top", "market_segment", "distribution_channel",
    "reserved_room_type", "deposit_type", "customer_type",
]
TOP_COUNTRIES = 20


def prepare(bookings: pd.DataFrame) -> pd.DataFrame:
    df = bookings.copy()
    df["children"] = df["children"].fillna(0)
    df["arrival_month"] = df["arrival_date"].dt.month
    df["arrival_dow"] = df["arrival_date"].dt.day_of_week
    df["has_agent"] = df["agent"].notna() & (df["agent"].astype(str) != "NULL")
    df["has_company"] = df["company"].notna() & (df["company"].astype(str) != "NULL")
    df[["has_agent", "has_company"]] = df[["has_agent", "has_company"]].astype(int)
    top = df.loc[df["arrival_date"] < SPLIT_DATE, "country"].value_counts().index[:TOP_COUNTRIES]
    df["country_top"] = df["country"].where(df["country"].isin(top), "Other").fillna("Other")
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    return df


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return df[df["arrival_date"] < SPLIT_DATE], df[df["arrival_date"] >= SPLIT_DATE]


def score(y, p) -> dict[str, float]:
    return {
        "ROC_AUC": float(roc_auc_score(y, p)),
        "PR_AUC": float(average_precision_score(y, p)),
        "Brier": float(brier_score_loss(y, p)),
    }


def fit_and_evaluate(bookings: pd.DataFrame):
    df = prepare(bookings)
    train, test = split(df)
    X_cols = NUMERIC + CATEGORICAL
    y_tr, y_te = train["is_canceled"], test["is_canceled"]

    logit = make_pipeline(
        ColumnTransformer([
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CATEGORICAL),
        ]),
        LogisticRegression(max_iter=2000, C=1.0),
    )
    logit.fit(train[X_cols], y_tr)
    p_logit = logit.predict_proba(test[X_cols])[:, 1]

    gbm = lgb.LGBMClassifier(
        learning_rate=0.05, n_estimators=500, num_leaves=31, min_child_samples=50,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
        random_state=42, verbose=-1,
    )
    gbm.fit(train[X_cols], y_tr)
    p_gbm = gbm.predict_proba(test[X_cols])[:, 1]

    results = pd.DataFrame([
        {"model": "base_rate", **score(y_te, np.full(len(y_te), y_tr.mean()))},
        {"model": "logistic_regression", **score(y_te, p_logit)},
        {"model": "lightgbm", **score(y_te, p_gbm)},
    ])
    importance = (
        pd.Series(gbm.booster_.feature_importance("gain"), index=X_cols)
        .sort_values(ascending=False)
    )
    test_out = test[["hotel", "arrival_date", "is_canceled", "deposit_type", "lead_time"]].copy()
    test_out["p_cancel"] = p_gbm
    return results, importance, test_out
