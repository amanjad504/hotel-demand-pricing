"""Final-occupancy forecasting from on-the-books data.

Question a revenue manager asks: *"It is L days before night d. How many rooms
will we finally sell for night d?"*

Models compared (all trained only on nights before ``SPLIT_DATE``):

* ``seasonal_avg``   - mean occupancy for the same hotel x month x weekday
* ``additive_pickup`` - classic RM pickup: OTB(L) + mean historical pickup
  for the same hotel x weekday x lead (an industry standard)
* ``lightgbm``       - gradient boosting on OTB snapshots, booking pace,
  calendar and last-year features
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from .data import daily_occupancy, on_the_books

SPLIT_DATE = pd.Timestamp("2017-01-01")
LEADS = [7, 14, 30, 60]


def build_features(nights: pd.DataFrame, lead: int) -> pd.DataFrame:
    """One row per (hotel, night) with the target and features known at ``lead``."""
    occ = daily_occupancy(nights).set_index(["hotel", "stay_date"])
    df = occ[["rooms", "adr"]].copy()

    # OTB at the decision point and at earlier snapshots -> booking pace.
    snapshots = [lead, lead + 7, lead + 14, lead + 30]
    for s in snapshots:
        df = df.join(on_the_books(nights, s))
    df = df.fillna({f"otb_{s}": 0 for s in snapshots}).reset_index()

    df["pace_7"] = df[f"otb_{lead}"] - df[f"otb_{lead + 7}"]
    df["pace_30"] = df[f"otb_{lead}"] - df[f"otb_{lead + 30}"]

    d = df["stay_date"]
    df["dow"] = d.dt.day_of_week
    df["month"] = d.dt.month
    df["doy_sin"] = np.sin(2 * np.pi * d.dt.dayofyear / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * d.dt.dayofyear / 365.25)
    df["is_city"] = (df["hotel"] == "City Hotel").astype(int)

    # Same weekday one year earlier (364 days) - always known in advance.
    ly = df[["hotel", "stay_date", "rooms"]].copy()
    ly["stay_date"] = ly["stay_date"] + pd.Timedelta(days=364)
    df = df.merge(ly.rename(columns={"rooms": "rooms_ly"}), on=["hotel", "stay_date"], how="left")

    df["lead"] = lead
    df["otb"] = df[f"otb_{lead}"]
    # Burn-in: the first weeks have incomplete OTB history (bookings made before
    # the data starts are missing), so drop them.
    df = df[df["stay_date"] >= pd.Timestamp("2015-07-01") + pd.Timedelta(days=lead + 30)]
    return df.reset_index(drop=True)


def feature_columns(lead: int) -> list[str]:
    return [
        "otb", f"otb_{lead + 7}", f"otb_{lead + 14}", f"otb_{lead + 30}",
        "pace_7", "pace_30", "dow", "month", "doy_sin", "doy_cos", "is_city", "rooms_ly",
    ]


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return df[df["stay_date"] < SPLIT_DATE], df[df["stay_date"] >= SPLIT_DATE]


def predict_seasonal_avg(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    key = ["hotel", "month", "dow"]
    means = train.groupby(key)["rooms"].mean().rename("pred")
    return test.join(means, on=key)["pred"].fillna(train["rooms"].mean()).to_numpy()


def predict_additive_pickup(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    key = ["hotel", "dow"]
    pickup = (train["rooms"] - train["otb"]).groupby([train[k] for k in key]).mean().rename("pickup")
    return (test["otb"] + test.join(pickup, on=key)["pickup"]).to_numpy()


def fit_lightgbm(train: pd.DataFrame, lead: int, objective: str = "regression", alpha: float | None = None):
    params = dict(
        objective=objective,
        learning_rate=0.03,
        n_estimators=600,
        num_leaves=15,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=42,
        verbose=-1,
    )
    if alpha is not None:
        params["alpha"] = alpha
    model = lgb.LGBMRegressor(**params)
    model.fit(train[feature_columns(lead)], train["rooms"])
    return model


CALIB_DAYS = 120


def conformal_half_width(train: pd.DataFrame, lead: int, coverage: float) -> pd.Series:
    """Per-hotel absolute-residual quantile on a held-out tail of the training period."""
    cut = train["stay_date"].max() - pd.Timedelta(days=CALIB_DAYS)
    fit, calib = train[train["stay_date"] <= cut], train[train["stay_date"] > cut]
    model = fit_lightgbm(fit, lead)
    resid = (calib["rooms"] - model.predict(calib[feature_columns(lead)])).abs()
    return resid.groupby(calib["hotel"]).quantile(coverage)


def metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = pred - y
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "WAPE": float(np.sum(np.abs(err)) / np.sum(y)),
        "bias": float(np.mean(err)),
    }


def backtest(nights: pd.DataFrame, leads: list[int] = LEADS) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    """Fit every model per lead on pre-2017 nights and score on 2017 nights."""
    rows, preds = [], {}
    for lead in leads:
        df = build_features(nights, lead)
        train, test = split(df)
        out = test[["hotel", "stay_date", "rooms", "otb", "adr"]].copy()
        out["seasonal_avg"] = predict_seasonal_avg(train, test)
        out["additive_pickup"] = predict_additive_pickup(train, test)
        model = fit_lightgbm(train, lead)
        out["lightgbm"] = model.predict(test[feature_columns(lead)])
        # 80% prediction interval via split conformal: residuals of a model fit
        # without the last CALIB_DAYS of training, scored on those days.
        half_width = conformal_half_width(train, lead, coverage=0.8)
        out["lgb_lo"] = out["lightgbm"] - out["hotel"].map(half_width)
        out["lgb_hi"] = out["lightgbm"] + out["hotel"].map(half_width)
        out["sigma"] = out["hotel"].map(half_width) / 1.2816  # implied normal sd
        preds[lead] = out
        for name in ["seasonal_avg", "additive_pickup", "lightgbm"]:
            rows.append({"lead": lead, "model": name, **metrics(out["rooms"].to_numpy(), out[name].to_numpy())})
        cover = ((out["rooms"] >= out["lgb_lo"]) & (out["rooms"] <= out["lgb_hi"])).mean()
        rows[-1]["PI80_coverage"] = float(cover)
    return pd.DataFrame(rows), preds
