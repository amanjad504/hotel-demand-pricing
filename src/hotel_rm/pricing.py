"""Revenue-maximising nightly price under capacity and forecast uncertainty.

For each night we know (30 days ahead):

* ``D0``    forecast rooms at the reference price ``p0`` (the rate actually charged)
* ``sigma`` forecast uncertainty (from the conformal interval)
* ``C``     room capacity

Demand at a price multiplier ``m`` follows a constant-elasticity curve
``D(m) = D0 * m**e``. Rooms sold are capped at capacity, so expected revenue is

    R(m) = m * p0 * E[min(D, C)],   D ~ Normal(D(m), sigma)

with the closed form ``E[min(D, C)] = mu - E[(D - C)+]``. We search a grid of
multipliers inside business guard-rails and keep the best one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

MULTIPLIERS = np.round(np.arange(0.85, 1.2001, 0.01), 2)


def expected_sold(mu: np.ndarray, sigma: np.ndarray, capacity: np.ndarray) -> np.ndarray:
    """E[min(D, C)] for D ~ Normal(mu, sigma), clipped at 0 from below."""
    sigma = np.maximum(sigma, 1e-6)
    z = (capacity - mu) / sigma
    overflow = sigma * norm.pdf(z) + (mu - capacity) * norm.sf(z)
    return np.clip(mu - overflow, 0, None)


def optimise(
    nights: pd.DataFrame,
    elasticity: float,
    capacity: dict[str, float],
    demand_col: str = "lightgbm",
    sigma_col: str = "sigma",
    multipliers: np.ndarray = MULTIPLIERS,
) -> pd.DataFrame:
    """Best multiplier per night; returns baseline vs. optimised expected revenue."""
    df = nights.dropna(subset=["adr"]).copy()
    d0 = df[demand_col].clip(lower=0).to_numpy()[:, None]
    sig = df[sigma_col].to_numpy()[:, None]
    cap = df["hotel"].map(capacity).to_numpy()[:, None]
    p0 = df["adr"].to_numpy()[:, None]
    m = multipliers[None, :]

    revenue = m * p0 * expected_sold(d0 * m**elasticity, sig, cap)
    best = revenue.argmax(axis=1)
    base_idx = int(np.argmin(np.abs(multipliers - 1.0)))

    df["multiplier"] = multipliers[best]
    df["price_opt"] = df["adr"] * df["multiplier"]
    df["rev_base"] = revenue[:, base_idx]
    df["rev_opt"] = revenue[np.arange(len(df)), best]
    df["sold_base"] = expected_sold(d0[:, 0], sig[:, 0], cap[:, 0])
    df["sold_opt"] = expected_sold(d0[:, 0] * df["multiplier"].to_numpy() ** elasticity, sig[:, 0], cap[:, 0])
    df["elasticity"] = elasticity
    return df


def summarise(opt: pd.DataFrame) -> pd.DataFrame:
    g = opt.groupby("hotel")
    out = pd.DataFrame({
        "nights": g.size(),
        "revenue_base": g["rev_base"].sum(),
        "revenue_opt": g["rev_opt"].sum(),
        "occupancy_base": g["sold_base"].mean(),
        "occupancy_opt": g["sold_opt"].mean(),
        "share_raised": g["multiplier"].apply(lambda s: (s > 1).mean()),
        "share_lowered": g["multiplier"].apply(lambda s: (s < 1).mean()),
        "avg_multiplier": g["multiplier"].mean(),
    })
    out["uplift_pct"] = 100 * (out["revenue_opt"] / out["revenue_base"] - 1)
    return out.reset_index()
