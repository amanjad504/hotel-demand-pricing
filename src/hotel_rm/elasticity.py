"""Price elasticity: what the observational data can and cannot tell us.

Regressing log(rooms) on log(price) gives a *positive* slope, even with
calendar fixed effects: the hotel already raises prices on nights it expects to
be busy, so price is driven by demand rather than the other way round
(simultaneity / endogeneity). With no instrument or price experiment in the
data, the causal elasticity is not identified.

So the pricing step treats elasticity as an explicit scenario parameter and
reports results across a plausible range instead of pretending to know it.
In production this number should come from controlled price tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ELASTICITY_SCENARIOS = [-0.8, -1.2, -1.6]


def observational_estimates(bookings: pd.DataFrame) -> pd.DataFrame:
    """Naive and fixed-effects log-log slopes per hotel (daily arrivals vs. mean ADR)."""
    b = bookings[(bookings["adr"] > 0) & (bookings["is_canceled"] == 0)]
    g = (
        b.groupby(["hotel", "arrival_date"])
        .agg(q=("booking_id", "size"), p=("adr", "mean"))
        .reset_index()
    )
    g["lq"], g["lp"] = np.log(g["q"]), np.log(g["p"])
    g["dow"] = g["arrival_date"].dt.day_of_week
    g["month"] = g["arrival_date"].dt.month
    g["week"] = g["arrival_date"].dt.isocalendar().week.astype(int)
    g["year"] = g["arrival_date"].dt.year

    specs = {
        "naive": "lq ~ lp",
        "FE: weekday + month + year": "lq ~ lp + C(dow) + C(month) + C(year)",
        "FE: weekday + week-of-year + year": "lq ~ lp + C(dow) + C(week) + C(year)",
    }
    rows = []
    for hotel, s in g.groupby("hotel"):
        for name, f in specs.items():
            m = smf.ols(f, s).fit(cov_type="HC1")
            rows.append({
                "hotel": hotel, "specification": name,
                "elasticity": m.params["lp"], "std_err": m.bse["lp"],
            })
    return pd.DataFrame(rows)
