import numpy as np
import pandas as pd
import pytest

from hotel_rm.data import on_the_books
from hotel_rm.pricing import expected_sold, optimise


def _nights(rows):
    df = pd.DataFrame(rows, columns=["hotel", "stay_date", "booking_date", "cancel_date"])
    for c in ["stay_date", "booking_date", "cancel_date"]:
        df[c] = pd.to_datetime(df[c])
    return df


def test_on_the_books_counts_only_live_reservations_at_snapshot():
    n = _nights([
        ("H", "2017-03-31", "2017-01-01", None),          # booked early, kept
        ("H", "2017-03-31", "2017-03-25", None),          # booked after the 30-day snapshot
        ("H", "2017-03-31", "2017-01-10", "2017-02-01"),  # cancelled before snapshot
        ("H", "2017-03-31", "2017-01-10", "2017-03-20"),  # cancelled after snapshot -> still on books
    ])
    otb = on_the_books(n, lead=30)  # snapshot = 2017-03-01
    assert otb.loc[("H", pd.Timestamp("2017-03-31"))] == 2


def test_expected_sold_limits():
    cap = np.array([100.0])
    # Far below capacity with tiny noise -> sells the mean.
    assert expected_sold(np.array([50.0]), np.array([0.01]), cap)[0] == pytest.approx(50.0)
    # Far above capacity -> sells out.
    assert expected_sold(np.array([500.0]), np.array([1.0]), cap)[0] == pytest.approx(100.0)
    # Uncertainty around capacity always costs some rooms.
    assert expected_sold(np.array([100.0]), np.array([10.0]), cap)[0] < 100.0


def test_optimiser_raises_price_when_demand_exceeds_capacity():
    nights = pd.DataFrame({
        "hotel": ["H", "H"],
        "stay_date": pd.to_datetime(["2017-08-01", "2017-01-10"]),
        "adr": [100.0, 100.0],
        "lightgbm": [150.0, 40.0],  # peak night vs. quiet night
        "sigma": [1.0, 1.0],
    })
    out = optimise(nights, elasticity=-1.5, capacity={"H": 100})
    peak, quiet = out.iloc[0], out.iloc[1]
    assert peak["multiplier"] > 1.0   # scarce rooms -> charge more
    assert quiet["multiplier"] < 1.0  # elastic demand, spare rooms -> discount
    assert (out["rev_opt"] >= out["rev_base"] - 1e-9).all()
