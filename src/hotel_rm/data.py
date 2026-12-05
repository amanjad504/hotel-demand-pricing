"""Loading, cleaning and reshaping the hotel booking data.

The raw file has one row per booking. Revenue management works per *stay night*,
so we expand every booking into the nights it occupies and derive:

* final occupancy per hotel and night (rooms actually sold, cancellations removed)
* "on the books" (OTB) counts: how many rooms were reserved for a night as of
  ``lead`` days before it, which is what a revenue manager sees when pricing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "hotels.csv"

MONTHS = {
    m: i
    for i, m in enumerate(
        [
            "January", "February", "March", "April", "May", "June", "July",
            "August", "September", "October", "November", "December",
        ],
        start=1,
    )
}

# First and last arrival dates in the data. Stay nights outside this window are
# only partially observed, so daily series are cut to it.
FIRST_NIGHT = pd.Timestamp("2015-07-01")
LAST_NIGHT = pd.Timestamp("2017-08-31")


def load_bookings(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV and return cleaned, booking-level data."""
    df = pd.read_csv(path)
    return clean_bookings(df)


def clean_bookings(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["arrival_date"] = pd.to_datetime(
        dict(
            year=df["arrival_date_year"],
            month=df["arrival_date_month"].map(MONTHS),
            day=df["arrival_date_day_of_month"],
        )
    )
    df["booking_date"] = df["arrival_date"] - pd.to_timedelta(df["lead_time"], unit="D")
    df["nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["guests"] = df["adults"] + df["children"].fillna(0) + df["babies"]

    status_date = pd.to_datetime(df["reservation_status_date"])
    # For cancelled bookings (incl. no-shows) the status date is when they cancelled.
    df["cancel_date"] = status_date.where(df["is_canceled"] == 1)
    # Cancellation can't be recorded before the booking was made.
    bad = df["cancel_date"].notna() & (df["cancel_date"] < df["booking_date"])
    df.loc[bad, "cancel_date"] = df.loc[bad, "booking_date"]

    keep = (
        (df["nights"] > 0)  # day-use rows occupy no night
        & (df["guests"] > 0)
        & (df["adr"] >= 0)
        & (df["adr"] < 1000)  # one obvious data-entry outlier
    )
    df = df.loc[keep].reset_index(drop=True)
    df["booking_id"] = np.arange(len(df))
    return df


def expand_to_nights(bookings: pd.DataFrame) -> pd.DataFrame:
    """One row per (booking, stay night)."""
    b = bookings[
        ["booking_id", "hotel", "arrival_date", "booking_date", "cancel_date",
         "is_canceled", "nights", "adr", "market_segment"]
    ]
    rep = b.loc[b.index.repeat(b["nights"])].copy()
    offset = rep.groupby("booking_id").cumcount()
    rep["stay_date"] = rep["arrival_date"] + pd.to_timedelta(offset, unit="D")
    rep = rep[(rep["stay_date"] >= FIRST_NIGHT) & (rep["stay_date"] <= LAST_NIGHT)]
    return rep.drop(columns="nights").reset_index(drop=True)


def daily_occupancy(nights: pd.DataFrame) -> pd.DataFrame:
    """Rooms sold and average daily rate per hotel and night (cancellations removed)."""
    sold = nights[nights["is_canceled"] == 0]
    out = (
        sold.groupby(["hotel", "stay_date"])
        .agg(rooms=("booking_id", "size"), revenue=("adr", "sum"))
        .reset_index()
    )
    out["adr"] = out["revenue"] / out["rooms"]
    # Make the calendar complete (nights with zero rooms sold stay in the series).
    full = pd.MultiIndex.from_product(
        [out["hotel"].unique(), pd.date_range(FIRST_NIGHT, LAST_NIGHT)],
        names=["hotel", "stay_date"],
    )
    out = out.set_index(["hotel", "stay_date"]).reindex(full).reset_index()
    out[["rooms", "revenue"]] = out[["rooms", "revenue"]].fillna(0)
    return out


def on_the_books(nights: pd.DataFrame, lead: int) -> pd.Series:
    """Rooms reserved for each (hotel, night) as of ``lead`` days before that night.

    A reservation counts if it was made on or before the snapshot date and was not
    cancelled by then (cancelled later, or never).
    """
    snapshot = nights["stay_date"] - pd.Timedelta(days=lead)
    booked = nights["booking_date"] <= snapshot
    alive = nights["cancel_date"].isna() | (nights["cancel_date"] > snapshot)
    otb = (
        nights[booked & alive]
        .groupby(["hotel", "stay_date"])
        .size()
        .rename(f"otb_{lead}")
    )
    return otb
