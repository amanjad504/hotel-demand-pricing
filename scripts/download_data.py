"""Download the public Hotel Booking Demand dataset into data/hotels.csv.

Source: Antonio, Almeida & Nunes (2019), "Hotel booking demand datasets",
Data in Brief 22, 41-49 (CC BY 4.0). Cleaned copy hosted by TidyTuesday.
"""

from pathlib import Path
from urllib.request import urlretrieve

URL = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/"
    "data/2020/2020-02-11/hotels.csv"
)
DEST = Path(__file__).resolve().parents[1] / "data" / "hotels.csv"


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        print(f"Already present: {DEST}")
        return
    print(f"Downloading {URL}")
    urlretrieve(URL, DEST)
    print(f"Saved to {DEST} ({DEST.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
