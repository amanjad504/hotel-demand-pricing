"""Static figures for the README (light theme, fixed categorical order)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Categorical slots in fixed order; ink and chrome colours.
SERIES = ["#257de0", "#f47230", "#00b894"]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
HOTEL_COLOR = {"City Hotel": SERIES[0], "Resort Hotel": SERIES[1]}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS,
    "axes.titlecolor": INK,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "lines.linewidth": 2,
    "legend.frameon": False,
    "legend.labelcolor": INK_2,
    "figure.facecolor": "white",
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def occupancy_and_rate(occ: pd.DataFrame, capacity: dict, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
    for j, hotel in enumerate(["City Hotel", "Resort Hotel"]):
        s = occ[occ["hotel"] == hotel].set_index("stay_date")
        c = HOTEL_COLOR[hotel]
        ax = axes[0, j]
        ax.plot(s["rooms"].rolling(7, center=True).mean(), color=c)
        ax.axhline(capacity[hotel], color=INK_2, lw=1, ls="--")
        ax.text(s.index[5], capacity[hotel] + 4, f"capacity ≈ {capacity[hotel]:.0f}", color=INK_2, fontsize=9)
        ax.set_title(f"{hotel} · rooms sold per night (7-day avg)")
        ax.set_ylim(0, capacity[hotel] * 1.15)
        ax = axes[1, j]
        ax.plot(s["adr"].rolling(7, center=True).mean(), color=c)
        ax.set_title(f"{hotel} · average daily rate, € (7-day avg)")
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.tight_layout()
    _save(fig, path)


def booking_curve(curve: pd.DataFrame, path: Path) -> None:
    """curve: index = days before arrival, columns = hotels, values = OTB / final."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for hotel in curve.columns:
        ax.plot(curve.index, 100 * curve[hotel], color=HOTEL_COLOR[hotel], label=hotel)
        left = curve.index.max()
        ax.text(left - 2, 100 * curve[hotel].loc[left] + (2 if hotel == "Resort Hotel" else -4),
                hotel, color=INK, fontsize=9)
    ax.set_xlim(curve.index.max(), 0)
    ax.set_ylim(0, 105)
    ax.set_xlabel("days before arrival")
    ax.set_ylabel("% of final rooms already on the books")
    ax.set_title("Booking curve: how demand builds up before each night")
    ax.legend(loc="lower right")
    _save(fig, path)


def forecast_accuracy(results: pd.DataFrame, path: Path) -> None:
    labels = {"seasonal_avg": "Seasonal average", "additive_pickup": "Additive pickup", "lightgbm": "LightGBM (this project)"}
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (m, lab) in enumerate(labels.items()):
        r = results[results["model"] == m]
        ax.plot(r["lead"], 100 * r["WAPE"], color=SERIES[i], marker="o", ms=6, label=lab,
                markeredgecolor="white", markeredgewidth=1.5)
        ax.text(r["lead"].iloc[-1] + 1.5, 100 * r["WAPE"].iloc[-1], lab, color=INK, fontsize=9, va="center")
    ax.set_xlim(0, 80)
    ax.set_xticks(results["lead"].unique())
    ax.set_xlabel("forecast made this many days before the night")
    ax.set_ylabel("WAPE, % (lower is better)")
    ax.set_ylim(bottom=0)
    ax.set_title("Forecast error on 2017 (out-of-sample)")
    ax.legend(loc="upper left")
    _save(fig, path)


def forecast_vs_actual(pred: pd.DataFrame, hotel: str, lead: int, capacity: float, path: Path) -> None:
    s = pred[pred["hotel"] == hotel].set_index("stay_date")
    fig, ax = plt.subplots(figsize=(11, 4))
    lo, hi = s["lgb_lo"].clip(lower=0), s["lgb_hi"].clip(upper=capacity)  # can't sell past capacity
    ax.fill_between(s.index, lo, hi, color=SERIES[0], alpha=0.15, lw=0, label="80% interval")
    ax.plot(s["rooms"], color=INK_2, lw=1.2, label="actual rooms sold")
    ax.plot(s["lightgbm"], color=SERIES[0], lw=1.6, label=f"forecast ({lead} days ahead)")
    ax.set_title(f"{hotel}: forecast vs actual, Jan–Aug 2017")
    ax.set_ylabel("rooms")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.legend(loc="lower right", ncols=3)
    _save(fig, path)


def cancellation_diagnostics(test: pd.DataFrame, importance: pd.Series, path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.2]})
    bins = np.linspace(0, 1, 11)
    t = test.assign(bin=pd.cut(test["p_cancel"], bins, include_lowest=True))
    cal = t.groupby("bin", observed=True).agg(pred=("p_cancel", "mean"), obs=("is_canceled", "mean"))
    ax1.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--")
    ax1.plot(cal["pred"], cal["obs"], color=SERIES[0], marker="o", ms=6, markeredgecolor="white", markeredgewidth=1.5)
    ax1.set_xlabel("predicted cancellation probability")
    ax1.set_ylabel("observed cancellation rate")
    ax1.set_title("Calibration on 2017 bookings")
    ax1.set_xlim(0, 1), ax1.set_ylim(0, 1)
    ax1.text(0.55, 0.12, "dashed = perfect calibration", color=INK_2, fontsize=9)

    imp = (importance / importance.sum()).head(10)[::-1]
    ax2.barh(imp.index, 100 * imp.values, color=SERIES[0], height=0.6)
    ax2.set_xlabel("share of total gain, %")
    ax2.set_title("Top drivers of cancellation (LightGBM)")
    ax2.grid(axis="x"), ax2.grid(axis="y", visible=False)
    ax2.set_axisbelow(True)
    fig.tight_layout()
    _save(fig, path)


def pricing_by_month(opt_all: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    scenarios = sorted(opt_all["elasticity"].unique(), reverse=True)
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug"]
    for ax, hotel in zip(axes, ["City Hotel", "Resort Hotel"]):
        s = opt_all[opt_all["hotel"] == hotel]
        for i, e in enumerate(scenarios):
            g = s[s["elasticity"] == e].groupby(s["stay_date"].dt.month)["multiplier"].mean()
            ax.plot(g.index, 100 * (g - 1), color=SERIES[i], marker="o", ms=6,
                    markeredgecolor="white", markeredgewidth=1.5, label=f"elasticity {e}")
        ax.axhline(0, color=AXIS, lw=1)
        ax.set_xticks(range(1, 9), months)
        ax.set_title(f"{hotel}: recommended price change vs actual")
    axes[0].set_ylabel("average price change, %")
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    _save(fig, path)
