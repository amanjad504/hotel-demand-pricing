# Hotel Demand Forecasting & Dynamic Pricing

An end-to-end **hotel revenue-management** pipeline on public booking data:
forecast how many rooms will sell, predict which bookings will cancel, and
recommend a revenue-maximising nightly price under capacity and uncertainty.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-forecasting-02569B?style=flat)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-econometrics-4B8BBE?style=flat)
![tests](https://img.shields.io/badge/tests-pytest-0A9EDC?style=flat&logo=pytest&logoColor=white)

## Key results

All numbers are **out-of-sample**: models are trained on nights before 2017 and evaluated on Jan–Aug 2017.

| Component | Result |
|---|---|
| **Demand forecast** (30 days ahead) | **5.2% WAPE**, vs. 11.1% for the classic additive-pickup method and 11.2% for a seasonal average |
| **Demand forecast** (7 days ahead) | **3.3% WAPE**, with a calibrated 80% prediction interval (86% coverage) |
| **Cancellation model** | **ROC AUC 0.865** using only information known at booking time (no leakage) |
| **Dynamic pricing** | **+0.6% to +1.9% expected revenue** for elastic-demand scenarios. It discounts quiet winter nights by 10–15% and raises peak summer nights by 3–5%. |

## The problem

A hotel has a fixed number of rooms and each unsold night is lost forever. Every
day a revenue manager has to answer three questions for each future night:

1. **How many rooms will we sell?** (demand forecast)
2. **How many of today's bookings will actually show up?** (cancellations)
3. **What price maximises revenue?** (pricing under a capacity constraint)

This project builds each piece and connects them.

## Data

[Hotel Booking Demand](https://doi.org/10.1016/j.dib.2018.11.126) (Antonio, Almeida & Nunes, 2019, *Data in Brief*, CC BY 4.0):
119,390 bookings for a **city hotel** and a **resort hotel** in Portugal, arrivals Jul 2015 – Aug 2017.

Each booking is expanded into the **stay nights** it occupies (407k rows). From these we build:

* **final occupancy** per hotel and night, after removing cancellations
* **on-the-books (OTB) snapshots**: the rooms reserved for a night as of *L* days before it, which is exactly what a revenue manager sees when making decisions

![Occupancy and rate](reports/figures/occupancy_and_rate.png)

Both hotels are **capacity-constrained** for much of the year (City ≈ 226 rooms, Resort ≈ 187), and the Resort's rate is strongly seasonal. Those are the conditions where dynamic pricing pays off.

![Booking curve](reports/figures/booking_curve.png)

Resort guests book earlier. City Hotel demand builds up later and faster, so the last month matters more there.

## 1 · Demand forecasting

*"It is L days before night d. How many rooms will we finally sell?"*

| Model | Idea |
|---|---|
| Seasonal average | mean occupancy for the same hotel × month × weekday |
| Additive pickup | OTB(L) + average historical pickup by weekday. This is the industry-standard RM baseline. |
| **LightGBM** | OTB at L, L+7, L+14 and L+30 days (booking *pace*), calendar features, same night last year |

Prediction intervals use **split-conformal calibration** on the last 120 days of
the training period. Quantile regression was tried first and under-covered
(51–64% for a nominal 80%).

![Forecast accuracy](reports/figures/forecast_accuracy.png)

| Lead (days) | Seasonal avg | Additive pickup | **LightGBM** | 80% PI coverage |
|---:|---:|---:|---:|---:|
| 7 | 12.4% | 4.4% | **3.3%** | 86% |
| 14 | 12.2% | 6.8% | **4.4%** | 82% |
| 30 | 11.2% | 11.1% | **5.2%** | 92% |
| 60 | 11.1% | 17.1% | **6.3%** | 94% |

*(WAPE: weighted absolute percentage error, lower is better.)*

The pickup method is strong close to arrival but degrades quickly at longer
leads. LightGBM keeps its accuracy because it combines the booking pace with
seasonality and last year's pattern.

![Forecast vs actual](reports/figures/forecast_vs_actual.png)

## 2 · Cancellation model

Booking-level classifier (logistic regression baseline vs. LightGBM).

**Leakage control:** `reservation_status`, `assigned_room_type`, `booking_changes`
and `days_in_waiting_list` are only known *after* booking and are excluded.
Many public analyses of this dataset keep them and report AUC ≈ 0.95+. Those
scores are not achievable in production.

| Model | ROC AUC | PR AUC | Brier |
|---|---:|---:|---:|
| Base rate | 0.500 | 0.388 | 0.238 |
| Logistic regression | 0.853 | 0.811 | 0.152 |
| **LightGBM** | **0.865** | **0.822** | **0.152** |

![Cancellation diagnostics](reports/figures/cancellation.png)

**Findings**

* **Deposit type** dominates. Counter-intuitively, *non-refundable* bookings cancel ~99.8% of the time. This is a known quirk of this dataset (likely bulk or agency blocks), which is why domain sanity checks matter.
* **Drift:** the model *under-predicts* cancellations in 2017 because the cancellation rate rose versus 2015–16. In production this calls for recalibration on a rolling window and monitoring of calibration, not just AUC.

## 3 · Price elasticity: what the data can't tell you

Regressing log(rooms) on log(price) gives a **positive** slope, even with calendar fixed effects:

| Hotel | Naive | FE: weekday + month + year | FE: weekday + week + year |
|---|---:|---:|---:|
| City Hotel | +1.59 | +0.72 | +0.61 |
| Resort Hotel | +0.06 | −0.01 | −0.09 |

Higher prices don't *cause* more bookings. The hotel already raises prices on
nights it expects to be busy, so price responds to demand (simultaneity / endogeneity).
Without price experiments or a valid instrument, the causal elasticity **cannot
be identified** from this data.

So the pricing step treats elasticity as an **explicit scenario parameter**
(−0.8, −1.2, −1.6) instead of inventing a number. In a real deployment it
should come from controlled price tests.

## 4 · Dynamic pricing under capacity and uncertainty

For each night, 30 days ahead:

* demand at a price multiplier *m*: `D(m) = D₀ · mᵉ` (D₀ = LightGBM forecast at the current rate)
* rooms sold are capped at capacity C and demand is uncertain (σ from the conformal interval), so
  `Revenue(m) = m · p₀ · E[min(D, C)]`, using the closed-form expectation for a normal distribution
* the multiplier is searched within business guard-rails of **−15% to +20%**

![Pricing by month](reports/figures/pricing_by_month.png)

| Elasticity | Hotel | Expected revenue uplift | Nights raised | Nights lowered |
|---:|---|---:|---:|---:|
| −0.8 | City | +5.0% | 100% | 0% |
| −0.8 | Resort | +5.0% | 100% | 0% |
| −1.2 | City | +0.7% | 44% | 54% |
| −1.2 | Resort | +0.6% | 44% | 52% |
| −1.6 | City | +1.9% | 4% | 79% |
| −1.6 | Resort | +1.4% | 2% | 89% |

**How to read this**

* With **elastic demand** (−1.2, −1.6) the optimiser does classic revenue management: **discount quiet winter nights 10–15%** to fill rooms and **raise prices on capacity-constrained summer nights**.
* With **inelastic demand** (−0.8) raising prices always helps, so it hits the +20% guard-rail every night. That's a sign the constant-elasticity model ignores competitor response at large price moves, and why guard-rails exist.
* The uplift is an **expected-revenue estimate under the model**, not a measured outcome. The honest next step is an A/B price test.

## Limitations & next steps

* **Censored demand:** observed occupancy is capped at capacity, so true demand on sell-out nights is underestimated. Unconstraining it (e.g. EM / Kaplan-Meier methods) would sharpen peak-night pricing.
* **Elasticity** is assumed, not estimated. Price experiments, or competitor-rate data as an instrument, would fix this.
* **Revenue, not profit:** variable cost per occupied room is ignored, which flatters discounting.
* **Overbooking:** the cancellation model could drive a newsvendor-style overbooking limit. This is a natural next module.
* **2015 City Hotel data** is sparse in its first months (low occupancy), which looks like a data-coverage ramp rather than real demand.

## Project structure

```
src/hotel_rm/
  data.py          cleaning, stay-night expansion, on-the-books snapshots
  forecast.py      baselines, LightGBM, conformal intervals, backtest
  cancellation.py  leakage-free cancellation classifier
  elasticity.py    observational elasticity estimates (and why they fail)
  pricing.py       capacity-aware expected-revenue optimiser
  plots.py         figures
scripts/
  download_data.py fetch the public dataset
  run_pipeline.py  run everything, write reports/
reports/
  results.md       all result tables
  figures/         all charts above
tests/             unit tests for OTB logic and the optimiser
```

## How to run

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                  # install Python 3.12 + dependencies
uv run python scripts/download_data.py   # ~16 MB
uv run python scripts/run_pipeline.py    # ~1-2 minutes
uv run pytest                            # tests
```

---

*Author: [Aman Kumar](https://github.com/amanjad504) · [LinkedIn](https://www.linkedin.com/in/aman-kumar-3b8970147/)*
