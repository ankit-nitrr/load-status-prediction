# 🌫️ AirSense AI — AQI Time Series Forecasting (Delhi NCR)
### *An End-to-End Time Series Forecasting Project — Python • XGBoost • Time Series Feature Engineering*

![Python](https://img.shields.io/badge/Python-Data%20Science-3776AB?style=flat-square&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost%20Regressor-2E8B57?style=flat-square)
![Pandas](https://img.shields.io/badge/Pandas-Time%20Series-150458?style=flat-square&logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Project-Complete-brightgreen?style=flat-square)

> A time series forecasting pipeline that takes raw, irregularly-sampled Delhi NCR air quality data, engineers leak-free lag/rolling/calendar features, and forecasts the **next 24 hours of AQI** using XGBoost — benchmarked against a seasonal-naive baseline rather than assumed to be "good" in isolation.

---

## 📌 Table of Contents
- [Problem Statement](#-problem-statement)
- [Project Architecture](#-project-architecture)
- [Tech Stack](#-tech-stack)
- [Dataset](#-dataset)
- [Project Workflow](#-project-workflow)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Feature Engineering](#-feature-engineering)
- [Modeling & Evaluation](#-modeling--evaluation)
- [Next 24-Hour Forecast](#-next-24-hour-forecast)
- [Key Insights](#-key-insights)
- [Repository Structure](#-repository-structure)
- [How to Reproduce This Project](#-how-to-reproduce-this-project)
- [Future Improvements](#-future-improvements)
- [About Me](#-about-me)

---

## 🎯 Problem Statement

Delhi NCR consistently records some of the worst air quality in the world, and reactive monitoring isn't enough — residents, authorities, and health systems need to know **what AQI is coming next**, not just what it was yesterday. This project answers:

1. **Does AQI actually follow a predictable temporal pattern** — by season, month, and time of day — or is it effectively noise?
2. **Can a model that only knows AQI's own history and calendar position beat a naive "same time yesterday" guess?**
3. **What will AQI look like over the next 24 hours** for a given monitoring station, given only what's knowable at forecast time?

The approach: load and audit the raw station-level data, engineer strictly **leak-free** lag/rolling/calendar features, split the data **chronologically** (never randomly), and compare a seasonal-naive baseline against an **XGBoost regressor** — then use the winning model to recursively forecast the next day.

---

## 🏗 Project Architecture

```mermaid
flowchart LR
    A[Raw AQI Dataset<br/>delhi_ncr_aqi_dataset.xls] -->|Load & Audit| B[Frequency Check<br/>actual reading gaps, not assumed]
    B -->|Clean| C[Invalid Value Fixes<br/>+ Interpolation on Exogenous Cols Only]
    C --> D[EDA<br/>Trend, Seasonality, Correlation]
    C --> E[Single-Station Time Series<br/>ts]
    E --> F[Lag / Rolling / Calendar<br/>Feature Engineering]
    F --> G[Chronological<br/>80/20 Split]
    G --> H[Seasonal-Naive Baseline]
    G --> I[XGBoost Regressor]
    H --> J[MAE / RMSE / R² Comparison]
    I --> J
    I --> K[Recursive 24-Hour<br/>Forecast]
    J --> L[Key Insights]
    K --> L
```

**The flow in plain English:**
`Raw Data → Frequency Audit → Cleaning (target vs. exogenous handled differently) → EDA → Leak-Free Feature Engineering → Chronological Split → Baseline vs. XGBoost → Evaluation → Recursive Forecast → Insights`

---

## 🛠 Tech Stack

| Layer | Tool | Purpose |
|---|---|---|
| **Data Handling** | `pandas`, `numpy` | Loading, cleaning, resampling, feature engineering |
| **Visualization** | `matplotlib`, `seaborn` | Trend plots, seasonality breakdowns, actual-vs-predicted charts |
| **Modeling** | `xgboost` (`XGBRegressor`) | Gradient-boosted regression for AQI forecasting |
| **Evaluation** | `scikit-learn` (`metrics`) | MAE, RMSE, R² scoring |
| **Environment** | Jupyter Notebook | Exploration, iteration, and narrative documentation |

---

## 🗂 Dataset

The raw dataset (`delhi_ncr_aqi_dataset.xls`) contains **65,535 station-level readings** across **23 stations** in **5 cities**, spanning **Jan 2020 → Dec 2021**.

| Attribute | Detail |
|---|---|
| **Rows** | 65,535 |
| **Stations** | 23 |
| **Cities** | 5 |
| **Time Coverage** | 2020-01-01 → 2021-12-13 |
| **Actual Sampling Frequency** | ~6 hours (4 readings/day) — **verified from the data, not assumed hourly** |

**Key attribute groups:**
- 🕒 **Time:** `datetime`, `hour`, `month`, `station`, `city`
- 🌫️ **Pollutants:** `pm25`, `pm10`, `no2`, `so2`, `co`, `o3`
- 🌤️ **Weather:** `temperature`, `humidity`, `wind_speed`, `visibility`
- 🎯 **Target:** `aqi`

---

## 🔄 Project Workflow

### 1️⃣ Data Loading, Auditing & Cleaning
- Loaded the raw Excel file and converted `datetime` to a proper timestamp, sorting and de-duplicating on `(station, datetime)`.
- **Measured the actual gap between consecutive readings** for the busiest station instead of assuming an hourly cadence — this surfaced a true frequency of **~6 hours (4 readings/day)**, which later drives the seasonal-lag and forecast-horizon logic instead of a hardcoded "24."
- Invalid negative pollutant values were set to `NaN`; AQI itself was clipped to a valid `[0, 500]` range.
- **Target vs. exogenous columns were treated differently on purpose:** pollutant/weather columns were linearly interpolated *per station* to fill small gaps, but rows with a missing **AQI target were dropped outright** — no interpolated or future value is ever used to fabricate a label.
- Selected a single, high-volume station (**Anand Vihar, Delhi** — 2,852 readings) to build a continuous forecasting series, while the EDA above still draws on the full multi-station dataset.

### 2️⃣ Exploratory Data Analysis
- Confirmed AQI has real temporal structure — not noise — before committing to a lag/rolling feature strategy.
- Checked the AQI trend over time, monthly seasonality, time-of-day pattern (using the station's *actual* reading slots), and the PM2.5–AQI relationship.

### 3️⃣ Leak-Free Feature Engineering
- Built `aqi_lag_1` (previous reading), `aqi_lag_seasonal` (same time-slot, previous day), and `aqi_rolling_mean` (trailing rolling average) — **all shifted** so no future value ever leaks into a training row.
- Added calendar features: `hour`, `day_of_week_num`, `month`, `is_weekend`.
- Deliberately **excluded PM2.5 and weather** from the feature set, since their future values are just as unknown as AQI's at forecast time — using them would make the model unusable in a real forecasting scenario.
- Dropped the small number of "warm-up" rows that lag/rolling windows can't fill.

### 4️⃣ Chronological Train/Test Split
- Split **80/20 by time order**, not randomly — a random split would let the model "see" future readings during training, silently inflating performance.

### 5️⃣ Modeling & Evaluation
- **Seasonal Naive baseline:** predicts `AQI[t] = AQI[t − seasonal_lag]` — "same time slot yesterday," using the station's *real* reporting frequency as the seasonal period, not a generic 24-hour assumption.
- **XGBoost Regressor:** sensible default hyperparameters, no tuning — evaluated on the same held-out chronological test set.
- Compared both on **MAE, RMSE, and R²**.

### 6️⃣ Recursive 24-Hour Forecast
- Forecasted forward step-by-step: predict the next reading, feed it back into the lag features, repeat for the station's actual daily reading count (= the next 24 hours).
- Calendar features are recalculated for each real future timestamp rather than held fixed, and each prediction is clipped to the valid `[0, 500]` AQI range.

---

## 📊 Exploratory Data Analysis

Four diagnostic views were used to justify the modeling approach:
1. **AQI trend over time** — full time series across all stations.
2. **AQI by month** — checks for seasonal (e.g. winter pollution spike) patterns.
3. **AQI by reading time-of-day** — uses the station's *actual* reporting hours, not assumed 24-hour granularity.
4. **PM2.5 vs. AQI scatter** — tests the strength of the pollutant–AQI relationship.

**Result:** November was the worst month, and PM2.5 correlated strongly with AQI (**r = 0.79**) — the strongest relationship found in EDA, confirming AQI is temporally structured and pollutant-driven rather than random.

---

## 🧮 Feature Engineering

| Feature | Description |
|---|---|
| `hour` | Reading hour (calendar) |
| `day_of_week_num` | Day of week (0–6) |
| `month` | Calendar month |
| `is_weekend` | Binary weekend flag |
| `aqi_lag_1` | AQI at the previous reading |
| `aqi_lag_seasonal` | AQI at the same time slot, one day prior |
| `aqi_rolling_mean` | Trailing rolling average of AQI (shifted to avoid leakage) |

**Final dataset:** 2,848 rows (4 warm-up rows dropped) for the Anand Vihar station.

---

## 🤖 Modeling & Evaluation

**Algorithms compared:** Seasonal Naive (baseline) vs. XGBoost Regressor (`n_estimators=200`, `max_depth=5`, `learning_rate=0.05`)
**Target Variable:** `aqi`
**Train/Test Split:** 80/20, **chronological** (Train: 2020-01-02 → 2021-07-24 · Test: 2021-07-24 → 2021-12-13)

### Model Performance

| Model | MAE | RMSE | R² |
|---|---|---|---|
| **XGBoost** | **19.03** | **28.74** | **0.9783** |
| Seasonal Naive | 24.18 | 42.63 | 0.9523 |

**XGBoost beat the seasonal-naive baseline by 21.3% on MAE (19.03 vs. 24.18)** — a meaningful, verified lift over "just guess yesterday's value," not just a marginal statistical edge.

---

## 🔮 Next 24-Hour Forecast

Using recursive forecasting (predict → feed back into lag features → repeat), the model projected the next **4 readings** (= 24 hours at this station's actual frequency) for Anand Vihar, Delhi:

| Datetime | Predicted AQI |
|---|---|
| 2021-12-14 06:00 | 498.8 |
| 2021-12-14 12:00 | 493.6 |
| 2021-12-14 18:00 | 500.0 |
| 2021-12-14 23:00 | 500.0 |

The forecast pins near the top of the valid AQI range (**500 = clipped ceiling**) for this specific late-2021 window at this station — consistent with the severe winter pollution pattern already surfaced in EDA.

---

## 🔍 Key Insights

- 📅 **AQI has clear temporal structure:** it varies by month (winter highest) and across the station's 4 daily reading slots — not random noise.
- 🌫️ **PM2.5 is strongly correlated with AQI (r = 0.79)** — the strongest relationship found in EDA.
- 🏆 **`aqi_lag_seasonal` is XGBoost's most important feature** — historical AQI drives the forecast more than calendar position alone.
- 📈 **XGBoost beat the seasonal-naive baseline by 21.3% on MAE** (19.03 vs. 24.18), justifying the extra modeling complexity over a simple rule-based guess.

---

## 📁 Repository Structure

```
AirSense-AI-AQI-Forecasting/
│
├── README.md                                   # You are here
├── delhi_ncr_aqi_dataset.xls                   # Raw source data (65,535 station-level readings)
│
└── notebook/
    └── AirSense_AI_AQI_Forecasting.ipynb       # Cleaning, EDA, feature engineering, modeling, forecast, insights
```

> 💡 The `notebook/` folder above is a suggested structure — organizing your repo this way before pushing to GitHub instantly makes it look more professional and easier to navigate.

---

## ⚙️ How to Reproduce This Project

1. **Install dependencies**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost openpyxl xlrd
   ```
2. **Update the data path**
   - The notebook loads the dataset from a local path (`delhi_ncr_aqi_dataset.xls`). Update this to point to your own copy of the file.
3. **Run the notebook**
   ```bash
   jupyter notebook AirSense_AI_AQI_Forecasting.ipynb
   ```
   - Run all cells top to bottom: data loading & cleaning → EDA → feature engineering → chronological split → baseline vs. XGBoost → evaluation → recursive 24-hour forecast → insights.
4. **Swap the station (optional)**
   - The pipeline currently forecasts for the station with the most readings (`sample_station`). Change this to any other `station` value in the dataset to forecast a different location.

---

## 🚀 Future Improvements

- Extend from single-station to a **multi-station / multi-city model**, using station and city as categorical features rather than filtering down to one location.
- Add **prediction intervals** (e.g. via quantile regression or conformal prediction) instead of point forecasts, since AQI extremes carry real health-decision consequences.
- Hyperparameter-tune the XGBoost model (currently using sensible defaults, no tuning) via time-series-aware cross-validation.
- Incorporate weather **forecast** data (not just historical) as an exogenous input, since real weather forecasts — unlike future AQI — are actually available at prediction time.
- Deploy the model as a lightweight API/dashboard for real-time next-24-hour AQI forecasting.

---

## 👤 About Me

This project was built end-to-end as a **Data Science / Time Series Forecasting portfolio project**, covering the full pipeline: **data auditing → leak-free feature engineering → chronological validation → baseline benchmarking → recursive forecasting → insight narrative** — with explicit care taken to avoid the two most common time-series mistakes: random train/test splitting and feature leakage from future values.

📧 **Feel free to connect with me for feedback, questions, or opportunities!**

⭐ If you found this project useful or interesting, consider giving it a star on GitHub!
