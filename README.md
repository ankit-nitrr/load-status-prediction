# 🌍 AirSense AI: Air Quality Forecasting & Analytics Platform
### *An End-to-End Time Series Forecasting Project — Delhi NCR Hourly AQI Data*

![Python](https://img.shields.io/badge/Python-Data%20Science-3776AB?style=flat-square&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Wrangling-150458?style=flat-square&logo=pandas&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost%20%2B%20Random%20Forest-2E8B57?style=flat-square)
![Statsmodels](https://img.shields.io/badge/Statsmodels-SARIMA%20%2F%20ADF%20%2F%20STL-8A2BE2?style=flat-square)
![Status](https://img.shields.io/badge/Project-Complete-brightgreen?style=flat-square)

> A complete AQI forecasting pipeline built on ~200,000+ hourly observations from Delhi NCR monitoring stations — from raw sensor data to a **24-hour-ahead AQI forecast** with an automated health-advisory layer that translates predictions into mask, activity, and GRAP-stage guidance.

---

## 📌 Table of Contents
- [Problem Statement](#-problem-statement)
- [Project Architecture](#-project-architecture)
- [Tech Stack](#-tech-stack)
- [Dataset](#-dataset)
- [Project Workflow](#-project-workflow)
- [Model Comparison & Performance](#-model-comparison--performance)
- [24-Hour Forecast & Health Advisory](#-24-hour-forecast--health-advisory)
- [Key EDA Insights](#-key-eda-insights)
- [Repository Structure](#-repository-structure)
- [How to Reproduce This Project](#-how-to-reproduce-this-project)
- [Results & Recommendations](#-results--recommendations)
- [Future Improvements](#-future-improvements)
- [About Me](#-about-me)

---

## 🎯 Problem Statement

Delhi NCR consistently ranks among the most polluted urban regions in the world, and public-health decisions there run on lagging, reactive information. Government agencies (CPCB/DPCC) need:

1. **Early pollution warnings** — enough lead time to activate GRAP (Graded Response Action Plan) stages before an episode peaks.
2. **A quantified 24-hour AQI outlook** — not just "it's bad today," but hour-by-hour predicted values with a known error margin.
3. **A translation layer** — raw AQI numbers converted into mask guidance, outdoor-activity limits, and sensitive-group advisories that hospitals and citizens can actually act on.

This project builds that pipeline end-to-end: clean and engineer features from multi-station hourly sensor data, benchmark six forecasting models (from naive baselines to XGBoost and SARIMA), generate a recursive 24-hour forecast from the best performer, and feed it into a rule-based health-advisory engine.

---

## 🏗 Project Architecture

```mermaid
flowchart LR
    A[Raw Hourly Sensor Data<br/>delhi_ncr_aqi_dataset.csv] -->|Clean & Validate| B[Data Cleaning<br/>Interpolation, Outlier Checks]
    B --> C[EDA<br/>Diurnal, Seasonal, Spatial Patterns]
    C --> D[Feature Engineering<br/>Lags, Rolling Stats, Domain Ratios]
    D --> E[Time Series Diagnostics<br/>ADF, STL, ACF/PACF]
    E --> F["Model Training<br/>Naive · Seasonal Naive · MA<br/>Random Forest · XGBoost · SARIMA"]
    F --> G[Model Evaluation<br/>MAE / RMSE / MAPE / R² + Residuals]
    G --> H[Recursive 24h Forecast<br/>Best Model]
    H --> I[Health Advisory Engine<br/>CPCB Categories + GRAP Stage]
    G --> J[Feature Importance<br/>Driver Analysis]
```

**The flow in plain English:**
`Raw Data → Cleaning → EDA → Feature Engineering → Time Series Diagnostics → Model Training → Evaluation → 24h Forecast → Health Advisory`

---

## 🛠 Tech Stack

| Layer | Tool | Purpose |
|---|---|---|
| **Data Wrangling** | Pandas, NumPy | Cleaning, interpolation, feature engineering |
| **Visualization** | Matplotlib, Seaborn, Plotly | Static EDA plots + interactive charts |
| **Machine Learning** | Scikit-Learn, XGBoost | Random Forest & gradient-boosted regression |
| **Statistical Time Series** | Statsmodels | ADF test, STL decomposition, ACF/PACF, SARIMA |
| **Testing / Diagnostics** | SciPy | Statistical tests, Q-Q plots for residual analysis |
| **Environment** | Jupyter Notebook | Single end-to-end analysis notebook |

---

## 🗂 Dataset

| Property | Value |
|----------|-------|
| **Source** | Delhi NCR Air Quality Monitoring Stations |
| **Rows** | ~201,665 hourly observations |
| **Columns** | 25 features |
| **Time Span** | Multi-year hourly data |
| **Cities** | Delhi, Noida, Gurgaon, and other NCR cities |
| **Target Variable** | `aqi` (Air Quality Index) |

**Key attribute groups:**
- 🧪 **Pollutants:** PM2.5, PM10, NO₂, SO₂, CO, O₃
- 🌦 **Weather:** Temperature, Humidity, Wind Speed, Visibility
- 🕒 **Temporal:** Hour, Day, Month, Year, Season, Weekend flag
- 📍 **Spatial:** City, Station, Latitude, Longitude

---

## 🔄 Project Workflow

### 1️⃣ Data Cleaning
- Parsed and sorted datetimes **per station** (each sensor is an independent time series).
- Removed duplicate timestamp-station entries and fixed negative/invalid pollutant readings.
- Filled gaps with **time-aware linear interpolation** (not mean imputation — it would erase the temporal continuity the model relies on).
- Kept genuine severe-pollution outliers (AQI 400–500) rather than removing them — these are exactly the events the model needs to learn to predict.

### 2️⃣ Exploratory Data Analysis
- Found a strong **diurnal cycle** (AQI peaks during morning/evening rush hours, dips in the afternoon) and a **seasonal cycle** (Nov–Jan spikes from temperature inversion and crop-stubble burning).
- Confirmed **PM2.5 as the strongest correlate** of AQI, and that higher wind speed is associated with lower AQI (pollutant dispersion).

### 3️⃣ Feature Engineering
- Built lag features (AQI, PM2.5 at t-1, t-3, t-6, t-12, t-24) and rolling mean/std (3h–24h windows) — **all computed on `shift(1)` data** to prevent leaking the current target into its own predictors.
- Added domain ratios: PM2.5/PM10 (fine-particle proportion) and a Ventilation Index (Wind × Visibility).

### 4️⃣ Time Series Diagnostics
- Ran an **ADF test** for stationarity, an **STL decomposition** to separate trend/seasonality/residual, and **ACF/PACF** plots to select SARIMA orders.

### 5️⃣ Model Building & Evaluation
- Split chronologically (80/20) — never randomly, to avoid future-to-past leakage.
- Trained and compared six models: Naive Persistence, Seasonal Naive (24h), 24h Moving Average, Random Forest, XGBoost, and SARIMA(1,1,1)(1,1,1,7).
- Scored each on MAE, RMSE, MAPE, and R², then checked residuals for white-noise behavior.

### 6️⃣ Forecasting & Health Advisory
- Used the best model to generate a **recursive 24-hour AQI forecast**, feeding each hour's prediction back in as the next hour's lag feature.
- Mapped the forecast onto **CPCB AQI categories** to auto-generate mask, outdoor-activity, and GRAP-stage guidance.

---

## 🤖 Model Comparison & Performance

| Model | Type | Strengths |
|-------|------|-----------|
| Naive Persistence | Baseline | Minimum performance benchmark |
| Seasonal Naive (24h) | Baseline | Tests diurnal cycle predictive power |
| Moving Average (24h) | Baseline | Smooths short-term noise |
| Random Forest | ML | Non-linear feature interactions, no scaling needed |
| **XGBoost** | ML | Sequential error correction — typically best on tabular data |
| SARIMA(1,1,1)(1,1,1,7) | Statistical | Captures autocorrelation & weekly seasonality |

Model selection is judged against the **naive baseline first** — if a model can't beat simple persistence, it isn't adding value. Full metric tables (MAE/RMSE/MAPE/R²) and residual diagnostics are generated in Section 8 of the notebook.

---

## 🔮 24-Hour Forecast & Health Advisory

Based on CPCB AQI standards, every forecasted hour is auto-classified into an action tier:

| AQI Range | Category | Action |
|-----------|----------|--------|
| 0–50 | 🟢 Good | All outdoor activities safe |
| 51–100 | 🟡 Satisfactory | Sensitive groups limit prolonged exertion |
| 101–200 | 🟠 Moderate | N95 recommended for prolonged exposure |
| 201–300 | 🔴 Poor | Avoid outdoors, N95 mandatory |
| 301–400 | 🟣 Very Poor | Stay indoors, GRAP Stage III |
| 401–500 | ⚫ Severe | Health emergency, GRAP Stage IV |

---

## 🔍 Key EDA Insights

- 🕒 **Diurnal pattern:** AQI peaks during morning/evening rush hours, dips in the afternoon.
- ❄️ **Seasonal pattern:** Winter (Nov–Jan) shows significantly higher AQI due to temperature inversion and crop-stubble burning.
- 🧪 **PM2.5 dominance:** the strongest single pollutant correlate of AQI in Delhi NCR.
- 💨 **Wind dispersion:** higher wind speed is consistently associated with lower AQI.

---

## 📁 Repository Structure

```
AirSense-AI-AQI-Forecasting/
│
├── README.md                                    # You are here
├── requirements.txt                             # Python dependencies
├── delhi_ncr_aqi_dataset.csv                    # Raw dataset (~201,665 rows)
│
└── notebook/
    └── AirSense_AI_AQI_Forecasting_Concise.ipynb   # End-to-end notebook (cleaning → EDA →
                                                       # features → models → forecast → advisory)
```

---

## ⚙️ How to Reproduce This Project

### Option 1: Google Colab (Recommended)
1. Upload `AirSense_AI_AQI_Forecasting_Concise.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Upload `delhi_ncr_aqi_dataset.csv` when prompted (or uncomment the upload cell).
3. Run all cells sequentially (`Runtime → Run all`).

### Option 2: Local (Jupyter / VS Code)
```bash
pip install -r requirements.txt
jupyter notebook AirSense_AI_AQI_Forecasting_Concise.ipynb
```
Run top to bottom — later sections (models, forecast, health advisory) depend on the DataFrame and feature columns built earlier in the notebook.

---

## ✅ Results & Recommendations

| Finding | Recommended Action |
|---|---|
| AQI has a strong 24h diurnal cycle | Prioritize lag-24 and seasonal-naive features in any production model |
| Winter months show sharply elevated AQI | Pre-activate GRAP monitoring resources ahead of Nov–Jan each year |
| PM2.5 is the dominant AQI driver | Focus mitigation policy (traffic, construction dust, stubble burning) on PM2.5 sources |
| Wind speed strongly disperses pollution | Incorporate short-term wind forecasts into any real-time advisory system |
| XGBoost/Random Forest outperform naive baselines | Use ML models as the production forecaster, with SARIMA as a statistical cross-check |

---

## 🚀 Future Improvements

- Add **Diwali** and **crop-stubble-burning season** event flags as explicit features.
- Upgrade SARIMA to **SARIMAX** with exogenous weather variables.
- Implement **SHAP values** for feature-level, per-prediction explanations.
- Build a real-time **Streamlit / FastAPI** dashboard for deployment.
- Add **direct multi-step forecasting** (a separate model per horizon) to reduce recursive error compounding.

---

## 👤 About Me

This project was built as an end-to-end **Data Science / Time Series Forecasting portfolio project**, covering the full pipeline: **Data Cleaning → EDA → Feature Engineering → Time Series Diagnostics → Model Comparison → Forecasting → Health Advisory Rules** — with explicit attention to time-series-specific pitfalls (leakage-safe feature shifting, chronological splitting, per-station interpolation) throughout.

📚 **References:** [CPCB National Air Quality Index](https://cpcb.nic.in/AQI_India/) · [GRAP — Graded Response Action Plan](https://cpcb.nic.in/) · [WHO Air Quality Guidelines](https://www.who.int/news-room/fact-sheets/detail/ambient-(outdoor)-air-quality-and-health)

📧 **Feel free to connect with me for feedback, questions, or opportunities!**

⭐ If you found this project useful or interesting, consider giving it a star on GitHub!
