# 🌍 AirSense AI: Air Quality Forecasting & Analytics Platform

### *An End-to-End Time Series Forecasting Project --- Delhi NCR AQI Data*

![Python](https://img.shields.io/badge/Python-Data%20Science-3776AB?style=flat-square&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Wrangling-150458?style=flat-square&logo=pandas&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-2E8B57?style=flat-square)
![Time
Series](https://img.shields.io/badge/Analysis-Time%20Series-8A2BE2?style=flat-square)
![Status](https://img.shields.io/badge/Project-Complete-brightgreen?style=flat-square)

> A leakage-safe AQI forecasting pipeline built on 65,535 Delhi NCR
> air-quality observations across 23 monitoring stations and 5 cities
> --- from data cleaning and temporal EDA to lag/rolling feature
> engineering, chronological validation, XGBoost forecasting, and a
> recursive next-24-hour AQI forecast.

------------------------------------------------------------------------

## 📌 Table of Contents

-   [Problem Statement](#-problem-statement)
-   [Project Architecture](#-project-architecture)
-   [Tech Stack](#-tech-stack)
-   [Dataset](#-dataset)
-   [Project Workflow](#-project-workflow)
-   [Model Comparison & Performance](#-model-comparison--performance)
-   [24-Hour Forecast](#-24-hour-forecast)
-   [Key EDA & Modeling Insights](#-key-eda--modeling-insights)
-   [Repository Structure](#-repository-structure)
-   [How to Reproduce This Project](#-how-to-reproduce-this-project)
-   [Results & Recommendations](#-results--recommendations)
-   [Future Improvements](#-future-improvements)
-   [About Me](#-about-me)

------------------------------------------------------------------------

## 🎯 Problem Statement

AQI is strongly influenced by recent pollution levels and recurring
temporal patterns. A useful forecasting system should therefore answer a
practical question:

> **Given historical AQI observations, can we predict the next 24-hour
> AQI pattern for a monitoring station?**

This project focuses on building a technically correct time-series
forecasting pipeline that:

1.  **Cleans and validates air-quality observations** without
    fabricating target values.
2.  **Identifies temporal structure** such as monthly and time-of-day
    variation.
3.  **Creates leakage-safe historical features** such as previous
    observations, previous-day same-slot AQI, and rolling AQI averages.
4.  **Uses chronological train/test validation** so future observations
    never enter model training.
5.  **Compares a seasonal baseline with XGBoost** and evaluates
    performance using MAE, RMSE, and R².
6.  **Generates a recursive next-24-hour AQI forecast** using the actual
    reporting frequency of the selected station.

------------------------------------------------------------------------

## 🏗 Project Architecture

``` mermaid
flowchart LR
    A[Raw AQI Data<br/>Delhi NCR Stations] -->|Clean & Validate| B[Data Cleaning<br/>Datetime, Duplicates, Invalid Values]
    B --> C[EDA<br/>Trend, Month, Time-of-Day, PM2.5]
    C --> D[Feature Engineering<br/>Lag + Seasonal Lag + Rolling Mean]
    D --> E[Chronological Split<br/>80% Train / 20% Test]
    E --> F["Model Training<br/>Seasonal Naive · XGBoost"]
    F --> G[Evaluation<br/>MAE / RMSE / R²]
    G --> H[Recursive Next-24h Forecast]
    G --> I[Feature Importance<br/>Driver Analysis]
```

**The flow in plain English:**

`Raw Data → Cleaning → EDA → Time-Series Features → Chronological Split → Baseline & XGBoost → Evaluation → Next-24h Forecast → Insights`

------------------------------------------------------------------------

## 🛠 Tech Stack

  -----------------------------------------------------------------------
  Layer                   Tool                    Purpose
  ----------------------- ----------------------- -----------------------
  **Data Wrangling**      Pandas, NumPy           Cleaning, datetime
                                                  handling,
                                                  interpolation, feature
                                                  engineering

  **Visualization**       Matplotlib, Seaborn     Temporal EDA and
                                                  model-result
                                                  visualization

  **Machine Learning**    XGBoost                 AQI regression
                                                  forecasting

  **Evaluation**          Scikit-Learn            MAE, RMSE and R²
                                                  metrics

  **Environment**         Jupyter Notebook        End-to-end analysis and
                                                  forecasting workflow
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 🗂 Dataset

  -----------------------------------------------------------------------
  Property                                  Value
  ----------------------------------------- -----------------------------
  **Source**                                Delhi NCR Air Quality
                                            Monitoring Stations

  **Rows**                                  65,535 observations

  **Stations**                              23

  **Cities**                                5

  **Time Span**                             2020-01-01 06:00:00 →
                                            2021-12-13 23:00:00

  **Forecasting Station**                   Anand Vihar, Delhi

  **Forecasting Observations**              2,852 readings before feature
                                            warm-up

  **Target Variable**                       `aqi` (Air Quality Index)

  **Actual Sampling Frequency**             Approximately 4 readings/day
                                            (median gap = 6 hours)
  -----------------------------------------------------------------------

### Key attribute groups:

-   🧪 **Pollutants:** PM2.5, PM10, NO₂, SO₂, CO, O₃
-   🌦 **Weather:** Temperature, Humidity, Wind Speed, Visibility
-   🕒 **Temporal:** Datetime, hour, month, day of week, weekend flag
-   📍 **Spatial:** City, Station

> **Important:** The dataset is **not hourly** at the selected
> forecasting station. It contains approximately four reading slots per
> day. Therefore, the project defines the "next 24 hours" as the next
> four actual observation slots rather than inventing hourly
> observations.

------------------------------------------------------------------------

## 🔄 Project Workflow

### 1️⃣ Data Cleaning

-   Parsed `datetime` and sorted observations by **station and time**.
-   Removed duplicate station-timestamp records.
-   Converted negative pollutant readings into missing values.
-   Clipped AQI to the valid **0--500** range.
-   Applied linear interpolation to missing pollutant/weather values
    within each station.
-   **Did not interpolate the AQI target**; rows with missing AQI or
    required predictor values were removed so future values could not be
    used to fabricate labels.
-   Selected **Anand Vihar, Delhi** as the forecasting station because
    it provides the largest consistent station-level time series in the
    dataset.

### 2️⃣ Exploratory Data Analysis

-   Examined the overall AQI trend over time.
-   Compared average AQI across months.
-   Analyzed AQI across the station's actual daily reading slots.
-   Examined the relationship between PM2.5 and AQI.
-   Found **November** to be the worst month in the analyzed data.
-   Measured a **0.79 correlation between PM2.5 and AQI**.

### 3️⃣ Time-Series Feature Engineering

Instead of using future pollutant/weather values---which would not be
known at forecast time---the final forecasting model uses only
historical AQI and calendar information.

Features: - `hour` - `day_of_week_num` - `month` - `is_weekend` -
`aqi_lag_1` --- previous observation - `aqi_lag_seasonal` ---
previous-day, same reading slot - `aqi_rolling_mean` --- recent AQI
average

All lag/rolling features use historical values only. The rolling mean is
calculated after shifting the AQI series to prevent target leakage.

### 4️⃣ Chronological Train/Test Split

-   Used an **80/20 chronological split** instead of a random split.
-   **Training:** 2,278 observations
-   **Testing:** 570 observations
-   Training period: `2020-01-02 06:00:00 → 2021-07-24 12:00:00`
-   Test period: `2021-07-24 18:00:00 → 2021-12-13 23:00:00`

This ensures the model learns from the past and is evaluated on later
observations.

### 5️⃣ Model Building & Evaluation

Two approaches were compared:

-   **Seasonal Naive baseline:** predicts the same reading slot as the
    previous day.
-   **XGBoost Regressor:** learns nonlinear relationships between
    calendar features and historical AQI features.

XGBoost was trained with: - `n_estimators = 200` - `max_depth = 5` -
`learning_rate = 0.05` - `random_state = 42`

No hyperparameter tuning was performed in the final notebook.

### 6️⃣ Forecasting

-   Used the trained XGBoost model for recursive forecasting.
-   Predicted the next reading and fed that prediction back into the
    historical AQI features.
-   Repeated the process for the station's four actual reading slots,
    representing the next 24-hour period.
-   Calendar features were recalculated for every real future timestamp.

------------------------------------------------------------------------

## 🤖 Model Comparison & Performance

  Model            Type                           MAE        RMSE           R²
  ---------------- ---------------------- ----------- ----------- ------------
  **XGBoost**      ML Regression            **19.03**   **28.74**   **0.9783**
  Seasonal Naive   Time-Series Baseline         24.18       42.63       0.9523

### Model selection

XGBoost was the better-performing model on the test set.

It reduced MAE from **24.18 to 19.03**, an improvement of approximately
**21.3%** over the Seasonal Naive baseline.

The key point is not simply that XGBoost produced a high R². The model
also **beat a time-series-specific baseline**, showing that the
engineered historical features added predictive value.

------------------------------------------------------------------------

## 🔮 24-Hour Forecast

The final model generates a recursive forecast using the actual sampling
frequency of Anand Vihar station.

The final notebook produced the following next-24-hour forecast:

  Future Timestamp          Predicted AQI
  ----------------------- ---------------
  `2021-12-14 06:00:00`             498.8
  `2021-12-14 12:00:00`             493.6
  `2021-12-14 18:00:00`             500.0
  `2021-12-14 23:00:00`             500.0

The predictions are clipped to the AQI range of **0--500**.

### Recursive forecasting logic

``` text
Historical AQI
      ↓
Predict next reading
      ↓
Feed prediction back into lag features
      ↓
Predict next reading
      ↓
Repeat for all 4 reading slots
```

The main trade-off is that recursive forecasting can accumulate errors
because later predictions depend partly on earlier predictions.

------------------------------------------------------------------------

## 🔍 Key EDA & Modeling Insights

-   🕒 **Temporal structure:** AQI varies meaningfully across months and
    across the station's daily reading slots, so it is not random noise.
-   ❄️ **November spike:** November was the worst month in the analyzed
    dataset.
-   🧪 **PM2.5 relationship:** PM2.5 showed a strong positive
    correlation with AQI (**r = 0.79**).
-   🧠 **Historical AQI matters:** `aqi_lag_seasonal` was the most
    important feature in the XGBoost model, showing that previous-day
    same-slot AQI is highly informative for forecasting.
-   📉 **Model improvement:** XGBoost improved MAE by **21.3%** compared
    with the Seasonal Naive baseline.
-   ⚠️ **Forecast level:** The final forecast reached the upper AQI
    boundary of 500, indicating an extremely high predicted pollution
    period at the end of the available series.

------------------------------------------------------------------------

## 📁 Repository Structure

``` text
AirSense-AI-AQI-Forecasting/
│
├── README.md                                      # Project documentation
├── requirements.txt                               # Python dependencies
├── delhi_ncr_aqi_dataset.xls                      # Raw AQI dataset
│
└── notebook/
    └── AirSense_AI_Simplified.ipynb               # Final end-to-end notebook
                                                     # cleaning → EDA → features →
                                                     # modeling → evaluation → forecast
```

------------------------------------------------------------------------

## ⚙️ How to Reproduce This Project

### Option 1: Google Colab (Recommended)

1.  Upload `AirSense_AI_Simplified.ipynb` to Google Colab.
2.  Upload `delhi_ncr_aqi_dataset.xls` when prompted.
3.  Run all cells sequentially (`Runtime → Run all`).

### Option 2: Local (Jupyter / VS Code)

``` bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost xlrd
jupyter notebook AirSense_AI_Simplified.ipynb
```

Run the notebook from top to bottom. The forecasting and evaluation
sections depend on the cleaned DataFrame, selected station series,
engineered features, and trained XGBoost model created earlier in the
notebook.

------------------------------------------------------------------------

## ✅ Results & Recommendations

  -----------------------------------------------------------------------
  Finding                             Recommended Action
  ----------------------------------- -----------------------------------
  AQI has clear temporal structure    Use historical AQI and seasonal lag
                                      features in future forecasting
                                      models

  Previous-day same-slot AQI is       Prioritize seasonal lag features
  highly predictive                   when building station-level AQI
                                      forecasts

  PM2.5 has a strong relationship     Include pollutant information in
  with AQI                            EDA and consider known/forecast
                                      pollutant values in future
                                      forecasting systems

  XGBoost outperformed the Seasonal   Use XGBoost as the current
  Naive baseline                      forecasting model while retaining
                                      Seasonal Naive as a benchmark

  Recursive forecasting can           Evaluate direct multi-step
  accumulate error                    forecasting if longer-horizon
                                      accuracy becomes important

  Dataset is sampled approximately 4  Preserve the actual observation
  times per day                       frequency rather than assuming or
                                      fabricating hourly data
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 🚀 Future Improvements

-   Add **known future weather forecasts** as exogenous variables
    instead of relying only on historical AQI.
-   Add **event features** such as Diwali and crop-stubble-burning
    periods.
-   Implement **direct multi-step forecasting** to reduce recursive
    error compounding.
-   Use **SHAP values** for more detailed feature-level explanations.
-   Compare XGBoost with **Random Forest or statistical forecasting
    models** as additional benchmarks if the project scope requires
    them.
-   Build a real-time **Streamlit / FastAPI** forecasting interface.
-   Add station-level forecasting for multiple NCR monitoring locations
    instead of training the final forecasting model on only Anand Vihar.

------------------------------------------------------------------------

## 👤 About Me

This project was built as an end-to-end **Data Analyst / Time Series
Forecasting portfolio project**, covering the complete workflow:

**Data Cleaning → EDA → Leakage-Safe Feature Engineering → Chronological
Validation → Baseline Comparison → XGBoost Modeling → Evaluation →
Recursive Forecasting → Business Insights**

The project specifically focuses on practical time-series concepts such
as **lag features, seasonal lag, rolling statistics, chronological
train/test splitting, data leakage prevention, baseline comparison, and
recursive multi-step forecasting**.

📧 **Feel free to connect with me for feedback, questions, or
opportunities!**

------------------------------------------------------------------------

⭐ If you found this project useful or interesting, consider giving it a
star on GitHub!
