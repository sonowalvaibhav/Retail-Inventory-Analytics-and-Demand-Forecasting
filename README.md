# Retail Store Inventory Management & Time-Series Demand Forecasting

[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Framework](https://img.shields.io/badge/framework-Scikit--Learn%20%7C%20XGBoost%20%7C%20SHAP-orange.svg)](https://scikit-learn.org/)

A production-grade, audited Data Analytics and Machine Learning portfolio project for multi-store, multi-SKU retail demand forecasting and inventory optimization.

---

## 📌 Executive Summary

Accurate retail demand forecasting allows merchandising and supply chain teams to minimize stockouts, curtail excess carrying costs, and optimize replenishment cycles. However, standard machine learning pipelines frequently suffer from **subtle data leakage** and **lookahead bias**—such as using same-day sales transactions or random train/test splits.

This project executes a rigorous data science audit of a multi-store retail dataset (76,000 transactions across 5 stores and 20 SKUs over 760 consecutive days), eliminates all lookahead contamination, constructs an extensive feature store of lag and rolling dynamics, and benchmarks 5 regression architectures under strict out-of-time evaluation protocols.

### Key Results at a Glance:
* **Best Model**: **XGBoost Regressor** (`n_estimators=150`, `max_depth=6`, `learning_rate=0.08`)
* **Holdout Test MAE**: **17.99 units** (Mean Absolute Error)
* **Holdout Test RMSE**: **24.12 units** (Root Mean Squared Error)
* **Holdout Test $R^2$**: **0.7018** (Coefficient of Determination)
* **Holdout Test MAPE**: **26.59%** (Mean Absolute Percentage Error)
* **Validation Strategy**: 4-Fold Expanding-Window `TimeSeriesSplit` + 20% Chronological Holdout Test

---

## 🔍 1. Methodological Audit & Data Leakage Resolution

In naive baseline models, artificial scores ($R^2 > 0.85$) were observed. A forensic audit revealed critical leakage flaws:

| Feature | Audit Finding | Methodological Issue | Resolution |
| :--- | :--- | :--- | :--- |
| `Units_Sold` | Realized customer sales occurring *during* day $t$ ($r = 0.833$ with target). | Lookahead bias; same-day sales cannot be known prior to store opening. | **Removed from same-day features.** Transformed into strictly lagged features (`Units_Sold_lag_1`, `Units_Sold_lag_7`, etc.). |
| `Revenue` | $\text{Revenue}_t \equiv \text{Units\_Sold}_t \times \text{Price}_t$ (exact mathematical identity, $\Delta = 0$). | Direct target leak; reveals realized sales volume. | **Removed completely** from predictive feature set. |
| `Units_Ordered` | Same-day restocking orders placed during day $t$. | End-of-day operational reaction to inventory drawdowns. | **Removed from same-day predictors.** |
| `train_test_split` | Random cross-sectional shuffling across dates. | Temporal leakage; trained on future records to predict the past. | **Replaced with strict chronological split** (80% Train, 20% Holdout Test) and expanding-window `TimeSeriesSplit`. |

---

## 🏗️ 2. Dataset & Panel Time-Series Architecture

The dataset comprises **76,000 daily observations** spanning January 1, 2022 to January 30, 2024 (760 consecutive days per series across 100 distinct Store-SKU combinations):

* **Stores (5)**: `S001` (North), `S002` (South), `S003` (East), `S004` (West), `S005` (North)
* **Products (20)**: `P0001` through `P0020` spanning 5 categories
* **Categories**: Electronics, Clothing, Groceries, Toys, Furniture
* **Exogenous Variables**: Pricing, Competitor Pricing, Discounts, Active Promotions, Weather (Sunny, Cloudy, Rainy, Snowy), Seasonality (Winter, Spring, Summer, Autumn), and Epidemic Disruption indicators.

---

## ⚙️ 3. Time-Aware Feature Engineering

Features are constructed strictly using information available **prior to the forecast horizon ($< t$)**:

```
Feature Pipeline
├── Calendar & Temporal: Year, Month, Quarter, DayOfWeek, DayOfMonth, WeekOfYear, IsWeekend
├── Market & Pricing: Price_Difference (Price - Competitor_Price), Price_Ratio, Promo_Discount_Interaction
├── Autoregressive Lags (Entity-Grouped): Demand_lag_{1, 2, 3, 7, 14, 30}, Units_Sold_lag_{1, 7, 30}
├── Opening Inventory: Inventory_Level_lag_1 (Available stock at start of day)
└── Shifted Rolling Statistics: 7, 14, 30-day Rolling Mean & Std of Demand & Units Sold (shifted by 1 day)
```

> **Warmup Handling**: The initial 30 days are dropped to ensure all 30-day lag and rolling windows are populated with true historical observations, leaving 73,000 clean, leak-free training and test records.

---

## 📊 4. Multi-Model Benchmark & Empirical Results

All models were evaluated under an **80% chronological training period** (2022-01-31 to 2023-09-06; 58,400 rows) and an **unseen holdout test period** (2023-09-07 to 2024-01-30; 14,600 rows).

> **Note on Metrics**: $R^2$ represents the proportion of variance explained by the model, **not** "forecast accuracy percentage." Forecast error is properly evaluated using Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE).

| Model Architecture | 4-Fold CV MAE | 4-Fold CV RMSE | 4-Fold CV $R^2$ | Train MAE | Train RMSE | Train $R^2$ | **Test MAE (Units)** | **Test RMSE (Units)** | **Test $R^2$** | **Test MAPE** | Fit Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost Regressor** ⭐ | **20.23** | **27.33** | **0.6558** | 17.63 | 23.97 | 0.7480 | **17.99** | **24.12** | **0.7018** | **26.59%** | 1.38s |
| **Extra Trees Regressor** | 22.04 | 30.09 | 0.5840 | 15.42 | 21.46 | 0.7981 | 18.88 | 25.65 | 0.6629 | 27.65% | 10.39s |
| **Random Forest Regressor** | 24.75 | 33.05 | 0.4967 | 16.57 | 22.31 | 0.7817 | 21.91 | 29.32 | 0.5595 | 31.79% | 18.39s |
| **Linear Regression (Scaled)** | 38.69 | 118.56 | -18.02 | 26.29 | 34.17 | 0.4878 | 25.32 | 32.65 | 0.4536 | 36.61% | 0.36s |
| **Decision Tree Regressor** | 28.26 | 38.12 | 0.3297 | 21.35 | 29.32 | 0.6230 | 25.04 | 33.53 | 0.4238 | 35.15% | 2.05s |

### Model Generalization Insights:
1. **XGBoost** demonstrates superior out-of-time generalization, exhibiting minimal degradation between Train $R^2$ ($0.7480$) and Test $R^2$ ($0.7018$).
2. **Linear Regression** suffers from multi-collinearity across dense lag features in expanding CV folds, resulting in unstable fold predictions, though it stabilizes when fit on the full training sample.
3. Tree-based ensembles effectively capture non-linear pricing and promotional interaction thresholds.

---

## 🧠 5. Model Explainability & SHAP Analysis

Using **TreeSHAP (SHapley Additive exPlanations)** on the holdout test set:

1. **`Demand_rolling_mean_7` & `Demand_lag_1`**: Account for over 45% of total predictive power, anchoring predictions to recent SKU-level velocity.
2. **`Price_Difference` ($\text{Price} - \text{Competitor\_Price}$)**: Strongly negative SHAP attribution when positive—verifying that pricing above competitors actively depresses demand.
3. **`Promo_Discount_Interaction`**: Drives positive demand surges (+12 to +25 units), particularly when discount depth exceeds 15%.
4. **Category Fixed Effects**: Groceries and Clothing provide consistent baseline volume offsets, whereas Furniture shows high variance linked to seasonality.

*(Generated plots are automatically exported to `reports/feature_importance.png` and `reports/shap_summary.png`)*

---

## 🗄️ 6. Business Intelligence & SQL Analytics

The repository includes modular, enterprise-ready SQL analysis scripts located in `scripts/` and consolidated in `SQL_Store_Analysis.sql`:

* **`Sales_revenue_metrics.sql`**: Revenue concentration by SKU, Category, and Store.
* **`inventory_demand_metrics.sql`**: Stock turnover ratios, stock-to-demand coverage, and lost sales gap analysis ($\text{Demand} - \text{Units Sold}$).
* **`order_fulfillment_metrics.sql`**: Regional replenishment rates and net supply buffers.
* **`weather_impact.sql`**: Foot traffic and revenue variations across meteorological conditions using CTE ranking window functions.
* **`epidemic_effect_demand_sales.sql`**: Category resilience and demand volatility during external disruptions.

---

## 📁 7. Repository Structure

```
RetailStoreInventory-master/
│
├── data/
│   └── sales_data.csv                              # Raw transactional dataset (76,000 records)
│
├── notebooks/
│   └── Retail_Inventory_Demand_Forecasting.ipynb   # Complete analysis, audit, EDA & modeling notebook
│
├── src/                                            # Modular Python Core Package
│   ├── __init__.py
│   ├── utils.py                                    # Logging, metrics calculation & serialization
│   ├── data_preprocessing.py                       # Data loader, date parser & leakage auditor
│   ├── feature_engineering.py                      # Time-series lags, rolling windows & interaction features
│   ├── train_model.py                              # ML pipelines, TimeSeriesSplit CV & training workflow
│   └── evaluate_model.py                           # Diagnostics, residual plots & SHAP explainability
│
├── scripts/                                        # Modular Business Intelligence SQL Scripts
│   ├── Sales_revenue_metrics.sql
│   ├── inventory_demand_metrics.sql
│   ├── order_fulfillment_metrics.sql
│   ├── weather_impact.sql
│   └── epidemic_effect_demand_sales.sql
│
├── models/
│   └── demand_forecast_model.pkl                   # Serialized best XGBoost pipeline artifact
│
├── reports/                                        # Generated diagnostic plots & SHAP charts
│   ├── feature_importance.png
│   ├── shap_summary.png
│   └── residual_and_forecast_timeline.png
│
├── requirements.txt                                # Python dependency manifest
└── README.md                                       # Comprehensive project documentation
```

---

## 🚀 8. Getting Started & Reproducibility

### Prerequisites
* Python 3.10 or 3.11
* pip package manager

### 1. Installation
```bash
# Clone the repository
git clone https://github.com/your-username/RetailStoreInventory.git
cd RetailStoreInventory-master

# Install required dependencies
pip install -r requirements.txt
```

### 2. Train & Evaluate Models (CLI)
```bash
# Run the complete model training, CV, and holdout evaluation pipeline
python -m src.train_model

# Generate SHAP explainability and diagnostic plots
python -m src.evaluate_model
```

### 3. Interactive Jupyter Notebook
```bash
jupyter notebook "Retail Inventory and Demand Forecasting.ipynb"
```

---

## 💡 9. Strategic Inventory Recommendations

1. **Dynamic Safety Stock Calibration**: Replace static buffer levels with dynamic safety buffers scaled to `Demand_rolling_std_7`. This reduces excess holding costs during stable demand periods and prevents stockouts during volatile swings.
2. **Promotional Lead-Time Staging**: Coordinate replenishment orders at least 3 business days prior to scheduled marketing campaigns (`Promo_Discount_Interaction`) to ensure complete order fulfillment.
3. **Automated Weekly Retraining**: Deploy the modular XGBoost pipeline in a containerized batch job to retrain on an expanding 60-day historical window, ensuring continuous adaptation to market shifts.

---

## 📄 License
This project is licensed under the MIT License.
