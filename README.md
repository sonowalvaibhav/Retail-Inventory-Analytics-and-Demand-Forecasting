# Retail Demand Forecasting & Inventory Optimization

[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/ML-Scikit--Learn%20%7C%20XGBoost%20%7C%20SHAP-orange.svg)](https://scikit-learn.org/)

An end-to-end Data Analytics and Machine Learning project focused on multi-store, multi-product retail demand forecasting and inventory optimization.

---

## 📌 Executive Summary

Accurate demand forecasting helps retail and supply chain teams reduce stockouts, control excess inventory, and improve replenishment planning. However, demand prediction pipelines can produce misleading results when they contain **data leakage** or **lookahead bias**, such as using same-day sales information or randomly splitting time-dependent data.

This project analyzes a multi-store retail dataset containing approximately **76,000 daily observations across 5 stores and 20 products over 760 consecutive days**. The modeling pipeline was audited to identify and remove potential leakage, after which time-aware lag and rolling features were engineered and multiple regression models were evaluated using chronological validation.

### Key Results

* **Best Model:** XGBoost Regressor
* **Holdout Test MAE:** **17.99 units**
* **Holdout Test RMSE:** **24.12 units**
* **Holdout Test R²:** **0.7018**
* **Holdout Test MAPE:** **26.59%**
* **Validation Strategy:** 4-fold expanding-window `TimeSeriesSplit` with a 20% chronological holdout test set

---

# 🔍 1. Methodological Audit & Data Leakage Resolution

Initial baseline models produced artificially high scores, with R² values above 0.85. A methodological audit identified several potential sources of data leakage and lookahead bias.

| Feature / Method        | Audit Finding                                                                                             | Methodological Issue                                                                                      | Resolution                                                                                                                     |
| :---------------------- | :-------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------- |
| `Units_Sold`            | Represents realized customer sales during the current day and has a correlation of 0.833 with the target. | Same-day sales information may not be available when forecasting demand before the selling period.        | Removed from same-day predictors and converted into historical lag features such as `Units_Sold_lag_1` and `Units_Sold_lag_7`. |
| `Revenue`               | Revenue is calculated from realized sales and price: `Revenue = Units_Sold × Price`.                      | Revenue contains realized sales information and can introduce leakage when predicting same-period demand. | Removed from the predictive feature set.                                                                                       |
| `Units_Ordered`         | Represents restocking activity occurring during the current period.                                       | May reflect operational responses to current inventory or sales conditions.                               | Removed from same-day predictors.                                                                                              |
| Random train-test split | Randomly mixes observations from different dates.                                                         | Future observations can indirectly influence training when predicting earlier periods.                    | Replaced with chronological splitting and expanding-window `TimeSeriesSplit`.                                                  |

---

# 🏗️ 2. Dataset & Panel Time-Series Architecture

The dataset contains approximately **76,000 daily observations** spanning January 2022 to January 2024. It represents 100 Store-Product combinations across approximately 760 consecutive days.

### Stores

* `S001` — North
* `S002` — South
* `S003` — East
* `S004` — West
* `S005` — North

### Products

* 20 unique products ranging from `P0001` to `P0020`
* 5 product categories

### Categories

* Electronics
* Clothing
* Groceries
* Toys
* Furniture

### Exogenous Variables

The dataset includes several external and business-related factors:

* Product price
* Competitor pricing
* Discounts
* Promotions
* Weather conditions
* Seasonality
* Epidemic indicators

---

# ⚙️ 3. Time-Aware Feature Engineering

Features are constructed using information available before the forecast period. Historical demand and sales features are shifted so that the current target value is never included in the predictor set.

```text
Feature Pipeline
│
├── Calendar & Temporal Features
│   ├── Year
│   ├── Month
│   ├── Quarter
│   ├── DayOfWeek
│   ├── DayOfMonth
│   ├── WeekOfYear
│   └── IsWeekend
│
├── Market & Pricing Features
│   ├── Price_Difference
│   ├── Price_Ratio
│   └── Promo_Discount_Interaction
│
├── Historical Lag Features
│   ├── Demand_lag_1
│   ├── Demand_lag_2
│   ├── Demand_lag_3
│   ├── Demand_lag_7
│   ├── Demand_lag_14
│   ├── Demand_lag_30
│   ├── Units_Sold_lag_1
│   ├── Units_Sold_lag_7
│   └── Units_Sold_lag_30
│
├── Inventory Features
│   └── Inventory_Level_lag_1
│
└── Shifted Rolling Statistics
    ├── 7-day rolling mean
    ├── 14-day rolling mean
    ├── 30-day rolling mean
    └── Rolling standard deviation
```

### Warmup Handling

The first 30 observations for each time series are excluded where required to ensure that lag and rolling-window features are generated using genuine historical information.

---

# 📊 4. Multi-Model Benchmark & Results

Models were evaluated using an **80% chronological training period** and a **20% unseen holdout test period**.

The chronological split prevents the model from training on observations that occur after the period being predicted.

> **Note:** R² measures the proportion of variance explained by the model. It should not be interpreted as forecast accuracy. Forecasting error is evaluated primarily using MAE and RMSE.

| Model                   | 4-Fold CV MAE | 4-Fold CV RMSE | 4-Fold CV R² | Train MAE | Train RMSE | Train R² | **Test MAE** | **Test RMSE** | **Test R²** | **Test MAPE** | Fit Time |
| :---------------------- | :-----------: | :------------: | :----------: | :-------: | :--------: | :------: | :----------: | :-----------: | :---------: | :-----------: | :------: |
| **XGBoost Regressor ⭐** |   **20.23**   |    **27.33**   |  **0.6558**  |   17.63   |    23.97   |  0.7480  |   **17.99**  |   **24.12**   |  **0.7018** |   **26.59%**  |   1.38s  |
| Extra Trees Regressor   |     22.04     |      30.09     |    0.5840    |   15.42   |    21.46   |  0.7981  |     18.88    |     25.65     |    0.6629   |     27.65%    |  10.39s  |
| Random Forest Regressor |     24.75     |      33.05     |    0.4967    |   16.57   |    22.31   |  0.7817  |     21.91    |     29.32     |    0.5595   |     31.79%    |  18.39s  |
| Linear Regression       |     38.69     |     118.56     |    -18.02    |   26.29   |    34.17   |  0.4878  |     25.32    |     32.65     |    0.4536   |     36.61%    |   0.36s  |
| Decision Tree Regressor |     28.26     |      38.12     |    0.3297    |   21.35   |    29.32   |  0.6230  |     25.04    |     33.53     |    0.4238   |     35.15%    |   2.05s  |

## Model Generalization Insights

1. **XGBoost** achieved the best out-of-time performance across the evaluated models.
2. The difference between training and test performance was relatively limited for XGBoost compared with several other tree-based models.
3. Linear Regression showed unstable performance during cross-validation, likely due to relationships and multicollinearity among the engineered features.
4. Tree-based ensemble models were better able to capture non-linear relationships between historical demand, pricing, promotions, and external factors.

---

# 🧠 5. Model Explainability

The best-performing XGBoost model was analyzed using **SHAP (SHapley Additive exPlanations)**.

Key findings include:

1. **Recent demand patterns:** `Demand_rolling_mean_7` and `Demand_lag_1` were among the strongest predictive features.
2. **Competitive pricing:** `Price_Difference` captured the relationship between the store's price and competitor pricing.
3. **Promotional effects:** `Promo_Discount_Interaction` captured combined promotion and discount effects.
4. **Category differences:** Product categories exhibited different baseline demand patterns and levels of variability.

> Feature importance and SHAP visualizations are exported to the `reports/` directory.

---

# 🗄️ 6. Business Intelligence & SQL Analysis

The repository includes modular SQL scripts for business analysis.

### `Sales_revenue_metrics.sql`

Analyzes:

* Revenue by category
* Revenue by store
* Revenue concentration across products

### `inventory_demand_metrics.sql`

Analyzes:

* Inventory turnover
* Stock-to-demand coverage
* Potential demand-sales gaps

The demand-sales gap is calculated as:

`Demand - Units_Sold`

### `order_fulfillment_metrics.sql`

Analyzes:

* Replenishment patterns
* Regional fulfillment performance
* Supply buffer metrics

### `weather_impact.sql`

Analyzes:

* Revenue variation across weather conditions
* Demand patterns under different weather conditions
* Ranking and comparison using SQL window functions

### `epidemic_effect_demand_sales.sql`

Analyzes:

* Category resilience
* Demand changes during disruption periods
* Sales volatility under external disruptions

---

# 📁 7. Repository Structure

```text
RetailStoreInventory-master/
│
├── data/
│   └── sales_data.csv
│
├── notebooks/
│   └── Retail_Inventory_Demand_Forecasting.ipynb
│
├── src/
│   ├── __init__.py
│   ├── utils.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   └── evaluate_model.py
│
├── scripts/
│   ├── Sales_revenue_metrics.sql
│   ├── inventory_demand_metrics.sql
│   ├── order_fulfillment_metrics.sql
│   ├── weather_impact.sql
│   └── epidemic_effect_demand_sales.sql
│
├── models/
│   └── demand_forecast_model.pkl
│
├── reports/
│   ├── feature_importance.png
│   ├── shap_summary.png
│   └── residual_and_forecast_timeline.png
│
├── requirements.txt
└── README.md
```

---

# 🚀 8. Getting Started

## Prerequisites

* Python 3.10 or 3.11
* pip

## Installation

```bash
# Clone the repository
git clone https://github.com/sonowalvaibhav/Retail-Inventory-Analytics-and-Demand-Forecasting.git

# Navigate to the project directory
cd RetailStoreInventory-master

# Install dependencies
pip install -r requirements.txt
```

## Train and Evaluate Models

```bash
# Run the complete training and evaluation pipeline
python -m src.train_model

# Generate explainability and diagnostic plots
python -m src.evaluate_model
```

## Run the Jupyter Notebook

```bash
jupyter notebook "Retail Inventory and Demand Forecasting.ipynb"
```

---

# 💡 9. Inventory Optimization Recommendations

### 1. Dynamic Safety Stock

Use recent demand variability, such as `Demand_rolling_std_7`, to adjust safety stock levels dynamically rather than relying on fixed inventory buffers.

### 2. Promotion-Aware Replenishment

Plan inventory replenishment before major promotions to reduce the risk of stockouts during periods of increased demand.

### 3. Regular Model Retraining

Retrain the forecasting model periodically as new demand data becomes available to adapt to changing customer behavior and market conditions.

---

# 🛠️ Technologies Used

* **Python**
* **Pandas**
* **NumPy**
* **Matplotlib**
* **Seaborn**
* **Scikit-learn**
* **XGBoost**
* **SHAP**
* **SQL**
* **Jupyter Notebook**

---

# 📈 Project Highlights

* Audited the original modeling workflow for potential data leakage.
* Replaced random data splitting with chronological validation.
* Engineered time-aware lag and rolling features.
* Compared five regression models.
* Evaluated models using MAE, RMSE, R², and MAPE.
* Used SHAP for model explainability.
* Performed SQL-based sales, inventory, fulfillment, weather, and disruption analysis.
* Generated actionable inventory optimization recommendations.
