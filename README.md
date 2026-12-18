# RetailPulse – AI-Powered Demand Forecasting & Inventory Intelligence

An end-to-end Machine Learning project that forecasts retail product demand for the next 28 days and generates inventory replenishment recommendations.

## Project Overview

RetailPulse is a retail demand forecasting and inventory intelligence solution built using the M5 Forecasting dataset.

The project uses historical sales patterns, time-based features, price information, and machine learning to predict future product demand.

It also translates demand forecasts into inventory recommendations using safety stock, reorder points, target inventory, and reorder quantities.

## Business Problem

Retail businesses face several challenges:

- Overstocking increases storage costs and ties up working capital.
- Understocking leads to lost sales and dissatisfied customers.
- Demand varies across products, stores, weekdays, and seasons.
- Inventory decisions based only on historical averages may not reflect future demand.

**Solution:** RetailPulse combines machine learning forecasting with inventory optimization to support more informed replenishment decisions.

## Project Objectives

1. Analyze historical retail sales patterns.
2. Clean and preprocess sales, calendar, and pricing data.
3. Engineer time-series and demand-related features.
4. Train and evaluate regression models.
5. Generate recursive 28-day demand forecasts.
6. Calculate safety stock and reorder quantities.
7. Generate business insights and inventory recommendations.
8. Present results through an interactive Streamlit dashboard.

## Dataset

**M5 Forecasting Accuracy Dataset**

Source: [Kaggle – M5 Forecasting Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)

Main files:

- `sales_train_validation.csv` – Historical product-store sales.
- `calendar.csv` – Dates, events, and SNAP information.
- `sell_prices.csv` – Product selling prices by store and week.

The original sales dataset contains 30,490 product-store combinations and 1,913 daily sales observations per combination.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy, Polars |
| Machine Learning | Scikit-learn, XGBoost |
| Model Explainability | SHAP |
| Visualization | Matplotlib, Seaborn, Plotly |
| Dashboard | Streamlit |
| Data Storage | CSV, Parquet |
| Development | Jupyter Notebook, PyCharm |
| Version Control | Git, GitHub |

## Project Architecture

```text
RetailPulse/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Data_Cleaning.ipynb
│   ├── 03_Feature_Engineering.ipynb
│   ├── 04_Regression_Models.ipynb
│   ├── 05_Model_Evaluation.ipynb
│   ├── 06_Recursive_Forecasting.ipynb
│   ├── 07_Inventory_Optimization.ipynb
│   └── 08_Business_Insights.ipynb
│
├── models/
│
├── app/
│   ├── app.py
│   └── requirements.txt
│
├── reports/
│
└── README.md
```

## Machine Learning Workflow

### 1. Exploratory Data Analysis

- Analyzed sales distributions and trends.
- Examined product and store-level demand.
- Investigated zero-sales patterns.
- Studied daily, weekly, and monthly sales behavior.

### 2. Data Cleaning

- Checked missing values and duplicates.
- Examined sales and price data quality.
- Prepared date and sales columns.
- Optimized data types for processing.

### 3. Feature Engineering

Created features including:

- Lag features: 7, 14, and 28 days.
- Rolling mean: 7 and 28 days.
- Rolling standard deviation: 7 and 28 days.
- Calendar features: weekday, month, quarter, and year.
- Event and SNAP indicators.
- Selling price and price-change features.

### 4. Regression Models

Implemented and explored:

- Linear Regression
- Random Forest Regressor
- XGBoost Regressor

XGBoost was saved for the forecasting workflow.

### 5. Model Evaluation and Explainability

Evaluated model predictions using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared
- Weighted Absolute Percentage Error (WAPE)

Used SHAP to understand the contribution of input features to model predictions.

### 6. Recursive 28-Day Forecasting

Generated future demand predictions for 28 days.

The recursive forecasting approach uses previous predictions as inputs for subsequent forecast days.

### 7. Inventory Optimization

Calculated inventory recommendations using:

- Lead time
- Review period
- Service level
- Safety stock
- Reorder point
- Target inventory
- Reorder quantity

The initial implementation uses configurable assumptions for inventory and replenishment parameters.

### 8. Business Insights

Generated product-level and store-level demand summaries and replenishment analysis.

### 9. Streamlit Dashboard

The interactive dashboard includes:

- Executive Overview
- Demand Forecast
- Inventory Management
- Product Analysis
- Store Analysis

## Inventory Optimization Methodology

The project uses the following formulas:

**Safety Stock**

Safety Stock = Z × Daily Demand Standard Deviation × √Lead Time

**Reorder Point**

Reorder Point = Average Daily Demand × Lead Time + Safety Stock

**Target Inventory**

Target Inventory = Average Daily Demand × (Lead Time + Review Period) + Safety Stock

**Reorder Quantity**

Reorder Quantity = Target Inventory − Assumed Current Stock

The initial project uses illustrative assumptions, including a 3-day lead time, 7-day review period, 95% service level, and assumed current stock. These are not actual retailer inventory records.

## Model Artifacts

The project saves the trained XGBoost model and imputer:

- `retailpulse_xgboost.pkl`
- `retailpulse_imputer.pkl`

Forecast output:

- `retailpulse_28_day_forecast.parquet`
- `retailpulse_28_day_forecast.csv`

Inventory output:

- `retailpulse_inventory_optimization.csv`

## Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd invertory
```

### 2. Install dependencies

```bash
py -m pip install -r app/requirements.txt
```

### 3. Download the dataset

Download the M5 Forecasting Accuracy dataset from Kaggle and place the required CSV files inside:

```text
data/raw/
```

### 4. Run the notebooks

Execute the notebooks in numerical order, starting from EDA and ending with Business Insights.

### 5. Launch the dashboard

```bash
py -m streamlit run app/app.py
```

Open the local Streamlit address displayed in the terminal.

## Important Notes

- The trained model and generated forecast files are produced by the notebooks.
- Large raw and intermediate datasets are not required to be committed to GitHub.
- The dashboard requires the generated forecast and inventory files.
- Forecast accuracy metrics should be reported using the actual evaluation results.
- Inventory recommendations are illustrative until connected to real stock and purchase-order data.

## Future Improvements

Potential extensions include real-time inventory integration, automated retraining, supplier lead-time modeling, and more advanced forecasting methods.

## Author

**Darshan Chougule**

Aspiring Data Scientist | Machine Learning | Python | SQL

- [LinkedIn](https://linkedin.com/in/darshan-chougule)
- [GitHub](https://github.com/darshanchougule79)
