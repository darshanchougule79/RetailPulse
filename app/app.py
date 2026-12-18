
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="RetailPulse | Retail Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(r"C:\Users\DELL\invertory")

FORECAST_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "retailpulse_28_day_forecast.parquet"
)

INVENTORY_PATH = (
    PROJECT_ROOT
    / "reports"
    / "retailpulse_inventory_optimization.csv"
)


# =========================================================
# 3. LOAD DATA
# =========================================================

@st.cache_data
def load_forecast():

    df = pd.read_parquet(FORECAST_PATH)

    return df


@st.cache_data
def load_inventory():

    if INVENTORY_PATH.exists():
        return pd.read_csv(INVENTORY_PATH)

    return pd.DataFrame()


# Check forecast file

if not FORECAST_PATH.exists():

    st.error(f"Forecast file not found: {FORECAST_PATH}")
    st.stop()


forecast_df = load_forecast()
inventory_df = load_inventory()


# =========================================================
# 4. DATA PREPROCESSING
# =========================================================

# Forecast data validation

required_forecast_columns = [
    "id",
    "date",
    "day",
    "predicted_sales"
]

missing_columns = [
    col for col in required_forecast_columns
    if col not in forecast_df.columns
]

if missing_columns:

    st.error(f"Missing forecast columns: {missing_columns}")
    st.stop()


# Convert date

forecast_df["date"] = pd.to_datetime(
    forecast_df["date"],
    errors="coerce"
)


# Convert predicted sales

forecast_df["predicted_sales"] = pd.to_numeric(
    forecast_df["predicted_sales"],
    errors="coerce"
).fillna(0)


# Convert d_1914 into integer 1914

forecast_df["forecast_day"] = (
    forecast_df["day"]
    .astype(str)
    .str.replace("d_", "", regex=False)
)

forecast_df["forecast_day"] = pd.to_numeric(
    forecast_df["forecast_day"],
    errors="coerce"
)


# Extract store_id from forecast id

forecast_df["store_id"] = forecast_df["id"].str.extract(
    r"((?:CA|TX|WI)_\d+)_validation$"
)


# Extract item_id from forecast id

forecast_df["item_id"] = forecast_df["id"].str.replace(
    r"_(?:CA|TX|WI)_\d+_validation$",
    "",
    regex=True
)


# Remove invalid records

forecast_df = forecast_df.dropna(
    subset=["date", "forecast_day", "store_id"]
).copy()


# =========================================================
# 5. INVENTORY DATA PREPROCESSING
# =========================================================

if not inventory_df.empty:

    if "id" not in inventory_df.columns:

        st.warning(
            "Inventory file does not contain an id column. "
            "Inventory analysis will be unavailable."
        )

        inventory_df = pd.DataFrame()

    else:

        # Extract store_id

        inventory_df["store_id"] = inventory_df["id"].astype(str).str.extract(
            r"((?:CA|TX|WI)_\d+)_validation$"
        )

        # Extract item_id

        inventory_df["item_id"] = inventory_df["id"].astype(str).str.replace(
            r"_(?:CA|TX|WI)_\d+_validation$",
            "",
            regex=True
        )

        # Convert numerical columns

        numeric_columns = [
            "total_predicted_demand",
            "average_daily_demand",
            "peak_daily_demand",
            "historical_std_daily_sales",
            "safety_stock",
            "current_stock",
            "reorder_point",
            "target_inventory",
            "reorder_quantity",
            "inventory_coverage_days"
        ]

        for col in numeric_columns:

            if col in inventory_df.columns:

                inventory_df[col] = pd.to_numeric(
                    inventory_df[col],
                    errors="coerce"
                ).fillna(0)


        # Create inventory status if unavailable

        if "inventory_status" not in inventory_df.columns:

            if "reorder_quantity" in inventory_df.columns:

                inventory_df["inventory_status"] = np.where(
                    inventory_df["reorder_quantity"] > 0,
                    "Reorder Required",
                    "Sufficient Stock"
                )

            else:

                inventory_df["inventory_status"] = "Unknown"


# =========================================================
# 6. SIDEBAR FILTERS
# =========================================================

st.sidebar.title("📊 Dashboard Filters")


store_options = sorted(
    forecast_df["store_id"].dropna().unique().tolist()
)

product_options = sorted(
    forecast_df["item_id"].dropna().unique().tolist()
)


selected_stores = st.sidebar.multiselect(
    "Select stores",
    options=store_options,
    default=store_options
)


selected_products = st.sidebar.multiselect(
    "Select products",
    options=product_options,
    default=product_options[:5]
)


st.sidebar.divider()


page = st.sidebar.radio(
    "Navigate",
    [
        "Executive Overview",
        "Demand Forecast",
        "Inventory Management",
        "Product Analysis",
        "Store Analysis"
    ]
)


# =========================================================
# 7. APPLY FILTERS
# =========================================================

filtered_forecast = forecast_df[
    forecast_df["store_id"].isin(selected_stores)
    & forecast_df["item_id"].isin(selected_products)
].copy()


if not inventory_df.empty:

    filtered_inventory = inventory_df[
        inventory_df["store_id"].isin(selected_stores)
        & inventory_df["item_id"].isin(selected_products)
    ].copy()

else:

    filtered_inventory = pd.DataFrame()


# =========================================================
# 8. DASHBOARD HEADER
# =========================================================

st.title("📊 RetailPulse")

st.subheader(
    "AI-Powered Demand Forecasting & Inventory Intelligence"
)

st.caption(
    "Retail demand forecasting, inventory optimization "
    "and business intelligence."
)


if filtered_forecast.empty:

    st.warning(
        "No forecast records found for the selected filters. "
        "Please select at least one store and one product."
    )

    st.stop()


# =========================================================
# 9. EXECUTIVE OVERVIEW
# =========================================================

if page == "Executive Overview":

    st.header("Executive Overview")

    total_demand = filtered_forecast["predicted_sales"].sum()

    total_products = filtered_forecast["item_id"].nunique()

    total_stores = filtered_forecast["store_id"].nunique()

    total_reorder = 0
    reorder_products = 0

    if not filtered_inventory.empty:

        if "reorder_quantity" in filtered_inventory.columns:

            total_reorder = filtered_inventory[
                "reorder_quantity"
            ].sum()

            reorder_products = (
                filtered_inventory["reorder_quantity"] > 0
            ).sum()


    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "28-Day Predicted Demand",
        f"{total_demand:,.0f}"
    )

    col2.metric(
        "Products Analyzed",
        total_products
    )

    col3.metric(
        "Stores Analyzed",
        total_stores
    )

    col4.metric(
        "Products to Reorder",
        reorder_products
    )


    st.divider()

    # Store demand

    st.subheader("Predicted Demand by Store")

    store_demand = (
        filtered_forecast
        .groupby("store_id", as_index=False)
        ["predicted_sales"]
        .sum()
        .sort_values("predicted_sales", ascending=False)
    )

    fig = px.bar(
        store_demand,
        x="store_id",
        y="predicted_sales",
        color="store_id",
        title="28-Day Demand by Store"
    )

    st.plotly_chart(fig, use_container_width=True)


    # Top products

    st.subheader("Top 10 Products by Predicted Demand")

    top_products = (
        filtered_forecast
        .groupby("item_id", as_index=False)
        ["predicted_sales"]
        .sum()
        .sort_values("predicted_sales", ascending=False)
        .head(10)
    )

    fig = px.bar(
        top_products,
        x="item_id",
        y="predicted_sales",
        color="predicted_sales",
        title="Top 10 Products"
    )

    st.plotly_chart(fig, use_container_width=True)


    # Inventory status

    if not filtered_inventory.empty:

        st.subheader("Inventory Status")

        status_counts = (
            filtered_inventory["inventory_status"]
            .value_counts()
            .reset_index()
        )

        status_counts.columns = [
            "inventory_status",
            "count"
        ]

        fig = px.pie(
            status_counts,
            names="inventory_status",
            values="count",
            hole=0.45,
            title="Inventory Status Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)


# =========================================================
# 10. DEMAND FORECAST
# =========================================================

elif page == "Demand Forecast":

    st.header("28-Day Demand Forecast")

    st.caption(
        "Daily predicted demand across selected products and stores."
    )


    daily_forecast = (
        filtered_forecast
        .groupby("date", as_index=False)
        ["predicted_sales"]
        .sum()
        .sort_values("date")
    )


    # Forecast line chart

    fig = px.line(
        daily_forecast,
        x="date",
        y="predicted_sales",
        markers=True,
        title="Daily Predicted Demand"
    )

    fig.update_layout(
        xaxis_title="Forecast Date",
        yaxis_title="Predicted Sales (Units)",
        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


    # Forecast data

    st.subheader("Forecast Data")

    st.dataframe(
        filtered_forecast[
            [
                "id",
                "date",
                "day",
                "predicted_sales"
            ]
        ].sort_values(["date", "id"]),
        use_container_width=True,
        hide_index=True
    )


    # Daily summary

    st.subheader("Daily Forecast Summary")

    st.dataframe(
        daily_forecast,
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# 11. INVENTORY MANAGEMENT
# =========================================================

elif page == "Inventory Management":

    st.header("Inventory Management")

    if filtered_inventory.empty:

        st.warning(
            "Inventory data is unavailable. "
            "Check your inventory CSV file."
        )

    else:

        if "reorder_quantity" not in filtered_inventory.columns:

            st.error(
                "The inventory file does not contain reorder_quantity."
            )

        else:

            total_order = filtered_inventory[
                "reorder_quantity"
            ].sum()

            products_to_reorder = (
                filtered_inventory["reorder_quantity"] > 0
            ).sum()

            if "current_stock" in filtered_inventory.columns:

                current_stock = filtered_inventory[
                    "current_stock"
                ].sum()

            else:

                current_stock = 0


            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Recommended Order Units",
                f"{total_order:,.0f}"
            )

            col2.metric(
                "Products to Reorder",
                products_to_reorder
            )

            col3.metric(
                "Current Stock (Assumed)",
                f"{current_stock:,.0f}"
            )


            st.divider()

            st.subheader("Replenishment Recommendations")

            reorder_df = filtered_inventory[
                filtered_inventory["reorder_quantity"] > 0
            ].sort_values(
                "reorder_quantity",
                ascending=False
            )


            st.dataframe(
                reorder_df,
                use_container_width=True,
                hide_index=True
            )


            if not reorder_df.empty:

                fig = px.bar(
                    reorder_df.head(15),
                    x="item_id",
                    y="reorder_quantity",
                    color="store_id",
                    title="Top 15 Replenishment Requirements"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )


# =========================================================
# 12. PRODUCT ANALYSIS
# =========================================================

elif page == "Product Analysis":

    st.header("Product Analysis")


    product_analysis = (
        filtered_forecast
        .groupby("item_id", as_index=False)
        .agg(
            total_predicted_demand=(
                "predicted_sales",
                "sum"
            ),
            average_daily_demand=(
                "predicted_sales",
                "mean"
            ),
            peak_daily_demand=(
                "predicted_sales",
                "max"
            )
        )
        .sort_values(
            "total_predicted_demand",
            ascending=False
        )
    )


    st.subheader("Product Demand Analysis")

    st.dataframe(
        product_analysis,
        use_container_width=True,
        hide_index=True
    )


    fig = px.bar(
        product_analysis.head(15),
        x="item_id",
        y="total_predicted_demand",
        color="total_predicted_demand",
        title="Top 15 Products by Demand"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# =========================================================
# 13. STORE ANALYSIS
# =========================================================

elif page == "Store Analysis":

    st.header("Store Analysis")


    store_analysis = (
        filtered_forecast
        .groupby("store_id", as_index=False)
        .agg(
            total_predicted_demand=(
                "predicted_sales",
                "sum"
            ),
            average_daily_demand=(
                "predicted_sales",
                "mean"
            ),
            products_available=(
                "item_id",
                "nunique"
            )
        )
        .sort_values(
            "total_predicted_demand",
            ascending=False
        )
    )


    st.subheader("Store-Level Demand Analysis")

    st.dataframe(
        store_analysis,
        use_container_width=True,
        hide_index=True
    )


    fig = px.bar(
        store_analysis,
        x="store_id",
        y="total_predicted_demand",
        color="store_id",
        title="Predicted Demand by Store"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# =========================================================
# 14. FOOTER
# =========================================================

st.divider()

st.caption(
    "RetailPulse | AI-Powered Demand Forecasting "
    "& Inventory Intelligence | Portfolio Project"
)
