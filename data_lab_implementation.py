"""
Hands-On Data Lab Implementation - Task 2
Author: Tejbir Singh
Internship: Data Analyst Internship in Hyderabad
Description:
    Complete end-to-end data analysis lab covering:
    1. Environment & Dependency Verification
    2. Data Ingestion, Deduplication, Type Casting & Group-Aware Imputation
    3. Feature Engineering & Multi-Dimensional GroupBy / Pivot Aggregations
    4. Exploratory Data Visualization (Trend, Categorical Comparison, Boxplot, Correlation Heatmap)
"""

import sys
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns


def verify_environment():
    """Prints Python runtime and core data science library versions."""
    print("=== 1. DATA SCIENCE ENVIRONMENT VERIFICATION ===")
    print(f"Python Version:     {sys.version.split()[0]}")
    print(f"NumPy Version:      {np.__version__}")
    print(f"Pandas Version:     {pd.__version__}")
    print(f"Matplotlib Version: {matplotlib.__version__}")
    print(f"Seaborn Version:    {sns.__version__}\n")


def build_raw_dataset(seed=108, n_rows=240):
    """Generates a realistic retail/B2B sales dataset with missing values and duplicates."""
    np.random.seed(seed)
    regions = ["North", "South", "East", "West"]
    categories = ["Electronics", "Furniture", "Office Supplies", "Cloud Software"]
    segments = ["Corporate", "Consumer", "Home Office"]
    months = pd.date_range("2026-01-01", periods=12, freq="MS")

    records = []
    for i in range(n_rows):
        order_date = months[i % 12] + pd.Timedelta(days=int(np.random.randint(0, 27)))
        region = np.random.choice(regions, p=[0.30, 0.25, 0.20, 0.25])
        category = np.random.choice(categories, p=[0.32, 0.23, 0.25, 0.20])
        segment = np.random.choice(segments, p=[0.40, 0.40, 0.20])
        units = int(np.random.randint(1, 16))

        base_price = {
            "Electronics": 420.0,
            "Furniture": 310.0,
            "Office Supplies": 65.0,
            "Cloud Software": 240.0
        }[category]

        unit_price = np.round(base_price * np.random.uniform(0.85, 1.25), 2)
        discount = np.round(np.random.choice([0.0, 0.05, 0.10, 0.15, 0.25], p=[0.35, 0.25, 0.20, 0.12, 0.08]), 2)
        revenue = np.round(units * unit_price * (1 - discount), 2)

        margin_base = {
            "Electronics": 0.22,
            "Furniture": 0.16,
            "Office Supplies": 0.34,
            "Cloud Software": 0.58
        }[category]
        profit = np.round(revenue * (margin_base - discount * 0.65 + np.random.normal(0, 0.03)), 2)

        records.append([
            f"ORD-{2026000 + i}",
            order_date.strftime("%Y-%m-%d"),
            region,
            category,
            segment,
            units,
            unit_price,
            discount,
            revenue,
            profit
        ])

    df = pd.DataFrame(records, columns=[
        "Order_ID", "Order_Date", "Region", "Category", "Segment",
        "Units_Sold", "Unit_Price", "Discount", "Revenue", "Profit"
    ])

    # Inject missing values & duplicate records
    df.loc[5, "Discount"] = np.nan
    df.loc[19, "Units_Sold"] = np.nan
    df.loc[42, "Unit_Price"] = np.nan
    df = pd.concat([df, df.iloc[[10, 25]]], ignore_index=True)
    return df


def manipulate_and_clean_data(df):
    """Performs deduplication, type conversion, group-wise imputation, and feature engineering."""
    print("=== 2. DATA MANIPULATION & CLEANING ===")
    print(f"Raw Shape: {df.shape} | Duplicate Rows: {df.duplicated().sum()}")

    df_clean = df.drop_duplicates().copy()
    df_clean["Order_Date"] = pd.to_datetime(df_clean["Order_Date"])
    df_clean["Month"] = df_clean["Order_Date"].dt.to_period("M").astype(str)

    # Median imputation & category-grouped median imputation
    df_clean["Discount"] = df_clean["Discount"].fillna(df_clean["Discount"].median())
    df_clean["Units_Sold"] = df_clean["Units_Sold"].fillna(df_clean["Units_Sold"].median())
    df_clean["Unit_Price"] = df_clean.groupby("Category")["Unit_Price"].transform(
        lambda s: s.fillna(s.median())
    )

    # Recalculate derived business metrics
    df_clean["Revenue"] = np.round(
        df_clean["Units_Sold"] * df_clean["Unit_Price"] * (1 - df_clean["Discount"]), 2
    )
    df_clean["Profit_Margin_Pct"] = np.round((df_clean["Profit"] / df_clean["Revenue"]) * 100, 2)

    print(f"Cleaned Shape: {df_clean.shape} | Remaining Nulls: {df_clean.isna().sum().sum()}\n")
    return df_clean


def run_exploratory_analysis(df_clean):
    """Generates summary aggregations and pivot tables."""
    print("=== 3. EXPLORATORY DATA ANALYSIS (AGGREGATIONS & PIVOTS) ===")
    category_kpi = df_clean.groupby("Category").agg(
        Orders=("Order_ID", "count"),
        Total_Units=("Units_Sold", "sum"),
        Total_Revenue=("Revenue", "sum"),
        Total_Profit=("Profit", "sum"),
        Avg_Margin_Pct=("Profit_Margin_Pct", "mean")
    ).round(2)
    print("Category Performance Summary:")
    print(category_kpi, "\n")

    region_pivot = df_clean.pivot_table(
        index="Category", columns="Region", values="Revenue", aggfunc="sum"
    ).round(2)
    print("Revenue Pivot Table (Category x Region):")
    print(region_pivot, "\n")


def generate_visualizations(df_clean, output_file="eda_visualizations_dashboard.png"):
    """Creates a 4-panel Matplotlib/Seaborn exploratory visualization dashboard."""
    print("=== 4. DATA VISUALIZATION ===")
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), dpi=160)
    fig.patch.set_facecolor("white")

    # 1. Monthly Trend
    monthly = df_clean.groupby("Month")[["Revenue", "Profit"]].sum().reset_index()
    axes[0, 0].plot(monthly["Month"], monthly["Revenue"] / 1000, marker="o", linewidth=2.2, color="#17365D", label="Revenue ($K)")
    axes[0, 0].plot(monthly["Month"], monthly["Profit"] / 1000, marker="s", linewidth=2.2, color="#008080", label="Profit ($K)")
    axes[0, 0].set_title("Monthly Revenue & Profit Trend (2026)", fontsize=11, fontweight="bold", color="#17365D")
    axes[0, 0].set_ylabel("Amount ($ Thousands)")
    axes[0, 0].tick_params(axis="x", rotation=45, labelsize=8)
    axes[0, 0].legend()

    # 2. Category x Region Grouped Bar Chart
    cat_reg = df_clean.pivot_table(index="Category", columns="Region", values="Revenue", aggfunc="sum") / 1000
    cat_reg.plot(kind="bar", ax=axes[0, 1], color=["#17365D", "#007084", "#4A90E2", "#68B0AB"], width=0.75)
    axes[0, 1].set_title("Revenue by Category & Region ($K)", fontsize=11, fontweight="bold", color="#17365D")
    axes[0, 1].set_ylabel("Revenue ($ Thousands)")
    axes[0, 1].set_xlabel("")
    axes[0, 1].tick_params(axis="x", rotation=20, labelsize=8.5)

    # 3. Profit Margin Boxplot
    sns.boxplot(
        data=df_clean, x="Category", y="Profit_Margin_Pct", ax=axes[1, 0],
        palette=["#17365D", "#007084", "#4A90E2", "#68B0AB"], width=0.5
    )
    axes[1, 0].set_title("Profit Margin (%) Distribution by Category", fontsize=11, fontweight="bold", color="#17365D")
    axes[1, 0].set_ylabel("Profit Margin (%)")
    axes[1, 0].set_xlabel("")
    axes[1, 0].tick_params(axis="x", rotation=20, labelsize=8.5)

    # 4. Correlation Matrix Heatmap
    num_cols = ["Units_Sold", "Unit_Price", "Discount", "Revenue", "Profit", "Profit_Margin_Pct"]
    sns.heatmap(df_clean[num_cols].corr(), annot=True, fmt=".2f", cmap="YlGnBu", ax=axes[1, 1], annot_kws={"size": 8.5})
    axes[1, 1].set_title("Feature Correlation Matrix", fontsize=11, fontweight="bold", color="#17365D")
    axes[1, 1].tick_params(axis="x", rotation=30, labelsize=8)
    axes[1, 1].tick_params(axis="y", rotation=0, labelsize=8)

    plt.tight_layout(pad=2.0)
    plt.savefig(output_file)
    plt.close()
    print(f"Saved 4-panel exploratory dashboard to: {output_file}")


if __name__ == "__main__":
    verify_environment()
    raw_sales_df = build_raw_dataset()
    clean_sales_df = manipulate_and_clean_data(raw_sales_df)
    run_exploratory_analysis(clean_sales_df)
    generate_visualizations(clean_sales_df)
