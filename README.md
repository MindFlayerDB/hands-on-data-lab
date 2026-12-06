# Hands-On Data Lab Implementation

**Author:** Tejbir Singh  
**Program:** Data Analyst Internship (Hyderabad) — Task 2  

## Overview
This repository demonstrates the setup of an isolated Python data science environment and the execution of end-to-end practical exercises in data manipulation, exploratory data analysis (EDA), and multi-panel statistical visualization.

Using a 240-record commercial sales dataset spanning four product categories and four geographic regions, the pipeline walks through:
1. **Environment Verification:** Validates Python runtime and scientific library versions (`NumPy`, `Pandas`, `Matplotlib`, `Seaborn`).
2. **Data Manipulation & Cleaning:** Removes duplicate records, parses datetime strings, performs global and category-grouped median imputation, and engineers profit margin KPIs.
3. **Exploratory Analysis:** Computes multi-metric `groupby` summaries and `Category × Region` cross-tabulated pivot tables.
4. **Data Visualization:** Generates a 4-panel exploratory dashboard featuring a monthly revenue/profit trend line, grouped regional bar chart, profit margin boxplot, and Pearson correlation heatmap.

---

## Repository Structure

```text
├── data_lab_implementation.py     # Modular Python script executing the full lab workflow
├── data_lab_implementation.ipynb  # Interactive Jupyter Notebook version
├── requirements.txt               # Python package dependencies
└── README.md                      # Project documentation
