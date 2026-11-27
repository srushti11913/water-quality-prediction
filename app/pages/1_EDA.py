import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from config import DATA_PATH, FEATURES

st.set_page_config(page_title="EDA - Water Quality", page_icon="📊", layout="wide")

st.title("📊 Exploratory Data Analysis")
st.write("Explore the Kaggle Water Potability dataset, distributions, and correlations.")
st.write("---")


@st.cache_data
def load_data():
    df_raw = pd.read_csv(DATA_PATH)
    df_clean = df_raw.copy()
    df_clean.fillna(df_clean.mean(numeric_only=True), inplace=True)
    return df_raw, df_clean


df_raw, df = load_data()

col1, col2, col3, col4 = st.columns(4)
potable_pct = (df["Potability"].mean() * 100)
col1.metric("Total Samples", f"{len(df):,}")
col2.metric("Features", len(FEATURES))
col3.metric("Potable (Safe)", f"{int((df['Potability'] == 1).sum()):,} ({potable_pct:.1f}%)")
col4.metric("Missing Values (Raw)", f"{int(df_raw.isnull().sum().sum()):,}")

with st.expander("Dataset Preview & Summary Statistics"):
    st.subheader("First 10 Rows")
    st.dataframe(df_raw.head(10), use_container_width=True)
    st.subheader("Missing Values per Column (Before Imputation)")
    missing_df = df_raw.isnull().sum().reset_index()
    missing_df.columns = ["Column", "Missing Count"]
    st.dataframe(missing_df, use_container_width=True, hide_index=True)
    st.subheader("Descriptive Statistics")
    st.dataframe(df.describe().T, use_container_width=True)

st.subheader("Target Distribution (Potability)")
col_left, col_right = st.columns([1, 1])

with col_left:
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["Potability"].value_counts().sort_index()
    bars = ax.bar(["Not Potable (0)", "Potable (1)"], counts.values, color=["#e74c3c", "#2ecc71"])
    ax.set_ylabel("Sample Count")
    ax.set_title("Water Potability Distribution")
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 25,
            f"{int(bar.get_height())}",
            ha="center",
            fontweight="bold",
        )
    st.pyplot(fig)
    plt.close(fig)

with col_right:
    st.markdown("""
    ### Key Water Quality Insights
    - **Missing Values:** `ph`, `Sulfate`, and `Trihalomethanes` contain missing values in the raw dataset, handled via mean imputation.
    - **Class Imbalance:** ~61% Not Potable (`0`) vs ~39% Potable (`1`), addressed with **SMOTE** during training.
    - **Low Linear Correlation:** Individual features have weak linear correlations with potability, making non-linear tree ensembles well-suited.
    - **Wide Variance & Outliers:** Features like `Solids` and `Conductivity` span wide ranges with notable outliers.
    """)

st.subheader("Feature Correlation Heatmap")
fig_corr, ax_corr = plt.subplots(figsize=(10, 6))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax_corr)
ax_corr.set_title("Feature Correlation Matrix")
st.pyplot(fig_corr)
plt.close(fig_corr)

st.subheader("Feature Distribution & Potability Comparison")
selected_feature = st.selectbox("Select a chemical parameter to inspect:", FEATURES)

c1, c2 = st.columns(2)
with c1:
    fig_hist, ax_hist = plt.subplots(figsize=(6, 4))
    sns.histplot(data=df, x=selected_feature, hue="Potability", kde=True, palette={0: "#e74c3c", 1: "#2ecc71"}, ax=ax_hist)
    ax_hist.set_title(f"{selected_feature} Distribution by Potability")
    st.pyplot(fig_hist)
    plt.close(fig_hist)

with c2:
    fig_box, ax_box = plt.subplots(figsize=(6, 4))
    sns.boxplot(data=df, x="Potability", y=selected_feature, hue="Potability", palette={0: "#e74c3c", 1: "#2ecc71"}, legend=False, ax=ax_box)
    ax_box.set_xticks([0, 1])
    ax_box.set_xticklabels(["Not Potable (0)", "Potable (1)"])
    ax_box.set_title(f"{selected_feature} Boxplot by Potability")
    st.pyplot(fig_box)
    plt.close(fig_box)
