from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from src.pipeline import clean_and_engineer_dispatches, load_raw_dispatches

st.set_page_config(page_title="Fuel Terminal & Refill SLA Monitor", layout="wide")
sns.set_theme(style="whitegrid", context="notebook")


@st.cache_data
def get_data():
    raw = load_raw_dispatches(n_rows=600, seed=101)
    clean, audit = clean_and_engineer_dispatches(raw)
    return clean, audit


df, audit = get_data()

st.title("Fuel Retail Terminal, Depot Inventory & Refill SLA Monitor")
st.caption("Downstream Oil & Gas Supply Chain • Interactive Data Analyst Web App")

st.sidebar.header("Operational Filters")
terminals = sorted(df["terminal"].unique())
fuels = sorted(df["fuel_type"].unique())

sel_terminals = st.sidebar.multiselect("Supply Terminal", terminals, default=terminals)
sel_fuels = st.sidebar.multiselect("Fuel Type", fuels, default=fuels)
only_low_cover = st.sidebar.checkbox("Show only Low Stock-Cover (< 3 days)", value=False)
only_breached = st.sidebar.checkbox("Show only SLA Breached Dispatches", value=False)

sub = df[df["terminal"].isin(sel_terminals) & df["fuel_type"].isin(sel_fuels)]
if only_low_cover:
    sub = sub[sub["low_cover_flag"] == 1]
if only_breached:
    sub = sub[sub["sla_breached"] == 1]

if sub.empty:
    st.warning("No dispatch records match your current filters.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Filtered Dispatches", f"{len(sub):,}")
c2.metric("SLA Breach Rate", f"{sub['sla_breached'].mean() * 100:.1f}%")
c3.metric("Median Days of Cover", f"{sub['days_of_cover'].median():.2f} d")
c4.metric("Low-Cover Events (<3d)", f"{int(sub['low_cover_flag'].sum())}")

tab_ov, tab1, tab2, tab3, tab4 = st.tabs([
    "Overview",
    "Visual Analytics",
    "Dispatch Explorer",
    "Data Quality Audit",
    "Inspect Pipeline Code",
])

with tab_ov:
    st.subheader("Problem")
    st.write(
        "Fuel terminals and retail stations face two operational risks at once: late deliveries that breach promised SLA windows "
        "and low post-delivery stock cover (< 3 days) that leaves stations exposed to stockouts. Raw dispatch logs contain "
        "duplicates, missing readings, and impossible negative values that distort averages."
    )
    st.subheader("Solution")
    st.write(
        "This monitor cleans raw dispatch and tank telemetry, calculates SLA delay and days of stock cover, and provides interactive "
        "filtering across terminals, fuel grades, SLA breaches, and low-cover risk."
    )
    st.subheader("Process")
    st.markdown(
        "- **1. Audit & Sanitize (`src/pipeline.py`):** Drop exact duplicates, parse dates, and convert impossible values (`<= 0` delivery hours or `< 0` stock/volume) into `NaN`.\n"
        "- **2. Group Imputation & Feature Engineering:** Impute missing numeric fields by `(station_id, fuel_type)` median and engineer `post_delivery_stock_kl`, `days_of_cover`, `sla_delay_hrs`, `sla_breached`, and `low_cover_flag`.\n"
        "- **3. Analyze & Prioritize:** Inspect SLA delay distributions, breach rates by terminal and fuel type, days-of-cover spread, and station-level low-cover risk."
    )

with tab1:
    r1_l, r1_r = st.columns(2)
    with r1_l:
        fig, ax = plt.subplots(figsize=(6.2, 4))
        sns.histplot(data=sub, x="sla_delay_hrs", bins=20, kde=True, color="steelblue", ax=ax)
        ax.axvline(0, color="crimson", linestyle="--", linewidth=1.5, label="On-Time Cutoff (0h)")
        ax.set_title("Delivery SLA Delay Distribution (Hours)")
        ax.set_xlabel("Actual - Promised Delivery Hours")
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with r1_r:
        fig, ax = plt.subplots(figsize=(6.2, 4))
        sns.barplot(data=sub, x="terminal", y="sla_breached", hue="fuel_type", errorbar=None, palette="Set2", ax=ax)
        ax.set_title("SLA Breach Rate by Terminal & Fuel Type")
        ax.set_xlabel("Supply Terminal")
        ax.set_ylabel("SLA Breach Rate")
        ax.set_ylim(0, 1.0)
        ax.tick_params(axis="x", rotation=15)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    r2_l, r2_r = st.columns(2)
    with r2_l:
        fig, ax = plt.subplots(figsize=(6.2, 4))
        sns.boxplot(data=sub, x="fuel_type", y="days_of_cover", hue="fuel_type", palette="pastel", legend=False, ax=ax)
        ax.axhline(3.0, color="darkorange", linestyle="--", linewidth=1.5, label="Low-Cover (< 3 days)")
        ax.set_title("Post-Delivery Days of Cover by Fuel Type")
        ax.set_xlabel("Fuel Type")
        ax.set_ylabel("Days of Cover")
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with r2_r:
        station_risk = (
            sub.groupby("station_id", as_index=False)
            .agg(
                dispatches=("dispatch_id", "count"),
                low_cover_rate=("low_cover_flag", "mean"),
                sla_breach_rate=("sla_breached", "mean"),
                median_cover_days=("days_of_cover", "median"),
            )
            .sort_values("low_cover_rate", ascending=False)
        )
        fig, ax = plt.subplots(figsize=(6.2, 4))
        sns.barplot(data=station_risk, x="station_id", y="low_cover_rate", hue="station_id", palette="flare", legend=False, ax=ax)
        ax.set_title("Low Stock-Cover Rate (< 3 Days) by Station")
        ax.set_xlabel("Station ID")
        ax.set_ylabel("Low-Cover Share")
        ax.tick_params(axis="x", rotation=30)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Station Risk Summary")
    st.dataframe(station_risk.round(3), use_container_width=True)

with tab2:
    st.dataframe(sub, use_container_width=True)

with tab3:
    st.json(audit)

with tab4:
    code_file = Path(__file__).resolve().parent / "src" / "pipeline.py"
    st.code(code_file.read_text(encoding="utf-8"), language="python")