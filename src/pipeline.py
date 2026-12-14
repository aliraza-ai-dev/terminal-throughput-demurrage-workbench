import numpy as np
import pandas as pd


def load_raw_dispatches(n_rows: int = 600, seed: int = 101) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    terminals = ["Jebel Ali Terminal", "Fujairah Hub", "Mussafah Depot"]
    stations = [f"ST-{i:02d}" for i in range(1, 13)]
    fuels = ["Super 98", "Special 95", "Diesel"]

    raw_df = pd.DataFrame({
        "dispatch_id": np.arange(5000, 5000 + n_rows),
        "dispatch_date": rng.choice(pd.date_range("2026-07-01", "2026-10-31", freq="D"), size=n_rows),
        "terminal": rng.choice(terminals, size=n_rows),
        "station_id": rng.choice(stations, size=n_rows),
        "fuel_type": rng.choice(fuels, size=n_rows, p=[0.30, 0.45, 0.25]),
        "tank_stock_before_kl": np.round(rng.normal(loc=28.0, scale=11.0, size=n_rows), 2),
        "delivered_kl": np.round(
            rng.choice([18.0, 24.0, 32.0, 36.0, -5.0, 0.0], size=n_rows, p=[0.22, 0.30, 0.25, 0.15, 0.04, 0.04]),
            2,
        ),
        "daily_demand_kl": np.round(rng.gamma(shape=4.0, scale=1.8, size=n_rows), 2),
        "promised_sla_hrs": rng.choice([6.0, 8.0, 12.0], size=n_rows),
        "actual_delivery_hrs": np.round(rng.normal(loc=7.5, scale=2.8, size=n_rows), 2),
    })

    raw_df.loc[rng.choice(n_rows, size=12, replace=False), "actual_delivery_hrs"] = -2.5
    raw_df.loc[rng.choice(n_rows, size=10, replace=False), "tank_stock_before_kl"] = -4.0
    raw_df.loc[rng.choice(n_rows, size=28, replace=False), "tank_stock_before_kl"] = np.nan
    raw_df.loc[rng.choice(n_rows, size=22, replace=False), "daily_demand_kl"] = np.nan

    return pd.concat([raw_df, raw_df.iloc[[3, 19, 47, 102]]], ignore_index=True)


def clean_and_engineer_dispatches(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    audit = {
        "raw_rows": int(len(raw_df)),
        "exact_duplicates_removed": int(raw_df.duplicated().sum()),
        "missing_tank_before": int(raw_df["tank_stock_before_kl"].isna().sum()),
        "missing_demand_before": int(raw_df["daily_demand_kl"].isna().sum()),
        "invalid_delivery_hrs_before": int((raw_df["actual_delivery_hrs"] <= 0).sum()),
        "negative_delivered_kl_before": int((raw_df["delivered_kl"] < 0).sum()),
    }

    df = (
        raw_df.drop_duplicates()
        .assign(
            dispatch_date=lambda d: pd.to_datetime(d["dispatch_date"]),
            actual_delivery_hrs=lambda d: d["actual_delivery_hrs"].where(d["actual_delivery_hrs"] > 0, np.nan),
            delivered_kl=lambda d: d["delivered_kl"].where(d["delivered_kl"] >= 0, np.nan),
            tank_stock_before_kl=lambda d: d["tank_stock_before_kl"].where(d["tank_stock_before_kl"] >= 0, np.nan),
        )
        .sort_values(["station_id", "fuel_type", "dispatch_date"])
        .reset_index(drop=True)
    )

    group_cols = ["station_id", "fuel_type"]
    for col in ["tank_stock_before_kl", "daily_demand_kl", "delivered_kl", "actual_delivery_hrs"]:
        grp_med = df.groupby(group_cols)[col].transform("median")
        df[col] = df[col].fillna(grp_med).fillna(df[col].median()).round(2)

    df = df.assign(
        post_delivery_stock_kl=lambda d: (d["tank_stock_before_kl"] + d["delivered_kl"]).round(2),
        days_of_cover=lambda d: np.where(
            d["daily_demand_kl"] > 0.1,
            (d["post_delivery_stock_kl"] / d["daily_demand_kl"]).round(2),
            0.0,
        ),
        sla_delay_hrs=lambda d: (d["actual_delivery_hrs"] - d["promised_sla_hrs"]).round(2),
        sla_breached=lambda d: (d["actual_delivery_hrs"] > d["promised_sla_hrs"]).astype(int),
        low_cover_flag=lambda d: (d["days_of_cover"] < 3.0).astype(int),
    )

    audit["clean_rows"] = int(len(df))
    audit["remaining_nans"] = int(df.isna().sum().sum())
    return df, audit