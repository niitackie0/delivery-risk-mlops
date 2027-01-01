"""Turn processed orders into model features. Used by both training and the API."""

import numpy as np
import pandas as pd

PRIOR_LATE_RATE = 0.09  # late rate in the training period (2017-01 to 2018-03), rounded
PRIOR_WEIGHT = 20  # the prior counts as much as 20 past orders

LOG_COLUMNS = [
    "total_price",
    "total_freight",
    "total_weight_g",
    "total_volume_cm3",
    "distance_km",
]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    purchase = out["order_purchase_timestamp"]
    out["purchase_weekday"] = purchase.dt.day_of_week  # 0 = Monday
    out["purchase_hour"] = purchase.dt.hour
    out["purchase_month"] = purchase.dt.month
    return out


def add_seller_history(df: pd.DataFrame) -> pd.DataFrame:
    # Running totals per seller, in the order the deliveries happened.
    history = df[["seller_id", "delivered_at", "late"]].sort_values("delivered_at")
    by_seller = history.groupby("seller_id")
    history["seller_past_orders"] = by_seller.cumcount() + 1
    history["seller_past_late"] = by_seller["late"].cumsum()

    # For each order, take the seller's latest totals from strictly before the purchase.
    out = pd.merge_asof(
        df.sort_values("order_purchase_timestamp", kind="stable"),
        history.drop(columns="late"),
        left_on="order_purchase_timestamp",
        right_on="delivered_at",
        by="seller_id",
        allow_exact_matches=False,
        suffixes=("", "_history"),
    ).drop(columns="delivered_at_history")

    new_columns = ["seller_past_orders", "seller_past_late"]
    out[new_columns] = out[new_columns].fillna(0).astype(int)
    return out


def add_seller_late_rate(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    late = out["seller_past_late"] + PRIOR_WEIGHT * PRIOR_LATE_RATE
    total = out["seller_past_orders"] + PRIOR_WEIGHT
    out["seller_late_rate"] = late / total
    return out


def add_order_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["freight_share"] = out["total_freight"] / out["total_price"]
    for col in LOG_COLUMNS:
        out[f"log_{col}"] = np.log1p(out[col])
    return out


def add_peak_season_flag(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    day = out["order_purchase_timestamp"].dt.normalize()
    november_1 = pd.to_datetime(day.dt.year.astype(str) + "-11-01")
    # Black Friday is the day after the fourth Thursday of November (weekday 3).
    first_thursday = november_1 + pd.to_timedelta((3 - november_1.dt.day_of_week) % 7, unit="D")
    black_friday = first_thursday + pd.Timedelta(days=22)
    christmas = november_1 + pd.Timedelta(days=54)
    out["is_peak_season"] = day.between(black_friday, christmas).astype(int)
    return out


CATEGORICAL_COLUMNS = ["customer_state", "seller_state", "main_category"]

FEATURE_COLUMNS = [
    "promised_days",
    "same_state",
    "n_items",
    "n_sellers",
    "freight_share",
    *[f"log_{col}" for col in LOG_COLUMNS],
    "purchase_weekday",
    "purchase_hour",
    "purchase_month",
    "is_peak_season",
    "seller_past_orders",
    "seller_late_rate",
    "promised_days",
    *CATEGORICAL_COLUMNS,
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the model inputs. Needs seller_past_orders and seller_past_late in df."""
    out = add_time_features(df)
    out = add_seller_late_rate(out)
    out = add_order_features(out)
    out = add_peak_season_flag(out)
    for col in CATEGORICAL_COLUMNS:
        out[col] = out[col].fillna("unknown").astype("category")
    return out[FEATURE_COLUMNS]
