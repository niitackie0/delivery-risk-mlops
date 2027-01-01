"""Load the Olist tables and build one row per delivered order.

Everything in the output is known at purchase time, except the columns in
LABEL_COLUMNS, which exist only to build the target and to compute seller
history without leakage. They must never be used as model features.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

# Columns that are only known after purchase. features.py must never use them.
LEAKAGE_COLUMNS = {
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "review_score",
    "review_comment_title",
    "review_comment_message",
    "review_creation_date",
    "review_answer_timestamp",
    "payment_installments",  # chosen at checkout, but kept out to stay strict
}

# Kept in the processed table for the target and for time-aware seller history.
LABEL_COLUMNS = ["delivered_at", "late"]


def _read(name: str, raw_dir: Path) -> pd.DataFrame:
    return pd.read_csv(raw_dir / f"olist_{name}_dataset.csv")


def _zip_centroids(geo: pd.DataFrame) -> pd.DataFrame:
    """Median lat/lng per 5-digit zip prefix, filtering points outside Brazil."""
    geo = geo[geo["geolocation_lat"].between(-34, 6) & geo["geolocation_lng"].between(-74, -34)]
    return (
        geo.groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]]
        .median()
        .rename(columns={"geolocation_lat": "lat", "geolocation_lng": "lng"})
    )


def haversine_km(lat1, lng1, lat2, lng2) -> np.ndarray:
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    )
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def build_orders(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    orders = _read("orders", raw_dir)
    items = _read("order_items", raw_dir)
    customers = _read("customers", raw_dir)
    sellers = _read("sellers", raw_dir)
    products = _read("products", raw_dir)
    geo = _read("geolocation", raw_dir)
    translation = pd.read_csv(raw_dir / "product_category_name_translation.csv")

    date_cols = [
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
    for col in date_cols:
        orders[col] = pd.to_datetime(orders[col])

    orders = orders[
        (orders["order_status"] == "delivered") & orders["order_delivered_customer_date"].notna()
    ].copy()

    # Item level: product size, English category, seller location.
    products = products.merge(translation, on="product_category_name", how="left")
    products["volume_cm3"] = (
        products["product_length_cm"] * products["product_height_cm"] * products["product_width_cm"]
    )
    items = items.merge(
        products[["product_id", "product_category_name_english", "product_weight_g", "volume_cm3"]],
        on="product_id",
        how="left",
    ).merge(sellers, on="seller_id", how="left")

    # The main item (highest price) decides the order's seller and category.
    main = (
        items.sort_values(["order_id", "price"], ascending=[True, False])
        .drop_duplicates("order_id")[
            [
                "order_id",
                "seller_id",
                "seller_zip_code_prefix",
                "seller_state",
                "product_category_name_english",
            ]
        ]
        .rename(columns={"product_category_name_english": "main_category"})
    )
    agg = items.groupby("order_id").agg(
        n_items=("order_item_id", "count"),
        n_sellers=("seller_id", "nunique"),
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
        total_weight_g=("product_weight_g", "sum"),
        total_volume_cm3=("volume_cm3", "sum"),
    )

    df = (
        orders.merge(customers, on="customer_id", how="left")
        .merge(main, on="order_id", how="inner")
        .merge(agg, on="order_id", how="left")
    )

    # Distance between seller and customer zip-prefix centroids.
    cent = _zip_centroids(geo)
    s = cent.reindex(df["seller_zip_code_prefix"]).to_numpy()
    c = cent.reindex(df["customer_zip_code_prefix"]).to_numpy()
    df["distance_km"] = haversine_km(s[:, 0], s[:, 1], c[:, 0], c[:, 1])

    purchase = df["order_purchase_timestamp"]
    df["promised_days"] = (
        df["order_estimated_delivery_date"] - purchase
    ).dt.total_seconds() / 86400
    df["same_state"] = (df["seller_state"] == df["customer_state"]).astype(int)

    df["delivered_at"] = df["order_delivered_customer_date"]
    df["late"] = (df["order_delivered_customer_date"] > df["order_estimated_delivery_date"]).astype(
        int
    )

    keep = [
        "order_id",
        "order_purchase_timestamp",
        "order_estimated_delivery_date",
        "customer_zip_code_prefix",
        "customer_state",
        "seller_id",
        "seller_zip_code_prefix",
        "seller_state",
        "main_category",
        "n_items",
        "n_sellers",
        "total_price",
        "total_freight",
        "total_weight_g",
        "total_volume_cm3",
        "distance_km",
        "promised_days",
        "same_state",
        *LABEL_COLUMNS,
    ]
    out = df[keep].sort_values("order_purchase_timestamp").reset_index(drop=True)
    assert not LEAKAGE_COLUMNS & set(out.columns), "leakage column in processed table"
    return out


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df = build_orders()
    path = PROCESSED_DIR / "orders.parquet"
    df.to_parquet(path, index=False)
    print(f"wrote {path}: {len(df):,} orders")
    print(f"late rate: {df['late'].mean():.2%}")
    print(
        "purchase range:",
        df["order_purchase_timestamp"].min().date(),
        "to",
        df["order_purchase_timestamp"].max().date(),
    )
    print("missing distance:", f"{df['distance_km'].isna().mean():.2%}")


if __name__ == "__main__":
    main()
