"""The model may only see what is known at the moment of purchase."""

import pandas as pd

from delivery_risk.data import LABEL_COLUMNS, LEAKAGE_COLUMNS
from delivery_risk.features import FEATURE_COLUMNS, add_seller_history, build_features


def make_orders() -> pd.DataFrame:
    """Three orders from one seller. The second is delivered after the third is bought."""
    return pd.DataFrame(
        {
            "order_purchase_timestamp": pd.to_datetime(["2018-01-01", "2018-01-05", "2018-01-10"]),
            "delivered_at": pd.to_datetime(["2018-01-04", "2018-01-20", "2018-01-15"]),
            "late": [0, 1, 0],
            "seller_id": ["s1", "s1", "s1"],
            "promised_days": [10.0, 10.0, 10.0],
            "same_state": [1, 1, 1],
            "n_items": [1, 1, 1],
            "n_sellers": [1, 1, 1],
            "total_price": [100.0, 100.0, 100.0],
            "total_freight": [10.0, 10.0, 10.0],
            "total_weight_g": [500.0, 500.0, 500.0],
            "total_volume_cm3": [1000.0, 1000.0, 1000.0],
            "distance_km": [50.0, 50.0, 50.0],
            "customer_state": ["SP", "SP", "SP"],
            "seller_state": ["SP", "SP", "SP"],
            "main_category": ["toys", "toys", None],
        }
    )


def test_no_forbidden_column_is_a_feature():
    forbidden = LEAKAGE_COLUMNS | set(LABEL_COLUMNS)
    assert not forbidden & set(FEATURE_COLUMNS)


def test_build_features_works_without_labels():
    orders = add_seller_history(make_orders())
    with_labels = build_features(orders)
    without_labels = build_features(orders.drop(columns=LABEL_COLUMNS))
    pd.testing.assert_frame_equal(with_labels, without_labels)


def test_seller_history_ignores_future_deliveries():
    result = add_seller_history(make_orders())
    assert result["seller_past_orders"].tolist() == [0, 1, 1]
    assert result["seller_past_late"].tolist() == [0, 0, 0]


def test_delivery_at_purchase_time_does_not_count():
    orders = make_orders()
    orders.loc[0, "delivered_at"] = orders.loc[1, "order_purchase_timestamp"]
    result = add_seller_history(orders)
    assert result["seller_past_orders"].tolist() == [0, 0, 1]


def test_no_feature_is_listed_twice():
    assert len(FEATURE_COLUMNS) == len(set(FEATURE_COLUMNS))
