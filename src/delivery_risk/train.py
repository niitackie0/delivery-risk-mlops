"""Train the late-delivery models."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from delivery_risk.data import PROCESSED_DIR
from delivery_risk.features import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    add_seller_history,
    build_features,
)

# Each period includes its start date and stops just before its end date.
SPLITS = {
    "train": ("2017-01-01", "2018-04-01"),
    "validate": ("2018-04-01", "2018-06-01"),
    "test": ("2018-06-01", "2018-09-01"),
}


def split_by_time(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    purchase = df["order_purchase_timestamp"]
    return {
        name: df[(purchase >= start) & (purchase < end)] for name, (start, end) in SPLITS.items()
    }


def make_baseline() -> Pipeline:
    numeric_columns = [col for col in FEATURE_COLUMNS if col not in CATEGORICAL_COLUMNS]
    prepare = ColumnTransformer(
        [
            ("numbers", make_pipeline(SimpleImputer(), StandardScaler()), numeric_columns),
            ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
        ]
    )
    return make_pipeline(prepare, LogisticRegression(max_iter=1000))


def main() -> None:
    orders = add_seller_history(pd.read_parquet(PROCESSED_DIR / "orders.parquet"))
    splits = split_by_time(orders)
    train, validate = splits["train"], splits["validate"]

    model = make_baseline()
    model.fit(build_features(train), train["late"])
    late_probability = model.predict_proba(build_features(validate))[:, 1]
    pr_auc = average_precision_score(validate["late"], late_probability)

    print(f"validation late rate: {validate['late'].mean():.3f}")
    print(f"baseline PR-AUC:      {pr_auc:.3f}")


if __name__ == "__main__":
    main()
