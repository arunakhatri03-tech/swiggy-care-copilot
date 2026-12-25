
from pathlib import Path
import pandas as pd
import joblib

from features import build_features

ROOT = Path(__file__).resolve().parents[1]
RISK_THRESHOLD = 0.2


def load_model(version="v2"):
    version = str(version).lower().replace("model_", "").replace("v", "")

    if version not in ("1", "2"):
        raise ValueError("Version must be 'v1' or 'v2'.")

    model_path = ROOT / "models" / f"model_v{version}.pkl"
    return joblib.load(model_path)


def _prepare_features(orders, model_bundle):
    orders = orders.copy()

    if "refund_requested" in orders.columns:
        orders = orders.drop(columns=["refund_requested"])

    orders["order_date"] = pd.to_datetime(
         orders["order_date"], format="%Y-%m-%d", errors="raise"
         )

    segments_path = ROOT / "data" / "processed" / "customer_segments.csv"
    customer_segments = pd.read_csv(segments_path)

    orders = orders.merge(
        customer_segments,
        on="customer_id",
        how="left",
        validate="many_to_one"
    )

    if orders["segment"].isna().any():
        missing_ids = orders.loc[
            orders["segment"].isna(), "customer_id"
        ].unique().tolist()
        raise ValueError(f"Customer segment not found for: {missing_ids}")

    features = build_features(orders)

    columns_to_drop = [
        "order_id",
        "customer_id",
        "order_date",
        "membership_level"
    ]

    X = features.drop(columns=columns_to_drop, errors="ignore")

    categorical_cols = ["city", "distance_band", "segment"]
    X = pd.get_dummies(
        X,
        columns=categorical_cols,
        dtype=int
    )

    feature_columns = model_bundle["feature_columns"]
    X = X.reindex(columns=feature_columns, fill_value=0)

    bool_cols = X.select_dtypes(include="bool").columns
    X[bool_cols] = X[bool_cols].astype(int)

    return X


def _predict_probabilities(X, model_bundle):
    scaler = model_bundle.get("scaler")

    if scaler is not None:
        X = scaler.transform(X)

    return model_bundle["model"].predict_proba(X)[:, 1]


def predict_one(order_dict):
    model_bundle = load_model("v2")

    order_df = pd.DataFrame([order_dict])
    X = _prepare_features(order_df, model_bundle)

    probability = _predict_probabilities(X, model_bundle)[0]
    return float(probability)


def predict_batch(input_csv, output_csv):
    model_bundle = load_model("v2")

    orders = pd.read_csv(input_csv)
    X = _prepare_features(orders, model_bundle)

    probabilities = _predict_probabilities(X, model_bundle)
    risk_threshold = model_bundle.get("threshold", RISK_THRESHOLD)

    results = orders[["order_id", "customer_id"]].copy()
    results["refund_risk_probability"] = probabilities
    results["refund_risk_flag"] = (
        results["refund_risk_probability"] >= risk_threshold
    ).astype(int)

    results.to_csv(output_csv, index=False)
    return results
