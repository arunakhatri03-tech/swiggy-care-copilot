
import pandas as pd

def build_features(df):

    features = df.copy()

    # 1. Date-time features
    features["order_month"] = features["order_date"].dt.month
    features["order_dayofweek"] = features["order_date"].dt.dayofweek
    features["is_weekend"] = features["order_dayofweek"].isin([5, 6])

    # 2. Derived features
    features["delay_min"] = (
        features["actual_delivery_min"] -
        features["promised_eta_min"]
    )

    features["delay_ratio"] = (
        features["delay_min"] /
        features["promised_eta_min"]
    )

    features["value_per_item"] = (
        features["order_value_inr"] /
        features["items_count"]
    )

    # 3. Distance bands
    bins = [0, 2, 5, 8, 11, 15]

    labels = [
        "Very Short",
        "Short",
        "Medium",
        "Long",
        "Very Long"
    ]

    features["distance_band"] = pd.cut(
        features["delivery_distance_km"],
        bins=bins,
        labels=labels,
        include_lowest=True
    )

    # 4. Membership ordinal encoding
    membership_mapping = {
        "Basic": 0,
        "Silver": 1,
        "Gold": 2
    }

    features["membership_level_code"] = (
        features["membership_level"].map(membership_mapping)
    )

    # 5. One-hot encoding
    features = pd.get_dummies(
        features,
        columns=[
            "city_tier",
            "cuisine_category",
            "payment_mode",
            "weather"
        ],
        dtype=int
    )

    return features
