
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def build_customer_table(df):
    customer_table = df.groupby("customer_id").agg(
        orders_last_90d=("orders_last_90d", "first"),
        avg_order_value_inr=("avg_order_value_inr", "first"),
        customer_tenure_days=("customer_tenure_days", "first")
    ).reset_index()

    return customer_table


def evaluate_k_values(customer_table):
    columns = [
        "orders_last_90d",
        "avg_order_value_inr",
        "customer_tenure_days"
    ]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(customer_table[columns])

    results = []

    for k in range(2, 7):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(X_scaled)

        results.append({
            "K": k,
            "Inertia": model.inertia_,
            "Silhouette": silhouette_score(X_scaled, labels)
        })

    return pd.DataFrame(results)


def fit_customer_segments(customer_table, n_clusters=3):
    columns = [
        "orders_last_90d",
        "avg_order_value_inr",
        "customer_tenure_days"
    ]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(customer_table[columns])

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    customer_table = customer_table.copy()
    customer_table["segment"] = kmeans.fit_predict(X_scaled)

    customer_segments = customer_table[
        ["customer_id", "segment"]
    ].copy()

    return customer_table, customer_segments, scaler, kmeans


def build_segment_profile(customer_table, orders_model):
    profile = customer_table.groupby("segment").agg(
        number_of_customers=("customer_id", "nunique"),
        avg_orders_90d=("orders_last_90d", "mean"),
        avg_order_value=("avg_order_value_inr", "mean"),
        avg_tenure_days=("customer_tenure_days", "mean")
    )

    refund_rates = (
        orders_model.groupby("segment")["refund_requested"].mean() * 100
    )

    profile["refund_rate_percent"] = refund_rates

    segment_names = {
        0: "New & Low-Frequency",
        1: "Loyal Frequent",
        2: "High-Value Customers"
    }

    profile["business_name"] = profile.index.map(segment_names)

    return profile


def assign_segment(customer_id, customer_segments):
    match = customer_segments.loc[
        customer_segments["customer_id"] == customer_id,
        "segment"
    ]

    if match.empty:
        return None

    return int(match.iloc[0])
