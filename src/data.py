
import pandas as pd

def read_orders(path):
    return pd.read_csv(path)

def read_tickets(path):
    return pd.read_csv(path)

def audit_orders(df):
    audit = {
        "shape": df.shape,
        "data_types": df.dtypes,
        "missing_values": df.isnull().sum(),
        "duplicate_rows": df.duplicated().sum(),
        "numeric_summary": df.describe()
    }

    return audit

def clean_orders(df):

    # Original data ko change hone se bachana
    cleaned = df.copy()

    # Exact duplicate rows hatana
    cleaned = cleaned.drop_duplicates(keep="first")

    # Date ko actual datetime mein convert karna
    cleaned["order_date"] = pd.to_datetime(
        cleaned["order_date"],
        format="%d-%m-%Y"
    )

    # Missing values ko median se fill karna
    rating_median = cleaned["restaurant_rating"].median()
    age_median = cleaned["customer_age"].median()

    cleaned["restaurant_rating"] = cleaned["restaurant_rating"].fillna(
        rating_median
    )

    cleaned["customer_age"] = cleaned["customer_age"].fillna(
        age_median
    )

    # IQR se high-value orders identify karna
    q1 = cleaned["order_value_inr"].quantile(0.25)
    q3 = cleaned["order_value_inr"].quantile(0.75)

    iqr = q3 - q1

    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    cleaned["is_high_value_order"] = (
        (cleaned["order_value_inr"] < lower_fence) |
        (cleaned["order_value_inr"] > upper_fence)
    )

    return cleaned
