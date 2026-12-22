
from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Project folder
ROOT = Path(__file__).resolve().parents[1]

# Load data
df = pd.read_csv(ROOT / "data/processed/orders_model.csv")

# Separate features and target
X = df.drop(columns=["refund_requested"])
y = df["refund_requested"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Remove identifiers and redundant columns
columns_to_drop = [
    "order_id",
    "customer_id",
    "order_date",
    "membership_level"
]

X_train_ready = X_train.drop(columns=columns_to_drop).copy()
X_test_ready = X_test.drop(columns=columns_to_drop).copy()

# One-hot encoding
categorical_cols = ["city", "distance_band", "segment"]

X_train_ready = pd.get_dummies(
    X_train_ready,
    columns=categorical_cols,
    dtype=int
)

X_test_ready = pd.get_dummies(
    X_test_ready,
    columns=categorical_cols,
    dtype=int
)

X_test_ready = X_test_ready.reindex(
    columns=X_train_ready.columns,
    fill_value=0
)

# Convert only Boolean columns to integers
bool_cols = X_train_ready.select_dtypes(include="bool").columns
X_train_ready[bool_cols] = X_train_ready[bool_cols].astype(int)

bool_cols_test = X_test_ready.select_dtypes(include="bool").columns
X_test_ready[bool_cols_test] = X_test_ready[bool_cols_test].astype(int)

# Standardisation: fit only on training data
scaler_lr = StandardScaler()

X_train_scaled = scaler_lr.fit_transform(X_train_ready)
X_test_scaled = scaler_lr.transform(X_test_ready)

# Baseline
baseline_predictions = [0] * len(y_test)

print("Training class counts:")
print(y_train.value_counts())

print("\nTesting class counts:")
print(y_test.value_counts())

print("\nBaseline accuracy:", accuracy_score(y_test, baseline_predictions))

# Logistic Regression
lr_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

lr_model.fit(X_train_scaled, y_train)

y_pred = lr_model.predict(X_test_scaled)
y_prob = lr_model.predict_proba(X_test_scaled)[:, 1]

print("\nLogistic Regression")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_prob))
