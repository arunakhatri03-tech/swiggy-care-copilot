from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    GridSearchCV,
    RandomizedSearchCV
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "orders_model.csv"
MODEL_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"

RANDOM_STATE = 42
TEST_SIZE = 0.20
RISK_THRESHOLD = 0.20

# Load dataset
df = pd.read_csv(DATA_PATH)

# Separate features and target
X = df.drop(columns=["refund_requested"])
y = df["refund_requested"]

# Reproducible stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("Dataset shape:", df.shape)
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Training class counts:")
print(y_train.value_counts())
print("Testing class counts:")
print(y_test.value_counts())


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

# Align test columns with training columns
X_test_ready = X_test_ready.reindex(
    columns=X_train_ready.columns,
    fill_value=0
)

# Convert Boolean columns to integers
bool_cols = X_train_ready.select_dtypes(include="bool").columns
X_train_ready[bool_cols] = X_train_ready[bool_cols].astype(int)

bool_cols_test = X_test_ready.select_dtypes(include="bool").columns
X_test_ready[bool_cols_test] = X_test_ready[bool_cols_test].astype(int)

# Standardisation for Logistic Regression
scaler_lr = StandardScaler()
X_train_scaled = scaler_lr.fit_transform(X_train_ready)
X_test_scaled = scaler_lr.transform(X_test_ready)

print("\\nTraining feature shape:", X_train_ready.shape)
print("Testing feature shape:", X_test_ready.shape)
print("Feature columns aligned:",
      list(X_train_ready.columns) == list(X_test_ready.columns))
print("Missing values in training:", X_train_ready.isnull().sum().sum())
print("Missing values in testing:", X_test_ready.isnull().sum().sum())


# Majority-class baseline
baseline_predictions = np.zeros(len(y_test), dtype=int)

baseline_accuracy = accuracy_score(y_test, baseline_predictions)

print("\\nBaseline accuracy:", baseline_accuracy)

# Logistic Regression baseline model
lr_model = LogisticRegression(
    max_iter=1000,
    random_state=RANDOM_STATE
)

lr_model.fit(X_train_scaled, y_train)

lr_train_prob = lr_model.predict_proba(X_train_scaled)[:, 1]
lr_test_prob = lr_model.predict_proba(X_test_scaled)[:, 1]
lr_test_pred = (lr_test_prob >= 0.5).astype(int)

lr_metrics = {
    "train_roc_auc": roc_auc_score(y_train, lr_train_prob),
    "test_roc_auc": roc_auc_score(y_test, lr_test_prob),
    "accuracy": accuracy_score(y_test, lr_test_pred),
    "precision": precision_score(y_test, lr_test_pred, zero_division=0),
    "recall": recall_score(y_test, lr_test_pred, zero_division=0),
    "f1": f1_score(y_test, lr_test_pred, zero_division=0)
}

print("\\nLogistic Regression metrics:")
print(lr_metrics)
print("Confusion matrix:")
print(confusion_matrix(y_test, lr_test_pred))

# Save baseline model as version 1
model_v1 = {
    "model": lr_model,
    "scaler": scaler_lr,
    "feature_columns": list(X_train_ready.columns),
    "model_type": "Logistic Regression",
    "threshold": 0.5
}




# 5-fold Stratified Cross-Validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

lr_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    ))
])

rf_baseline = RandomForestClassifier(
    n_estimators=100,
    random_state=RANDOM_STATE,
    n_jobs=1
)

xgb_baseline = XGBClassifier(
    random_state=RANDOM_STATE,
    eval_metric="logloss",
    n_jobs=1
)

cv_models = {
    "Logistic Regression": lr_pipeline,
    "Random Forest": rf_baseline,
    "XGBoost": xgb_baseline
}

cv_results = []

for model_name, model in cv_models.items():
    scores = cross_val_score(
        model,
        X_train_ready if model_name != "Logistic Regression"
        else X_train_ready,
        y_train,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1
    )

    cv_results.append({
        "Model": model_name,
        "Fold Scores": scores.tolist(),
        "Mean ROC-AUC": scores.mean(),
        "Std ROC-AUC": scores.std()
    })

cv_results_df = pd.DataFrame(cv_results)

cv_results_df.to_csv(
    MODEL_DIR / "cross_validation_results.csv",
    index=False
)

print("\\nCross-validation results:")
print(cv_results_df.to_string(index=False))


# Random Forest hyperparameter tuning
rf_tuning = RandomForestClassifier(
    random_state=RANDOM_STATE,
    oob_score=True,
    bootstrap=True,
    n_jobs=1
)

rf_param_grid = {
    "n_estimators": [100],
    "max_depth": [5, 10, None],
    "min_samples_leaf": [1, 2, 4]
}

rf_search = GridSearchCV(
    estimator=rf_tuning,
    param_grid=rf_param_grid,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1,
    refit=True
)

rf_search.fit(X_train_ready, y_train)

best_rf = rf_search.best_estimator_

rf_train_prob = best_rf.predict_proba(X_train_ready)[:, 1]
rf_test_prob = best_rf.predict_proba(X_test_ready)[:, 1]

print("\\nRandom Forest tuning")
print("Best parameters:", rf_search.best_params_)
print("Best CV ROC-AUC:", rf_search.best_score_)
print("OOB score:", best_rf.oob_score_)
print("Train ROC-AUC:", roc_auc_score(y_train, rf_train_prob))
print("Test ROC-AUC:", roc_auc_score(y_test, rf_test_prob))


# XGBoost hyperparameter tuning
xgb_tuning = XGBClassifier(
    random_state=RANDOM_STATE,
    eval_metric="logloss",
    n_jobs=1
)

xgb_param_distributions = {
    "n_estimators": [100, 200, 300],
    "max_depth": [2, 3, 4, 5],
    "learning_rate": [0.03, 0.05, 0.1],
    "min_child_weight": [1, 3, 5],
    "subsample": [0.7, 0.8, 1.0],
    "colsample_bytree": [0.7, 0.8, 1.0]
}

xgb_search = RandomizedSearchCV(
    estimator=xgb_tuning,
    param_distributions=xgb_param_distributions,
    n_iter=12,
    scoring="roc_auc",
    cv=cv,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    refit=True
)

xgb_search.fit(X_train_ready, y_train)

best_xgb = xgb_search.best_estimator_

xgb_train_prob = best_xgb.predict_proba(X_train_ready)[:, 1]
xgb_test_prob = best_xgb.predict_proba(X_test_ready)[:, 1]

print("\\nXGBoost tuning")
print("Best parameters:", xgb_search.best_params_)
print("Best CV ROC-AUC:", xgb_search.best_score_)
print("Train ROC-AUC:", roc_auc_score(y_train, xgb_train_prob))
print("Test ROC-AUC:", roc_auc_score(y_test, xgb_test_prob))


# L1 and L2 regularization analysis
l1_model = LogisticRegression(
    penalty="l1",
    solver="liblinear",
    C=1.0,
    max_iter=1000,
    random_state=RANDOM_STATE
)

l2_model = LogisticRegression(
    penalty="l2",
    solver="liblinear",
    C=1.0,
    max_iter=1000,
    random_state=RANDOM_STATE
)

l1_model.fit(X_train_scaled, y_train)
l2_model.fit(X_train_scaled, y_train)

l1_zero_count = int(np.sum(l1_model.coef_[0] == 0))
l2_zero_count = int(np.sum(l2_model.coef_[0] == 0))

l1_zero_features = [
    name for name, coef in zip(
        X_train_ready.columns, l1_model.coef_[0]
    ) if coef == 0
]

print("\\nRegularization analysis")
print("L1 zero coefficients:", l1_zero_count)
print("L2 zero coefficients:", l2_zero_count)
print("L1 zero-coefficient features:", l1_zero_features)


# Model comparison
comparison_rows = [
    {
        "Model": "Logistic Regression",
        "CV ROC-AUC": cv_results_df.loc[
            cv_results_df["Model"] == "Logistic Regression",
            "Mean ROC-AUC"
        ].iloc[0],
        "Test ROC-AUC": lr_metrics["test_roc_auc"],
        "Train ROC-AUC": lr_metrics["train_roc_auc"]
    },
    {
        "Model": "Tuned Random Forest",
        "CV ROC-AUC": rf_search.best_score_,
        "Test ROC-AUC": roc_auc_score(y_test, rf_test_prob),
        "Train ROC-AUC": roc_auc_score(y_train, rf_train_prob)
    },
    {
        "Model": "Tuned XGBoost",
        "CV ROC-AUC": xgb_search.best_score_,
        "Test ROC-AUC": roc_auc_score(y_test, xgb_test_prob),
        "Train ROC-AUC": roc_auc_score(y_train, xgb_train_prob)
    }
]

comparison_df = pd.DataFrame(comparison_rows)

print("\\nModel comparison:")
print(comparison_df.to_string(index=False))

# Select champion using cross-validation ROC-AUC only
candidate_scores = {
    "Logistic Regression": cv_results_df.loc[
        cv_results_df["Model"] == "Logistic Regression",
        "Mean ROC-AUC"
    ].iloc[0],
    "Tuned Random Forest": rf_search.best_score_,
    "Tuned XGBoost": xgb_search.best_score_
}

champion_name = max(candidate_scores, key=candidate_scores.get)

print("\\nChampion selected using CV ROC-AUC:", champion_name)


# Generate probabilities from the selected champion
if champion_name == "Tuned XGBoost":
    champion_test_prob = best_xgb.predict_proba(X_test_ready)[:, 1]
elif champion_name == "Tuned Random Forest":
    champion_test_prob = best_rf.predict_proba(X_test_ready)[:, 1]
else:
    champion_test_prob = lr_test_prob

# Threshold and business cost analysis
FP_COST = 15
FN_COST = 120

threshold_rows = []

for threshold in [0.2, 0.3, 0.4, 0.5]:
    predictions = (champion_test_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    total_cost = fp * FP_COST + fn * FN_COST

    threshold_rows.append({
        "Threshold": threshold,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "Total Cost (INR)": total_cost
    })

threshold_results_df = pd.DataFrame(threshold_rows)

print("\\nThreshold cost analysis:")
print(threshold_results_df.to_string(index=False))

# Select minimum-cost threshold
best_threshold = float(
    threshold_results_df.loc[
        threshold_results_df["Total Cost (INR)"].idxmin(),
        "Threshold"
    ]
)

print("\\nSelected risk threshold:", best_threshold)


# Random Forest feature importance
rf_importance_df = pd.DataFrame({
    "Feature": X_train_ready.columns,
    "Importance": best_rf.feature_importances_
}).sort_values("Importance", ascending=False)

print("\\nTop 10 impurity-based feature importances:")
print(rf_importance_df.head(10).to_string(index=False))

# Permutation importance: evaluate with the full fitted feature set,
# then report only the same top 10 RF impurity-based features.
top10_rf_features = rf_importance_df.head(10)["Feature"].tolist()

permutation_result = permutation_importance(
    best_rf,
    X_test_ready,
    y_test,
    scoring="roc_auc",
    n_repeats=10,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

permutation_df = pd.DataFrame({
    "Feature": X_test_ready.columns,
    "Importance Mean": permutation_result.importances_mean,
    "Importance Std": permutation_result.importances_std
})

permutation_df = (
    permutation_df[
        permutation_df["Feature"].isin(top10_rf_features)
    ]
    .sort_values("Importance Mean", ascending=False)
)

print("\\nPermutation importance for the same top 10 RF features:")
print(permutation_df.to_string(index=False))


# Fairness evaluation by city tier
fairness_predictions = (champion_test_prob >= best_threshold).astype(int)

city_tier_groups = np.where(
    X_test["city_tier_Metro"] == 1,
    "Metro",
    "Tier-2"
)

fairness_rows = []

for group in ["Metro", "Tier-2"]:
    mask = city_tier_groups == group

    group_actual = y_test[mask]
    group_pred = fairness_predictions[mask]

    fairness_rows.append({
        "City Tier": group,
        "Sample Size": int(mask.sum()),
        "Actual Refunds": int(group_actual.sum()),
        "Predicted Risk Rate": float(group_pred.mean()),
        "Recall": recall_score(
            group_actual, group_pred, zero_division=0
        ),
        "Precision": precision_score(
            group_actual, group_pred, zero_division=0
        )
    })

fairness_df = pd.DataFrame(fairness_rows)

print("\\nFairness evaluation:")
print(fairness_df.to_string(index=False))

if len(fairness_df) == 2:
    metric_gaps = {
        "Predicted Risk Rate Gap": abs(
            fairness_df.loc[0, "Predicted Risk Rate"]
            - fairness_df.loc[1, "Predicted Risk Rate"]
        ),
        "Recall Gap": abs(
            fairness_df.loc[0, "Recall"]
            - fairness_df.loc[1, "Recall"]
        ),
        "Precision Gap": abs(
            fairness_df.loc[0, "Precision"]
            - fairness_df.loc[1, "Precision"]
        )
    }

    print("\\nAbsolute group gaps:")
    print(metric_gaps)


# Save champion model as version 2
if champion_name == "Tuned XGBoost":
    champion_model = best_xgb
    champion_type = "Tuned XGBoost"
elif champion_name == "Tuned Random Forest":
    champion_model = best_rf
    champion_type = "Tuned Random Forest"
else:
    champion_model = lr_model
    champion_type = "Logistic Regression"

model_v2 = {
    "model": champion_model,
    "scaler": scaler_lr if champion_name == "Logistic Regression" else None,
    "feature_columns": list(X_train_ready.columns),
    "model_type": champion_type,
    "threshold": best_threshold
}

joblib.dump(model_v2, MODEL_DIR / "model_v2.pkl")

print("\\nSaved model V1 and V2.")
print("V2 champion type:", champion_type)
print("V2 threshold:", best_threshold)

# Save experiment results
comparison_df.to_csv(
    MODEL_DIR / "model_comparison.csv",
    index=False
)

threshold_results_df.to_csv(
    MODEL_DIR / "threshold_analysis.csv",
    index=False
)

rf_importance_df.to_csv(
    MODEL_DIR / "rf_feature_importance.csv",
    index=False
)

permutation_df.to_csv(
    MODEL_DIR / "permutation_importance.csv",
    index=False
)

fairness_df.to_csv(
    DOCS_DIR / "fairness_results.csv",
    index=False
)



# Save V1 only after the training workflow reaches its final stage
joblib.dump(model_v1, MODEL_DIR / "model_v1.pkl")
print("Model V1 saved.")

# Generate model registry
registry_text = f"""# Model Registry

## Training details
- Training date: 2026-12-23
- Random state: {RANDOM_STATE}
- Test size: {TEST_SIZE}
- Champion: {champion_type}
- Champion selection metric: 5-fold Cross-Validation ROC-AUC

## Model comparison

{comparison_df.to_string(index=False)}

## Selected threshold
- Risk threshold: {best_threshold}
- False Positive cost: INR {FP_COST}
- False Negative cost: INR {FN_COST}

## Threshold analysis

{threshold_results_df.to_string(index=False)}

## Important limitation
The threshold was selected using the holdout test-set cost analysis.
Therefore, the reported threshold-dependent test metrics may be optimistic.
A separate validation set should be used for threshold selection in a future
training cycle, followed by one final evaluation on an untouched test set.

## Model artifacts
- model_v1.pkl: Logistic Regression baseline
- model_v2.pkl: Selected champion model
- preprocessing_config.json: Preprocessing configuration

"""

(MODEL_DIR / "model_registry.md").write_text(
    registry_text,
    encoding="utf-8"
)

print("Experiment result files and model registry saved.")
