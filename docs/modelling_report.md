
# Part B – Customer Segmentation and Refund Risk Modelling

## 1. Customer-Level Dataset

Customer-level data was created by grouping orders using customer_id.
The following three customer-level features were retained:

- orders_last_90d
- avg_order_value_inr
- customer_tenure_days

The first value of each feature was retained for each customer because these attributes were generated at customer level and repeated across order records.

Total unique customers: 1,048.

## 2. Feature Standardisation

StandardScaler was used to standardise the following three
numerical customer-level features before applying K-Means:

- orders_last_90d
- avg_order_value_inr
- customer_tenure_days

The scaler was fitted on the customer-level dataset and
the transformed values were used for K-Means clustering.

## 3. K-Means Evaluation

K-Means was evaluated for K values from 2 to 6 using random_state=42 and n_init=10.

| K | Inertia | Silhouette Score |
|---|---:|---:|
| 2 | 1473.63 | 0.5337 |
| 3 | 465.91 | 0.7000 |
| 4 | 362.45 | 0.5825 |
| 5 | 305.23 | 0.5777 |
| 6 | 260.35 | 0.4919 |

### Selected K = 3

K=3 was selected because it achieved the highest silhouette score of 0.7000, indicating better cluster separation than the other tested values. Inertia also dropped substantially from K=2 to K=3. Although inertia continued to decrease for higher K values, their silhouette scores were lower, so K=3 provided the strongest overall clustering result among the tested options.

## 4. Customer Segment Profiles

| Segment | Business Name | Customers | Avg. Orders (90d) | Avg. Order Value (INR) | Avg. Tenure (Days) | Refund Rate |
|---|---|---:|---:|---:|---:|---:|
| 0 | New & Low-Frequency | 366 | 2.22 | 325.95 | 60.99 | 11.41% |
| 1 | Loyal Frequent | 412 | 14.00 | 278.58 | 704.57 | 9.90% |
| 2 | High-Value Customers | 270 | 5.12 | 740.00 | 510.99 | 12.78% |

## 5. Business Interpretation

- Segment 0 contains relatively new customers with low order frequency.
- Segment 1 contains established customers with the highest order frequency and the lowest refund rate.
- Segment 2 contains customers with the highest average order value and the highest refund rate.

Refund rates are calculated at order level within each customer segment. These patterns describe associations in the generated dataset and do not establish causation.

## 6. Saved Outputs

- `data/processed/orders_model.csv` – order-level feature data with assigned customer segments.
- `data/processed/customer_segments.csv` – customer-to-segment mapping.
- `models/segmenter.pkl` – fitted StandardScaler and K-Means model.
- `src/segments.py` – reusable customer segmentation functions.

## 7. Refund Prediction — Initial Logistic Regression

### Train-test split
- Training rows: 3,200
- Testing rows: 800
- Training class counts: No refund = 2,858; Refund = 342.
- Testing class counts: No refund = 715; Refund = 85.
- Split: 80/20, random_state=42, stratified.

### Baseline
- Baseline accuracy: 89.375%.
- The baseline always predicts no refund.
- It misses all actual refund cases, so accuracy alone is misleading for this imbalanced dataset.

### Logistic Regression results
- Confusion matrix: [[713, 2], [67, 18]]
- Precision: 0.9000
- Recall: 0.2118
- F1 score: 0.3429
- ROC AUC: 0.7875

At the default 0.5 threshold, the model identifies only 18 of 85 actual refund cases. Further model comparisons, cross-validation, tuning and threshold-cost analysis are documented in the following sections.


## 8. Model Comparison and Cross-Validation

Five-fold StratifiedKFold cross-validation was performed with shuffle=True
and random_state=42. ROC-AUC was used as the evaluation metric.

| Model | Mean CV ROC-AUC | Standard Deviation |
|---|---:|---:|
| Logistic Regression | 0.7606 | 0.0291 |
| Random Forest | 0.7327 | 0.0151 |
| XGBoost | 0.7077 | 0.0092 |

### Untuned Holdout Results

| Model | Train ROC-AUC | Test ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7952 | 0.7875 | 0.9000 | 0.2118 | 0.3429 |
| Random Forest | 1.0000 | 0.7390 | 0.9000 | 0.2118 | 0.3429 |
| XGBoost | 1.0000 | 0.6957 | 0.7917 | 0.2235 | 0.3486 |

The untuned Random Forest and XGBoost showed large train-test ROC-AUC
gaps, indicating overfitting. Logistic Regression showed a smaller gap.


### Combined Model Comparison

| Model | Train ROC-AUC | Mean CV ROC-AUC | CV Std | Test ROC-AUC | Test Precision | Test Recall | Test F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7952 | 0.7606 | 0.0291 | 0.7875 | 0.9000 | 0.2118 | 0.3429 |
| Random Forest (untuned) | 1.0000 | 0.7327 | 0.0151 | 0.7390 | 0.9000 | 0.2118 | 0.3429 |
| XGBoost (untuned) | 1.0000 | 0.7077 | 0.0092 | 0.6957 | 0.7917 | 0.2235 | 0.3486 |

The tuned Random Forest and XGBoost cross-validation best scores and
their holdout test metrics are reported separately in Section 9.

### Train–Cross-Validation ROC-AUC Gap

The overfitting gap is calculated as Train ROC-AUC minus mean 5-fold Cross-Validation ROC-AUC.

| Model | Train ROC-AUC | Mean CV ROC-AUC | Overfitting Gap |
|---|---:|---:|---:|
| Logistic Regression | 0.795209 | 0.760581 | 0.034628 |
| Random Forest | 1.000000 | 0.732701 | 0.267299 |
| XGBoost | 1.000000 | 0.707708 | 0.292292 |
| Tuned Random Forest | 0.857871 | 0.757994 | 0.099877 |
| Tuned XGBoost | 0.820539 | 0.775868 | 0.044671 |

The untuned Random Forest and XGBoost show substantially larger train–CV gaps, indicating potential overfitting. Hyperparameter tuning reduced these gaps considerably. Tuned XGBoost has the highest mean CV ROC-AUC (0.775868) and a relatively small gap (0.044671), supporting its selection as the champion model.

## 9. Hyperparameter Tuning

### Random Forest

GridSearchCV was performed using five-fold cross-validation.
The grid contained 9 parameter combinations (1 x 3 x 3), resulting
in 45 total cross-validation fits.

Best parameters:

- n_estimators: 100
- max_depth: 5
- min_samples_leaf: 2

Best CV ROC-AUC: 0.7580

| Metric | Result |
|---|---:|
| Train ROC-AUC | 0.8579 |
| Test ROC-AUC | 0.7734 |
| Test Precision | 1.0000 |
| Test Recall | 0.1647 |
| Test F1 | 0.2828 |

Tuning reduced the train-test gap compared with the untuned Random Forest.

### XGBoost

RandomizedSearchCV was performed with 12 parameter combinations
and five-fold cross-validation, resulting in 60 total cross-validation
fits.

Best parameters:

- n_estimators: 100
- max_depth: 2
- learning_rate: 0.05
- min_child_weight: 3
- subsample: 1.0
- colsample_bytree: 1.0

Best CV ROC-AUC: 0.7759

| Metric | Result |
|---|---:|
| Train ROC-AUC | 0.8205 |
| Test ROC-AUC | 0.7941 |
| Test Precision | 0.9444 |
| Test Recall | 0.2000 |
| Test F1 | 0.3301 |

The tuned XGBoost had a smaller train-test gap than the untuned
XGBoost.

### Champion Selection

Tuned XGBoost was selected as the champion because its cross-validation
ROC-AUC of 0.7759 was the highest among the compared candidates
after tuning. The holdout test results were used for independent
evaluation, not for choosing the champion.

## 10. Threshold and Business Cost Analysis

The following cost assumptions were used:

- False Positive cost: INR 15
- False Negative cost: INR 120

Total Cost = (FP x INR 15) + (FN x INR 120)

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total Cost (INR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 650 | 65 | 46 | 39 | 0.3750 | 0.4588 | 0.4127 | 6495 |
| 0.3 | 697 | 18 | 59 | 26 | 0.5909 | 0.3059 | 0.4031 | 7350 |
| 0.4 | 712 | 3 | 64 | 21 | 0.8750 | 0.2471 | 0.3853 | 7725 |
| 0.5 | 714 | 1 | 68 | 17 | 0.9444 | 0.2000 | 0.3301 | 8175 |

Threshold 0.2 produced the lowest observed total cost of INR 6,495
and was selected as the operational risk threshold.

Limitation: this threshold-cost analysis used the held-out test set.
A separate validation set should be used for threshold selection in
a future iteration to avoid test-set decision bias.

## 11. Regularization Analysis

L1 and L2 Logistic Regression were compared using C=1.0
and the liblinear solver.

| Regularization | Exactly-zero coefficients |
|---|---:|
| L1 | 12 |
| L2 | 0 |

L1 set the following coefficients to exactly zero:

- promised_eta_min
- delay_ratio
- value_per_item
- city_tier_Tier-2
- cuisine_category_North Indian
- payment_mode_Card
- payment_mode_Wallet
- city_Chennai
- city_Jaipur
- distance_band_Short
- segment_1
- segment_2

L1 performed sparse feature selection in this experiment, whereas
L2 shrank coefficients without setting any exactly to zero.
Zero coefficients do not establish that these features are universally
unimportant.

## 12. Random Forest Feature Importance

The fitted Random Forest reported an OOB score of 0.904375.

Top features by impurity-based importance:

| Feature | Importance |
|---|---:|
| delay_ratio | 0.256489 |
| delay_min | 0.194754 |
| actual_delivery_min | 0.182686 |
| restaurant_rating | 0.039054 |
| delivery_distance_km | 0.029987 |
| order_hour | 0.029220 |
| value_per_item | 0.028295 |
| promised_eta_min | 0.027572 |
| avg_order_value_inr | 0.021892 |
| customer_tenure_days | 0.020534 |

Permutation importance was also evaluated on the test set using
ROC-AUC and 10 repeats.

| Feature | Permutation Importance |
|---|---:|
| delay_ratio | 0.062114 |
| restaurant_rating | 0.020035 |
| delay_min | 0.016688 |
| actual_delivery_min | 0.012698 |
| customer_tenure_days | 0.000518 |
| promised_eta_min | -0.001037 |
| value_per_item | -0.001379 |
| avg_order_value_inr | -0.001555 |
| delivery_distance_km | -0.003597 |
| order_hour | -0.004176 |

Both methods identified delivery-delay-related features as important.
Permutation importance measures the change in test ROC-AUC after
shuffling a feature. Small or negative values do not prove that a
feature is universally useless.

In this test-set evaluation, customer_tenure_days,
promised_eta_min, value_per_item, avg_order_value_inr,
delivery_distance_km and order_hour show near-zero or
negative permutation importance, indicating no detectable
independent predictive signal under this model and
evaluation setting.

## 13. Fairness Evaluation

The tuned XGBoost champion was evaluated at threshold 0.2
across Metro and Tier-2 city groups.

| Metric | Metro | Tier-2 |
|---|---:|---:|
| Sample size | 634 | 166 |
| Actual refunds | 67 | 18 |
| Predicted risk rate | 11.20% | 19.88% |
| Recall | 43.28% | 55.56% |
| Precision | 40.85% | 30.30% |

Absolute gaps:

| Metric | Gap |
|---|---:|
| Predicted risk rate | 8.68 percentage points |
| Recall | 12.27 percentage points |
| Precision | 10.54 percentage points |

The results show group-level performance differences. Tier-2 has
a higher predicted risk rate and recall, but lower precision.
Only 18 actual refund cases were present in the Tier-2 test group,
so these estimates have greater uncertainty.

Potential mitigations include collecting more representative data,
monitoring group-wise errors and evaluating business costs before
changing the common decision threshold.

City tier is a geographic grouping variable and is not necessarily
a protected demographic attribute. This analysis does not establish
fairness across all customer populations.

## 14. Prediction Interface and Saved Models

The following artifacts were created:

- `models/model_v1.pkl` - Logistic Regression baseline.
- `models/model_v2.pkl` - Tuned XGBoost champion.
- `models/model_registry.md` - model version registry.
- `models/preprocessing_config.json` - preprocessing parameters.
- `src/predict.py` - single-order and batch prediction functions.
- `docs/fairness_report.md` - fairness evaluation details.

Prediction verification:

- Single-order prediction executed successfully.
- Batch prediction processed 4,000 orders.
- Batch output contained four columns and no missing values.
- All predicted probabilities were between 0 and 1.
- Single and batch predictions were compared for 20 orders.
- Maximum absolute probability difference was 0.0, satisfying
  the required tolerance of 1e-9.
