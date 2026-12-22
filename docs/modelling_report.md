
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

StandardScaler was used to standardise the three numerical features before applying K-Means clustering.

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
- Training refund cases: 342
- Testing refund cases: 85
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

At the default 0.5 threshold, the model identifies only 18 of 85 actual refund cases. This is an initial experiment; final model selection and threshold choice will follow the required model comparisons, cross-validation and cost analysis.
