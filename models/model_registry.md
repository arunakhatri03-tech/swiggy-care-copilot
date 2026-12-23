# Model Registry

## Training details
- Training date: 2026-12-23
- Random state: 42
- Test size: 0.2
- Champion: Tuned XGBoost
- Champion selection metric: 5-fold Cross-Validation ROC-AUC

## Model comparison

              Model  CV ROC-AUC  Test ROC-AUC  Train ROC-AUC
Logistic Regression    0.760581      0.787544       0.795209
Tuned Random Forest    0.757994      0.773394       0.857871
      Tuned XGBoost    0.775868      0.794142       0.820539

## Selected threshold
- Risk threshold: 0.2
- False Positive cost: INR 15
- False Negative cost: INR 120

## Threshold analysis

 Threshold  TN  FP  FN  TP  Precision   Recall       F1  Total Cost (INR)
       0.2 650  65  46  39   0.375000 0.458824 0.412698              6495
       0.3 697  18  59  26   0.590909 0.305882 0.403101              7350
       0.4 712   3  64  21   0.875000 0.247059 0.385321              7725
       0.5 714   1  68  17   0.944444 0.200000 0.330097              8175

## Important limitation
The threshold was selected using the holdout test-set cost analysis.
Therefore, the reported threshold-dependent test metrics may be optimistic.
A separate validation set should be used for threshold selection in a future
training cycle, followed by one final evaluation on an untouched test set.

## Model artifacts
- model_v1.pkl: Logistic Regression baseline
- model_v2.pkl: Selected champion model
- preprocessing_config.json: Preprocessing configuration



## V1 — Logistic Regression Baseline

- Filename: `model_v1.pkl`
- Training data: `data/processed/orders_model.csv` (4,000 rows; 51 model features)
- Model type: Logistic Regression
- Hyperparameters: `C=1.0`, `penalty='l2'`, `solver='lbfgs'`, `max_iter=1000`, `random_state=42`
- Test ROC-AUC: 0.787544
- Test F1: 0.342857 (threshold 0.5)
- Training date: 2026-12-23



## V2 — Tuned XGBoost Champion

- Filename: `model_v2.pkl`
- Training data: `data/processed/orders_model.csv` (4,000 rows; 51 model features)
- Model type: XGBoost Classifier
- Hyperparameters: `n_estimators=100`, `max_depth=2`, `learning_rate=0.05`, `min_child_weight=3`, `subsample=1.0`, `colsample_bytree=1.0`, `random_state=42`
- Test ROC-AUC: 0.794142
- Test F1: 0.330097 (default threshold 0.5)
- Selected prediction threshold: 0.2
- Training date: 2026-12-23
