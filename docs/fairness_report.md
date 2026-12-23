# Fairness Evaluation Report

## Evaluation Setup

- Champion model: Tuned XGBoost
- Risk threshold: 0.2
- Evaluation groups: Metro and Tier-2
- Test set size: 800 orders

## Group-wise Results

| Metric | Metro | Tier-2 |
|---|---:|---:|
| Sample size | 634 | 166 |
| Actual refunds | 67 | 18 |
| Predicted risk rate | 11.20% | 19.88% |
| Recall | 43.28% | 55.56% |
| Precision | 40.85% | 30.30% |

## Absolute Metric Gaps

| Metric | Gap |
|---|---:|
| Predicted risk rate | 8.68 percentage points |
| Recall | 12.27 percentage points |
| Precision | 10.54 percentage points |

## Findings

The model shows differences in predicted risk rates, recall,
and precision between Metro and Tier-2 groups.

Tier-2 has a higher predicted risk rate and recall, but lower
precision than Metro.

These differences should not automatically be interpreted
as proof of unfairness. The Tier-2 test group contains only
166 orders and 18 actual refund cases, so its estimates
have greater uncertainty.

## Potential Mitigations

- Monitor model performance separately for each city tier.
- Collect more representative Tier-2 data.
- Review false positives and false negatives by group.
- Evaluate business costs and fairness impact before changing
  the common decision threshold.

## Limitations

City tier is used as a geographic grouping variable, not
necessarily a protected demographic attribute. This evaluation
covers one held-out test set and does not establish fairness
across all customer populations.
