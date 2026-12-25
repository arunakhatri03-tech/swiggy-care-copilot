# Swiggy Care Copilot

A local CPU-based customer-care support prototype combining refund-risk prediction, ticket classification, policy-based question answering, agent tools, conversation memory and a FastAPI interface.

The project uses synthetic data and a deterministic local mock LLM. No paid API or external LLM service is required.

## Project Overview

- Predicts refund risk for an order.
- Classifies customer-support tickets.
- Retrieves relevant Care Policy Handbook sections and answers with citations.
- Uses tools for order details, delay compensation, refund-risk prediction and policy search.
- Maintains conversation history and selected key facts within an agent session.
- Exposes functionality through a local FastAPI application.

## Results summary

| Component | Model / method | Metric | Result |
|---|---|---|---:|
| Part B | Tuned XGBoost | Cross-validation ROC-AUC | 0.7759 |
| Part B | Tuned XGBoost | Holdout test ROC-AUC | 0.7941 |
| Part B | Tuned XGBoost | Holdout F1 at threshold 0.5 | 0.3301 |
| Part C | TF-IDF Logistic Regression | Test macro-F1 | 0.9388 |
| Part C | MiniLM + PyTorch MLP | Test macro-F1 | 0.9501 |
| Part D | Section semantic retrieval | Hit@1 | 100.00% |
| Part D | Section semantic retrieval | Hit@3 | 100.00% |
| Part D | Fixed-size semantic retrieval | Hit@1 / Hit@3 | 91.67% / 100.00% |
| Part D | Keyword retrieval | Hit@1 / Hit@3 | 91.67% / 91.67% |

The Part B cost-based operating threshold is 0.2. The F1 value above is measured at threshold 0.5.

Part D retrieval metrics use 12 selected in-scope questions. The current end-to-end answer pipeline answered all 12 in-scope questions and returned exact refusals for all 3 out-of-scope questions in the 15-query evaluation.

## Model card

### Intended use

This prototype supports customer-care staff by prioritising potentially high-risk refunds, suggesting ticket categories, retrieving policy information and checking order details. It is a decision-support prototype, not an autonomous refund approval or denial system.

### Data

The project uses synthetically generated order, ticket and policy data. These datasets are not established as representative of real food-delivery customers or support interactions.

### Model performance

- Refund-risk champion: tuned XGBoost; cross-validation ROC-AUC 0.7759 and holdout ROC-AUC 0.7941.
- Ticket classification: MiniLM + PyTorch MLP macro-F1 0.9501; TF-IDF Logistic Regression macro-F1 0.9388.
- Policy retrieval: section-based semantic retrieval Hit@1 and Hit@3 of 100% on the selected 12-query evaluation set.

These results do not guarantee performance on live customer data.

### Fairness findings

Metro and Tier-2 comparison in Part B:
- Refund-risk rate gap: 8.68 percentage points.
- Recall gap: 12.27 percentage points.
- Precision gap: 10.54 percentage points.

These differences show that group-level performance is not identical. Evidence: `docs/fairness_report.md` and `docs/fairness_results.csv`.

### Known limitations

- Training and evaluation use synthetic data; real-world generalisation is unknown.
- The holdout set contains a limited number of positive refund cases.
- Threshold and cost estimates depend on evaluation data and assumed error costs.
- Fairness was evaluated for available city-tier groups, not every possible customer group.
- RAG evaluation uses a small, selected set of policy questions.
- The local mock LLM is deterministic and extracts retrieved text; it is not a general-purpose language model.
- API timings were measured on a local CPU environment and may differ elsewhere.

### Human oversight

A support employee must review every high-risk refund flag before any refund approval, denial or other customer-impacting action. Ticket categories and policy answers are recommendations; staff must verify order details and applicable policy before communicating a final decision.

## Monitoring and retraining

The following are proposed monitoring signals and triggers. They are not an implemented live-monitoring service.

| Signal | Proposed trigger | Recommended response |
|---|---|---|
| Refund-risk rate | More than 20% above baseline for two consecutive weeks | Investigate data changes and review model calibration. |
| Delivery-delay metrics | Delay rate more than 20% above baseline for two consecutive weeks | Review operational changes and feature distributions. |
| Ticket-category distribution | Any category changes by more than 10 percentage points from baseline for two consecutive weeks | Inspect new ticket patterns and evaluate classifier performance. |
| Model performance | ROC-AUC below 0.70 or recall drops by more than 10 percentage points on a labelled evaluation set | Investigate drift and validate before retraining. |

Retraining should use newly validated and appropriately governed data. Compare a candidate model against the current model before replacement, including performance and group-level fairness checks.

## Versioning and reproducibility

### Git

Git is used for source code, configuration, prompts, documentation and small project artefacts. The repository should preserve descriptive commits for Parts A–F.

### DVC

DVC would be suitable for versioning larger datasets, trained model weights and embedding stores that are not practical to review as ordinary source-code changes. DVC is not configured in this project.

### Reproducibility

Code alone is insufficient to reproduce a trained model's predictions. Reproduction also depends on training data, preprocessing steps, feature definitions, model weights, label mappings, thresholds, package versions and random seeds. These artefacts and settings must be preserved and versioned consistently.

## Responsible AI checklist

| Requirement | Status | Evidence or reason |
|---|---|---|
| Data representativeness assessed | Not met | Data are synthetic; representativeness of real customers has not been established. |
| Missing values and outliers handled | Met | Cleaning and audit documented in `docs/data_audit.md`. |
| Bias evaluated across all relevant groups | Not met | Metro and Tier-2 comparisons are documented, but all relevant groups have not been evaluated. |
| Model stability assessed using cross-validation | Met | Cross-validation results documented in `docs/modelling_report.md`. |
| Model explainability considered | Met | Feature importance and model findings documented in `docs/modelling_report.md`. |
| Privacy and security assessment completed | Not met | No formal privacy or security assessment has been completed. |
| Human oversight for high-risk decisions | Met | Human review is required before customer-impacting refund decisions; see Model card. |
| Continuous monitoring implemented | Not met | Monitoring triggers are proposed, but a live monitoring system is not implemented. |

## Running the API locally

From the project directory, install the pinned dependencies and start the application:

```bash
pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

The API provides:
- `GET /health`
- `POST /predict-risk`
- `POST /triage`
- `POST /ask`

Request and response examples, validation tests and timing measurements are recorded in `docs/api_log.md`.

## Project structure

```text
Swiggy_Care_Copilot/
├── app.py
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── prompts/
├── src/
└── docs/
```

## Project scope

This is an academic prototype built for the IIT Patna capstone assignment. It uses synthetic data and local CPU execution. It is not an official Swiggy system and has not been validated for production use.
