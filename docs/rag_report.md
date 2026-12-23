# RAG Evaluation Report

## 1. Policy Chunking

The section-based chunker produced 12 policy chunks, one for each policy ID (P01-P12).

The fixed-size chunker used non-overlapping 200-character chunks and produced 15 chunks.

### Fixed-size boundary examples

1. Boundary 1: The word "or more" was split between chunks:
   - Previous: `...60 minutes or`
   - Next: ` more after the promised ETA...`

2. Boundary 2: The word "payment" was split:
   - Previous: `...original paym`
   - Next: `ent method...`

3. Boundary 3: The word "placed" was split:
   - Previous: `...order was pl`
   - Next: `aced.`
   The next chunk also begins the P03 heading.

These examples show that fixed-size chunking can split words and sentence context.

## 2. Embeddings and Similarity

The all-MiniLM-L6-v2 model generated 384-dimensional embeddings.

- Section embeddings: 12 x 384
- Fixed-size embeddings: 15 x 384
- Custom cosine similarity was compared with scikit-learn on 20 pairs.
- Maximum absolute difference: 5.9604645e-08.
- Required tolerance: 1e-6.
- Result: PASS.

## 3. Persistent Section Store

The section store was saved under `data/processed/section_store/`.

- 12 plain-text files containing chunk ID, policy ID, title and text.
- 12 NumPy files containing the corresponding embedding vectors.

## 4. Retrieval Evaluation

Twelve in-scope queries were evaluated against their expected policy IDs.

| Retrieval method | Hit@1 | Hit@3 |
|---|---:|---:|
| Section-based semantic | 100.00% | 100.00% |
| Fixed-size semantic | 91.67% | 100.00% |
| Keyword-based | 91.67% | 91.67% |

Section-based semantic retrieval achieved the best Hit@1 and Hit@3 on this evaluation set.

### Top-1 results

| Query | Expected | Section | Fixed-size | Keyword |
|---|---|---|---|---|
| Late delivery compensation after 45 minutes | P01 | P01 | P01 | P01 |
| UPI refund timeline | P02 | P02 | P02 | P02 |
| Wrong item reporting deadline | P03 | P03 | P03 | P03 |
| Cold food complaint deadline | P04 | P04 | P04 | P04 |
| Failed payment reversal | P05 | P05 | P05 | P05 |
| COD order limit | P06 | P06 | P06 | P07 |
| Cancellation after restaurant acceptance | P07 | P07 | P07 | P07 |
| Promo code combination | P08 | P08 | P08 | P08 |
| Change registered mobile number | P09 | P09 | P09 | P09 |
| App freezing troubleshooting | P10 | P10 | P10 | P10 |
| Gold membership benefits | P11 | P11 | P10 | P11 |
| Escalation after 48 hours | P12 | P12 | P12 | P12 |

### Retrieval failure analysis

- Keyword retrieval failed on the COD query. The query used wording such as "cash" and an amount, while the policy's terminology and wording did not provide sufficient exact token overlap. Its top results were P07, P08 and P01.
- Fixed-size retrieval ranked P10 above P11 for the Gold membership query (scores 0.4277 and 0.2595 respectively). The relevant P11 chunk was second, so it was still present in the top three.
- These results illustrate the value of preserving complete policy sections and the limitations of exact keyword overlap and fixed-size boundaries.

### Evaluation limitation

The evaluation contains 12 deliberately selected in-scope queries, one for each policy. The reported hit rates describe this test set only and should not be interpreted as general production accuracy.


## 5. Prompt Engineering

The static system prompt is saved at `prompts/system_prompt.md`.

The `build_prompt()` function includes all five required sections:
- Goal
- Context with policy source tags
- Constraint
- Format
- Two examples

Retrieved policy chunks are labelled with their policy IDs, such as [P01] and [P02].

## 6. Deterministic Mock LLM

The deterministic `mock_llm()` implementation is saved in `src/llm.py`.

- It uses only the first retrieved context chunk.
- It returns the policy text with its source citation.
- It does not call any external or paid API.
- It refuses when the top retrieval score is below MIN_SCORE.
- Exact refusal: "I cannot answer this question from the available Care Policy Handbook."

## 7. MIN_SCORE Selection

The selected threshold is 0.35.

Threshold evidence from the 15-query evaluation:
- Lowest in-scope retrieval score: 0.550314.
- Highest out-of-scope retrieval score: 0.150537.
- The selected threshold lies between these observed score ranges.
- All 12 in-scope queries received answers.
- All 3 out-of-scope queries received the exact refusal.

The threshold was validated on this small evaluation set and is not a production guarantee.

## 8. Final 15-Query Evaluation

| Scope | Query count | Expected behaviour achieved |
|---|---:|---:|
| In-scope | 12 | 12 answers generated |
| Out-of-scope | 3 | 3 exact refusals |
| Total | 15 | 15 |

All 12 in-scope queries retrieved the expected policy as the top-ranked section.

All 3 out-of-scope queries returned the exact refusal string.

## 9. RAG vs Fine-tuning

1. RAG retrieves relevant policy information at query time instead of storing policy facts in model parameters.
2. Policy updates can be applied by updating the policy documents and rebuilding the retrieval store.
3. RAG provides source chunks and policy IDs, making answers easier to trace and audit.
4. Fine-tuning changes model behaviour through additional training on examples.
5. Fine-tuning may help with consistent language, classification patterns and task-specific response style.
6. Fine-tuning alone does not guarantee that answers use the latest policy information.
7. A trained ticket classifier is suitable for routing tickets into categories such as late delivery, refund status and payment failure.
8. RAG is more suitable for answering customer questions that require specific policy details and citations.


### Detailed 15-Query Retrieval Scores

| Query | Scope | Top Policy | Retrieval Score | Expected Behaviour |
|---|---|---|---:|---|
| Late delivery compensation | In-scope | P01 | 0.559760 | Answer |
| UPI refund timeline | In-scope | P02 | 0.696044 | Answer |
| Wrong item reporting | In-scope | P03 | 0.713783 | Answer |
| Cold food complaint | In-scope | P04 | 0.686035 | Answer |
| Failed payment reversal | In-scope | P05 | 0.722855 | Answer |
| COD order limit | In-scope | P06 | 0.597545 | Answer |
| Cancellation after acceptance | In-scope | P07 | 0.766378 | Answer |
| Promo code combination | In-scope | P08 | 0.655288 | Answer |
| Change registered mobile | In-scope | P09 | 0.550314 | Answer |
| App freezing | In-scope | P10 | 0.568334 | Answer |
| Gold membership benefits | In-scope | P11 | 0.659217 | Answer |
| Escalation after 48 hours | In-scope | P12 | 0.640656 | Answer |
| Capital city of India | Out-of-scope | P01 | 0.016809 | Exact refusal |
| Latest cricket world cup | Out-of-scope | P10 | 0.074113 | Exact refusal |
| Recommend a mobile phone | Out-of-scope | P10 | 0.150537 | Exact refusal |

