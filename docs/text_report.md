# Part C — Ticket Text Classification

## 1. Dataset Overview

The ticket dataset contains 900 records with four columns:
ticket_id, order_id, ticket_text and category.

There are six categories, with 150 tickets in each category:

| Category | Tickets |
|---|---:|
| app_or_account | 150 |
| food_quality | 150 |
| late_delivery | 150 |
| payment_failure | 150 |
| refund_status | 150 |
| wrong_or_missing_item | 150 |
| **Total** | **900** |

The dataset is balanced across all six classes.

## 2. Text Cleaning and Preprocessing

The `clean_text()` function performs the following operations:
1. Converts text to lowercase.
2. Removes URLs.
3. Removes non-alphabetic characters.
4. Normalizes repeated whitespace.

The `preprocess_text()` function then:
1. Tokenizes cleaned text using NLTK.
2. Removes English stopwords.
3. Applies Porter stemming.
4. Joins the remaining tokens.

Five examples:

| Original text | Processed text |
|---|---|
| I was promised a refund but nothing has come back to my account, very disappointed!!! | promis refund noth come back account disappoint |
| GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead chicken wrong item deliv urgent |
| CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | card charg app say payment pend urgent |
| incomplete order delivered, the raita is absent | incomplet order deliv raita absent |
| order delayed by almost an hour, nobody is updating me, thanks | order delay almost hour nobodi updat thank |

## 3. Stemming vs Lemmatization

Porter stemming and WordNet lemmatization were compared.

| Word | Stem | Lemma |
|---|---|---|
| promised | promis | promise |
| delivered | deliv | deliver |
| delayed | delay | delay |
| running | run | run |
| items | item | item |
| studies | studi | study |
| better | better | good |

Stemming mechanically removes or modifies word endings and may produce non-dictionary forms. Lemmatization uses vocabulary and grammatical information to produce meaningful base forms. For example, `better` becomes `good` under lemmatization but remains `better` under stemming.

## 4. Bag of Words and TF-IDF

Both vectorizers were fitted on the preprocessed ticket corpus.

| Representation | Matrix shape | Vocabulary | Sparsity |
|---|---:|---:|---:|
| Bag of Words | (900, 196) | 196 | 96.0% |
| TF-IDF | (900, 196) | 196 | 96.0% |

The high sparsity is expected because each ticket contains only a small fraction of the complete vocabulary.

## 5. Manual TF-IDF Calculation

The smoothed inverse document frequency formula used was:

TF-IDF(t,d) = TF(t,d) × [log((1+N)/(1+DF(t))) + 1]

Where:
- N = total number of documents = 900
- DF(t) = number of documents containing term t
- TF(t,d) = term frequency in document d

For the first ticket, the following terms had the highest normalized TF-IDF weights:

| Term | TF | DF | IDF | Raw TF-IDF | Normalized TF-IDF |
|---|---:|---:|---:|---:|---:|
| come | 1 | 25 | 4.5454 | 4.5454 | 0.4432 |
| noth | 1 | 25 | 4.5454 | 4.5454 | 0.4432 |
| back | 1 | 47 | 3.9323 | 3.9323 | 0.3834 |
| promis | 1 | 54 | 3.7962 | 3.7962 | 0.3701 |
| account | 1 | 66 | 3.5988 | 3.5988 | 0.3509 |

The manual implementation was compared with scikit-learn's TF-IDF output. The maximum absolute difference was 0.0, confirming an exact numerical match for the tested matrix.

## 6. Train-Test Split

A stratified 80:20 split was performed using random_state=42.

| Split | Total tickets | Tickets per class |
|---|---:|---:|
| Training | 720 | 120 |
| Testing | 180 | 30 |

Stratification preserved equal class representation in both sets.

## 7. TF-IDF + Logistic Regression

A scikit-learn Pipeline combined TfidfVectorizer and LogisticRegression.

Configuration:
- max_iter = 2000
- random_state = 42

Test performance:

| Metric | Score |
|---|---:|
| Accuracy | 0.9389 |
| Macro F1 | 0.9388 |

### Per-class results

| Category | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| app_or_account | 0.90 | 0.93 | 0.92 | 30 |
| food_quality | 1.00 | 0.90 | 0.95 | 30 |
| late_delivery | 0.94 | 0.97 | 0.95 | 30 |
| payment_failure | 0.94 | 1.00 | 0.97 | 30 |
| refund_status | 0.93 | 0.90 | 0.92 | 30 |
| wrong_or_missing_item | 0.93 | 0.93 | 0.93 | 30 |

### Confusion matrix

Class order: app_or_account, food_quality, late_delivery, payment_failure, refund_status, wrong_or_missing_item.

| Actual \ Predicted | App | Food | Late | Payment | Refund | Wrong/Missing |
|---|---:|---:|---:|---:|---:|---:|
| app_or_account | 28 | 0 | 1 | 1 | 0 | 0 |
| food_quality | 1 | 27 | 0 | 0 | 1 | 1 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 1 | 27 | 1 |
| wrong_or_missing_item | 0 | 0 | 1 | 0 | 1 | 28 |

The classifier achieved a macro-F1 score above the assignment target of 0.85.

The fitted pipeline is saved at `models/ticket_classifier.pkl`.

## 8. MiniLM Embeddings and PyTorch MLP

The open-source `all-MiniLM-L6-v2` sentence-transformer model generated 384-dimensional embeddings.

| Split | Embedding shape |
|---|---:|
| Training | (720, 384) |
| Testing | (180, 384) |

### MLP architecture

- Input layer: 384 features
- Hidden layer 1: Linear(384, 128) + ReLU + Dropout(0.3)
- Hidden layer 2: Linear(128, 64) + ReLU + Dropout(0.2)
- Output layer: Linear(64, 6)

Training configuration:
- Epochs: 100
- Batch size: 32
- Optimizer: Adam
- Learning rate: 0.001
- Weight decay: 0.0001
- Loss: CrossEntropyLoss
- Random seed: 42
- Device: CPU

The network was trained using raw logits and integer-encoded labels. Evaluation used `model.eval()` and `torch.no_grad()`.

### Training loss

| Epoch | Loss |
|---:|---:|
| 10 | 0.1257 |
| 20 | 0.0610 |
| 30 | 0.0271 |
| 40 | 0.0242 |
| 50 | 0.0120 |
| 60 | 0.0094 |
| 70 | 0.0073 |
| 80 | 0.0106 |
| 90 | 0.0109 |
| 100 | 0.0110 |

### MLP test performance

| Metric | Score |
|---|---:|
| Accuracy | 0.9500 |
| Macro F1 | 0.9501 |

### Per-class results

| Category | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| app_or_account | 0.93 | 0.93 | 0.93 | 30 |
| food_quality | 0.97 | 0.97 | 0.97 | 30 |
| late_delivery | 0.94 | 0.97 | 0.95 | 30 |
| payment_failure | 0.93 | 0.93 | 0.93 | 30 |
| refund_status | 0.93 | 0.93 | 0.93 | 30 |
| wrong_or_missing_item | 1.00 | 0.97 | 0.98 | 30 |

### Confusion matrix

Same class order as the Logistic Regression matrix.

| Actual \ Predicted | App | Food | Late | Payment | Refund | Wrong/Missing |
|---|---:|---:|---:|---:|---:|---:|
| app_or_account | 28 | 0 | 1 | 1 | 0 | 0 |
| food_quality | 0 | 29 | 0 | 0 | 1 | 0 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 1 | 28 | 1 | 0 |
| refund_status | 1 | 0 | 0 | 1 | 28 | 0 |
| wrong_or_missing_item | 0 | 1 | 0 | 0 | 0 | 29 |

The trained model checkpoint, including its state dictionary, architecture information and class names, is saved at `models/ticket_mlp.pth`.

## 9. Error Analysis and Model Comparison

Five misclassified-ticket examples from the union of both models' errors were examined.

### Example 1 — T0346

- Ticket: PAID 759 RUPEES ONLINE AND NO ORDER WAS PLACED, ALSO WAITING FOR MY MONEY BACK FROM A CANCELLED ORDER
- Actual: payment_failure
- Logistic Regression: payment_failure (Correct)
- MLP: refund_status (Incorrect)

The ticket contains both a payment failure and a cancelled-order refund issue.

### Example 2 — T0251

- Ticket: got paneer instead of chicken, wrong item delivered, also food quality was terrible, this is urgent
- Actual: wrong_or_missing_item
- Logistic Regression: wrong_or_missing_item (Correct)
- MLP: food_quality (Incorrect)

The ticket combines a wrong-item complaint with poor food quality.

### Example 3 — T0596

- Ticket: Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!
- Actual: refund_status
- Logistic Regression: wrong_or_missing_item (Incorrect)
- MLP: refund_status (Correct)

The refund issue is mixed with wrong and missing items.

### Example 4 — T0273

- Ticket: the masala dosa I paid for is missing in the delivery, also I was promised a refund but nothing has come back to my account
- Actual: wrong_or_missing_item
- Logistic Regression: refund_status (Incorrect)
- MLP: wrong_or_missing_item (Correct)

The ticket contains both a missing-item complaint and a refund-related statement.

### Example 5 — T0547

- Ticket: refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks
- Actual: refund_status
- Logistic Regression: payment_failure (Incorrect)
- MLP: payment_failure (Incorrect)

Both models confused the refund-status issue with a payment failure.

### Error analysis summary

- Logistic Regression made 11 errors.
- MiniLM + MLP made 9 errors.
- Both models made an error on T0547.
- Multi-issue tickets create ambiguity between closely related categories.

The examples show why ticket routing needs careful handling of tickets containing more than one complaint. The selected model should not be treated as infallible.

## 10. Routing Model Selection

| Model | Accuracy | Macro F1 | Incorrect predictions |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.9389 | 0.9388 | 11 |
| MiniLM + MLP | 0.9500 | 0.9501 | 9 |

MiniLM + MLP was selected as the ticket-routing classifier because it achieved higher test accuracy and macro-F1 and made fewer errors on the same test set.

This selection is based on the synthetic dataset and this fixed split. Further validation on real-world tickets is necessary before production use.

## 11. Prediction Function Verification

The `classify_ticket()` function was added to `src/text.py`. It preprocesses an input ticket, generates a MiniLM embedding, runs the trained MLP and maps the predicted index back to its category.

Test input:

"My food delivery is extremely late. The delivery partner has not arrived and my order is delayed."

Expected category: `late_delivery`

Actual prediction: `late_delivery`

The required example passed.

## 12. Limitations

- The dataset is synthetic and may not represent the full diversity of real customer complaints.
- Tickets can contain multiple simultaneous issues, while the classifier predicts one category.
- The test set contains only 30 examples per class.
- The embedding model and MLP require compatible preprocessing and class mapping during inference.
- Performance should be monitored and validated on real, appropriately governed ticket data before deployment.
