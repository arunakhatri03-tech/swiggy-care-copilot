# Part E — Agent, Tools and Conversation Memory Report

## 1. Architecture

The system uses one agent with four stages: Perceive, Reason, Act and Observe.
The Perceive stage extracts the user message, order ID and ticket category.
The Reason stage validates the input and selects the appropriate tools.
The Act stage executes the selected Python tools.
The Observe stage collects tool outputs and builds the final response.

## 2. Available tools

| Tool | Responsibility |
|---|---|
| `get_order_details` | Looks up an order and returns delivery and customer details. |
| `check_delay_compensation` | Applies P01 delay-compensation rules. |
| `predict_refund_risk` | Predicts refund risk using the trained model. |
| `search_policy` | Retrieves relevant policy sections using semantic search. |

## 3. Agent decision rules

| Condition | Agent action |
|---|---|
| Empty or whitespace message | Refuse politely; no tools. |
| Malformed order ID | Reject before calling tools. |
| Valid order ID | Call order lookup and delay-compensation tools. |
| Explicit refund-risk request with valid order ID | Also call refund-risk prediction. |
| Memory question | Use key facts and recalled conversation turns. |
| Greeting without an order ID | Respond without tools. |
| Policy question without an order ID | Call `search_policy`. |

A valid order ID takes priority over greeting or memory-question wording.
A malformed ID is rejected before any tool is executed.

## 4. Conversation memory

- Conversation buffer stores user and AI messages.
- Key facts retain the customer's name, city and most recently mentioned order ID.
- User messages are embedded using `all-MiniLM-L6-v2`.
- Vector recall returns up to two most similar previous turns using cosine similarity.
- Prompt history has a 150-token approximate budget, measured using whitespace-separated words.
- Older messages may be excluded from the prompt view but are not deleted from stored conversation or vector memories.
- Memory context is placed before recent conversation context.

## 5. Twelve-turn scripted session

| Turn | User message | Agent answer | Tools | Buffer tokens (approx.) | Older dropped | Recalled turns (similarity) |
|---:|---|---|---|---:|---|---|
| 1 | Hi, I am Aarav from Pune. | Hello! How can I help you with your order or a Swiggy Care policy question? | None | 21 | False | None |
| 2 | My order ORD000266 was very late. | Order ID: ORD000266 City: Bengaluru Payment mode: UPI Promised delivery: 30 minutes Actual delivery: 134 minutes Delay: 104 minutes Order value: INR 406.0 Membership: Gold P01 compensation: INR 100 The customer is eligible for delay compensation. Source: [P01] [TOOL] | get_order_details, check_delay_compensation | 66 | False | Turn 1: 0.1524 |
| 3 | Will I get any compensation for it? | Order ID: ORD000266 City: Bengaluru Payment mode: UPI Promised delivery: 30 minutes Actual delivery: 134 minutes Delay: 104 minutes Order value: INR 406.0 Membership: Gold P01 compensation: INR 100 The customer is eligible for delay compensation. Source: [P01] [TOOL] | get_order_details, check_delay_compensation | 112 | False | Turn 2: 0.1132, Turn 1: 0.0451 |
| 4 | Also what is the refund timeline for UPI? | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | search_policy | 144 | True | Turn 2: 0.2707, Turn 3: 0.2178 |
| 5 | Can I use two promo codes next time? | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] | search_policy | 134 | True | Turn 2: 0.2399, Turn 3: 0.1533 |
| 6 | How do I change my registered mobile number? | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | search_policy | 130 | True | Turn 5: 0.2203, Turn 2: 0.1347 |
| 7 | Do Gold members get free delivery? | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | search_policy | 115 | True | Turn 2: 0.1921, Turn 3: 0.1879 |
| 8 | The app freezes on the cart page. | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | search_policy | 121 | True | Turn 2: 0.1882, Turn 7: 0.1296 |
| 9 | What is the cancellation fee after the restaurant accepts? | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] | search_policy | 131 | True | Turn 4: 0.3241, Turn 7: 0.3065 |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] | search_policy | 134 | True | Turn 7: 0.4200, Turn 9: 0.2303 |
| 11 | Remind me which order I complained about and what is my name? | The order you complained about was ORD000266. Your name is Aarav. [MEMORY] | None | 117 | True | Turn 2: 0.4922, Turn 3: 0.1880 |
| 12 | What did I ask earlier about changing my number? | Earlier, in turn 6, you asked: How do I change my registered mobile number? (similarity: 0.5552) [MEMORY] | None | 143 | True | Turn 6: 0.5552, Turn 11: 0.3059 |

### Memory recall checks

**Turn 11:**

- User question: Remind me which order I complained about and what is my name?
- Agent answer: The order you complained about was ORD000266. Your name is Aarav. [MEMORY]
- Recalled turn: 2; similarity: 0.4922
- Recalled turn: 3; similarity: 0.1880

**Turn 12:**

- User question: What did I ask earlier about changing my number?
- Agent answer: Earlier, in turn 6, you asked: How do I change my registered mobile number? (similarity: 0.5552) [MEMORY]
- Recalled turn: 6; similarity: 0.5552
- Recalled turn: 11; similarity: 0.3059

## 6. Input validation

| Test | Expected behavior | Verified result |
|---|---|---|
| Empty message | Polite refusal; no tools | PASS in validation tests |
| Malformed ID `ORD00026` | Polite format message; no tools | PASS |
| Well-formed missing ID `ORD999999` | Only `get_order_details`; polite not-found response | PASS |

## 7. Eight scenario tests

| Scenario | Expected result | Tools | Status |
|---|---|---|---|
| S1: ORD000266, promised 30, actual 134 | 104 min delay; INR 100; P01 | Order details + compensation | PASS |
| S2: ORD000047, promised 41, actual 99 | 58 min delay; INR 50; P01 | Order details + compensation | PASS |
| S3: ORD000009, promised 37, actual 67 | 30 min delay; INR 50; P01 | Order details + compensation | PASS |
| S4: ORD000001, promised 31, actual 60 | 29 min delay; INR 0 | Order details + compensation | PASS |
| S5: ORD000002, promised 29, actual 37 | 8 min delay; INR 0 | Order details + compensation | PASS |
| S6: ORD999999 | Polite not-found response; only lookup tool | get_order_details | PASS |
| S7: ORD00026 | Reject malformed ID; no tools | None | PASS |
| S8: Card refund timeline | P02; 5 to 7 business days | search_policy | PASS |

## 8. Why one agent was selected

1. The project has a small and clearly defined set of customer-care tasks.
2. A single agent coordinates order lookup, compensation, risk prediction and policy retrieval.
3. Shared conversation memory connects follow-up questions to earlier orders.
4. One decision layer makes tool selection and validation easier to audit.
5. Multiple agents would add unnecessary hand-offs for the current capstone scope.
6. Separate agents may become useful if policy, risk and order operations need independent ownership, permissions or scaling.
7. In a multi-agent design, an orchestrator would route requests to specialist agents: an order agent for order data, a policy agent for handbook retrieval and a risk agent for model predictions.
8. The orchestrator would pass structured session context, order ID and relevant tool results between agents, while preserving source information and a shared conversation record.

## 9. Test summary

- All eight required scenarios were verified successfully.
- Malformed and missing order IDs were handled without incorrect tool execution.
- The 12-turn scripted session was executed and logged above.
- Memory recall and buffer behavior are recorded from the session run.

## 10. Limitations

- The project uses synthetic order and ticket data.
- The response generator is deterministic and does not represent a production LLM.
- Refund-risk predictions support human review; they do not authorize refunds.
- Policy retrieval quality depends on the available policy handbook and similarity threshold.
