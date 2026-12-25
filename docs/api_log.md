# API Request and Response Log

## Local server startup

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Health check: `GET /health` returned HTTP 200 with `{"status": "healthy", "model_version": "model_v2"}`.

All POST examples below were sent to the running local Uvicorn server using Python `requests`. Response time is measured around each HTTP request using `time.perf_counter()`.

## POST endpoint results

### /predict-risk

#### 1. Valid request 1

- HTTP status: **200**
- Response time: **111.197 ms**

**Request JSON**

```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "is_high_value_order": false
}
```

**Response JSON**

```json
{
  "order_id": "ORD000266",
  "refund_risk_probability": 0.8562185168266296,
  "risk_threshold": 0.2,
  "flag": true
}
```

#### 2. Invalid request

- HTTP status: **422**
- Response time: **4.740 ms**

**Request JSON**

```json
{}
```

**Response JSON**

```json
{
  "detail": [
    {
      "type": "missing",
      "loc": [
        "body",
        "order_id"
      ],
      "msg": "Field required",
      "input": {}
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "customer_id"
      ],
      "msg": "Field required",
      "input": {}
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "order_date"
      ],
      "msg": "Field required",
      "input": {}
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "order_hour"
      ],
      "msg": "Field required",
      "input": {}
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "city"
      ],
      "msg": "Field required",
      "input": {}
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "city_tier"
      ],
      "msg": "Field required",
      "input": {}
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "cuisine_category"
      ],
      "msg": "Field required",
      "input": {}
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "membership_level"
      ],
      "msg": "Field required",
      "input": {}
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "payment_mode"
      ],
      "msg": "Field required",
      "input": {}
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "weather"
      ],
      "msg": "Field required",
      "input": {}
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "items_count"
      ],
      "msg": "Field required",
      "input": {}
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "order_value_inr"
      ],
      "msg": "Field required",
      "input": {}
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "delivery_distance_km"
      ],
      "msg": "Field required",
      "input": {}
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "promised_eta_min"
      ],
      "msg": "Field required",
      "input": {}
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "actual_delivery_min"
      ],
      "msg": "Field required",
      "input": {}
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "restaurant_rating"
      ],
      "msg": "Field required",
      "input": {}
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "customer_age"
      ],
      "msg": "Field required",
      "input": {}
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "customer_tenure_days"
      ],
      "msg": "Field required",
      "input": {}
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "orders_last_90d"
      ],
      "msg": "Field required",
      "input": {}
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "avg_order_value_inr"
      ],
      "msg": "Field required",
      "input": {}
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "is_high_value_order"
      ],
      "msg": "Field required",
      "input": {}
    }
  ]
}
```

#### 3. Valid request 2

- HTTP status: **200**
- Response time: **104.119 ms**

**Request JSON**

```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "is_high_value_order": false
}
```

**Response JSON**

```json
{
  "order_id": "ORD000266",
  "refund_risk_probability": 0.8562185168266296,
  "risk_threshold": 0.2,
  "flag": true
}
```

### /triage

#### 1. Valid request 1

- HTTP status: **200**
- Response time: **2569.426 ms**

**Request JSON**

```json
{
  "ticket_text": "I paid through UPI but my refund has not been credited."
}
```

**Response JSON**

```json
{
  "category": "refund_status",
  "confidence": 0.9999186992645264
}
```

#### 2. Invalid request

- HTTP status: **422**
- Response time: **10.959 ms**

**Request JSON**

```json
{
  "ticket_text": ""
}
```

**Response JSON**

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "ticket_text"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

#### 3. Valid request 2

- HTTP status: **200**
- Response time: **103.954 ms**

**Request JSON**

```json
{
  "ticket_text": "My food was delivered very late and I want compensation."
}
```

**Response JSON**

```json
{
  "category": "wrong_or_missing_item",
  "confidence": 0.6593458652496338
}
```

### /ask

#### 1. Valid request 1 - initial session request

- HTTP status: **200**
- Response time: **1234.429 ms**

**Request JSON**

```json
{
  "message": "My order ID is ORD000266. Please check my refund risk.",
  "session_id": "api_test_session_01"
}
```

**Response JSON**

```json
{
  "session_id": "api_test_session_01",
  "answer": "Order ID: ORD000266 City: Bengaluru Payment mode: UPI Promised delivery: 30 minutes Actual delivery: 134 minutes Delay: 104 minutes Order value: INR 406.0 Membership: Gold P01 compensation: INR 100 The customer is eligible for delay compensation. Source: [P01] Refund risk probability: 0.856219 Risk threshold: 0.2 High refund risk: True [TOOL]",
  "trace": [
    {
      "thought": "A valid current or remembered order ID is available. Check order details and compensation; also predict refund risk when requested.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value": 406.0,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "A valid current or remembered order ID is available. Check order details and compensation; also predict refund risk when requested.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "wallet_credit_inr": 100,
        "eligible": true,
        "policy_id": "P01"
      }
    },
    {
      "thought": "A valid current or remembered order ID is available. Check order details and compensation; also predict refund risk when requested.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "refund_risk_probability": 0.856219,
        "risk_threshold": 0.2,
        "high_refund_risk": true
      }
    }
  ]
}
```

#### 2. Valid request 2 - same-session memory follow-up

- HTTP status: **200**
- Response time: **145.325 ms**

**Request JSON**

```json
{
  "message": "Will I get compensation for it?",
  "session_id": "api_test_session_01"
}
```

**Response JSON**

```json
{
  "session_id": "api_test_session_01",
  "answer": "Order ID: ORD000266 City: Bengaluru Payment mode: UPI Promised delivery: 30 minutes Actual delivery: 134 minutes Delay: 104 minutes Order value: INR 406.0 Membership: Gold P01 compensation: INR 100 The customer is eligible for delay compensation. Source: [P01] [TOOL]",
  "trace": [
    {
      "thought": "A valid current or remembered order ID is available. Check order details and compensation; also predict refund risk when requested.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value": 406.0,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "A valid current or remembered order ID is available. Check order details and compensation; also predict refund risk when requested.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "wallet_credit_inr": 100,
        "eligible": true,
        "policy_id": "P01"
      }
    }
  ]
}
```

#### 3. Invalid request

- HTTP status: **422**
- Response time: **7.231 ms**

**Request JSON**

```json
{
  "message": "",
  "session_id": "api_test_session_01"
}
```

**Response JSON**

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "message"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

## Summary

| Endpoint | Requests | Valid | Invalid |
|---|---:|---:|---:|
| `/predict-risk` | 3 | 2 | 1 |
| `/triage` | 3 | 2 | 1 |
| `/ask` | 3 | 2 | 1 |

All invalid payloads were rejected with HTTP 422. The same-session `/ask` follow-up successfully reused the remembered order ID.


## Prediction Performance Benchmark

Benchmarks were run locally using CPU execution.

### Single-order prediction

| Metric | Result |
|---|---:|
| Number of calls | 100 |
| Average time per call | 44.776 ms |
| Total time | 4.478 seconds |

### Batch prediction

| Metric | Result |
|---|---:|
| Number of orders | 4,000 |
| Total batch time | 0.103 seconds |
| Average time per order | 0.026 ms |

### Batch vs. live prediction use cases

- Batch prediction is suitable for nightly proactive screening of all orders to identify potentially high-risk refunds.
- Single-order prediction is suitable for a live customer-support interaction when an individual order needs an immediate risk estimate.
- In this local CPU benchmark, batch processing was substantially faster per order because the model was loaded once and predictions were vectorised.
- The single-order timing includes repeated model-loading overhead and should not be interpreted as pure model inference latency.
