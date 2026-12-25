
from pathlib import Path
import sys
from typing import Dict

import torch
import torch.nn.functional as F
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import predict
import agent
from text import classify_ticket
from memory import ConversationMemory


app = FastAPI(
    title="Swiggy Care Copilot API",
    version="1.0.0"
)

SESSIONS: Dict[str, ConversationMemory] = {}


class OrderRiskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str
    customer_id: str
    order_date: str
    order_hour: int
    city: str
    city_tier: str
    cuisine_category: str
    membership_level: str
    payment_mode: str
    weather: str
    items_count: int = Field(gt=0)
    order_value_inr: float = Field(gt=0)
    delivery_distance_km: float = Field(ge=0, le=15)
    promised_eta_min: float = Field(gt=0)
    actual_delivery_min: float = Field(ge=0)
    restaurant_rating: float
    customer_age: float
    customer_tenure_days: int
    orders_last_90d: int
    avg_order_value_inr: float
    is_high_value_order: bool


class TriageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_text: str = Field(min_length=1)


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1)
    session_id: str = Field(min_length=1)


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_version": "model_v2"
    }


@app.post("/predict-risk")
def predict_risk(request: OrderRiskRequest):
    order = request.model_dump()

    probability = predict.predict_one(order)
    threshold = predict.RISK_THRESHOLD

    return {
        "order_id": order["order_id"],
        "refund_risk_probability": probability,
        "risk_threshold": threshold,
        "flag": bool(probability >= threshold)
    }


@app.post("/triage")
def triage(request: TriageRequest):
    classifier = agent.load_ticket_classifier()

    category = classify_ticket(
        request.ticket_text,
        classifier["embedding_model"],
        classifier["mlp_model"],
        classifier["label_encoder"],
        device=str(classifier["device"])
    )

    processed = __import__(
        "text"
    ).preprocess_text(request.ticket_text)

    embedding = classifier["embedding_model"].encode(
        [processed],
        convert_to_numpy=True
    )

    classifier["mlp_model"].eval()

    with torch.no_grad():
        tensor = torch.tensor(
            embedding,
            dtype=torch.float32,
            device=classifier["device"]
        )
        logits = classifier["mlp_model"](tensor)
        probabilities = F.softmax(logits, dim=1)
        confidence = probabilities[0].max().item()

    return {
        "category": str(category),
        "confidence": float(confidence)
    }


@app.post("/ask")
def ask(request: AskRequest):
    session_id = request.session_id

    if session_id not in SESSIONS:
        SESSIONS[session_id] = ConversationMemory()

    result = agent.run_agent(
        request.message,
        SESSIONS[session_id]
    )

    return {
        "session_id": session_id,
        "answer": result["response"],
        "trace": result["trace"]
    }
