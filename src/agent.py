
import re
from pathlib import Path

import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import LabelEncoder

from tools import (
    get_order_details,
    check_delay_compensation,
    predict_refund_risk,
    search_policy
)

from memory import ConversationMemory
from text import classify_ticket
from llm import build_prompt, mock_llm, REFUSAL


AVAILABLE_TOOLS = {
    "get_order_details": get_order_details,
    "check_delay_compensation": check_delay_compensation,
    "predict_refund_risk": predict_refund_risk,
    "search_policy": search_policy
}


ROOT = Path(__file__).resolve().parents[1]

# Detect complete order-ID-like tokens, including malformed IDs.
ORDER_PATTERN = re.compile(r"\bORD(?=\d)[A-Z0-9]*\b", re.IGNORECASE)
_CLASSIFIER_CACHE = None


# --------------------------------------------------
# PART C MODEL ARCHITECTURE
# --------------------------------------------------

class TicketMLP(nn.Module):

    def __init__(self, input_dim=384, num_classes=6):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


def load_ticket_classifier():

    global _CLASSIFIER_CACHE

    if _CLASSIFIER_CACHE is not None:
        return _CLASSIFIER_CACHE

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint_path = ROOT / "models" / "ticket_mlp.pth"

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    label_encoder = LabelEncoder()
    label_encoder.fit(checkpoint["class_names"])

    if list(label_encoder.classes_) != list(checkpoint["class_names"]):
        raise ValueError(
            "Ticket category order does not match checkpoint."
        )

    mlp_model = TicketMLP(
        input_dim=checkpoint["input_dim"],
        num_classes=checkpoint["num_classes"]
    ).to(device)

    mlp_model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    mlp_model.eval()

    embedding_model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        device=str(device)
    )

    _CLASSIFIER_CACHE = {
        "device": device,
        "embedding_model": embedding_model,
        "mlp_model": mlp_model,
        "label_encoder": label_encoder
    }

    return _CLASSIFIER_CACHE


# --------------------------------------------------
# TOOL SELECTION RULE TABLE
# --------------------------------------------------

TOOL_RULE_TABLE = [
    {
        "condition": "Empty or malformed input/order ID",
        "tools": [],
        "decision": "Refuse before tool execution."
    },
    {
        "condition": "Current or remembered valid order ID",
        "tools": ["get_order_details", "check_delay_compensation"],
        "decision": "Execute both regardless of ticket category."
    },
    {
        "condition": "Conversation memory question without an order ID",
        "tools": [],
        "decision": "Use key facts, buffer and vector recall."
    },
    {
        "condition": "Greeting without an order ID",
        "tools": [],
        "decision": "Respond without business tools."
    },
    {
        "condition": "Other message without an order ID",
        "tools": ["search_policy"],
        "decision": "Use predicted ticket category to identify the policy-question path."
    },
    {
        "condition": "Explicit refund-risk request with valid order ID",
        "tools": ["predict_refund_risk"],
        "decision": "Add risk prediction after order lookup and compensation."
    }
]


# --------------------------------------------------
# STAGE 1: PERCEIVE
# --------------------------------------------------



def perceive(user_message, session):

    if not isinstance(user_message, str) or not user_message.strip():

        invalid_text = (
            user_message if isinstance(user_message, str) else ""
        )

        session.add_message("user", invalid_text)

        return {
            "error": "Please enter a valid message.",
            "validation_error": True
        }

    message = user_message.strip()
    order_matches = ORDER_PATTERN.findall(message)

    malformed_ids = [
        order_id for order_id in order_matches
        if not re.fullmatch(
            r"ORD\d{6}",
            order_id,
            re.IGNORECASE
        )
    ]

    session.add_message("user", message)
    session.extract_key_facts(message)

    recalled_turns = session.recall(message, k=2)
    memory_context = session.build_memory_context(message)

    session.turn_number += 1
    session.add_vector_memory(session.turn_number, message)

    try:

        classifier = load_ticket_classifier()

        category = classify_ticket(
            message,
            classifier["embedding_model"],
            classifier["mlp_model"],
            classifier["label_encoder"],
            device=str(classifier["device"])
        )

        classification_error = None

    except Exception as e:

        category = "unknown"
        classification_error = str(e)

    # Current order ID takes priority.
    if order_matches:

        order_id = order_matches[0].upper()
        order_id_source = "current_message"

    else:

        order_id = None
        order_id_source = None

        message_lower = message.lower()

        # Remembered order is also used for refund-risk requests.
        order_followup_terms = [
            "late",
            "lateness",
            "delay",
            "delayed",
            "compensation",
            "wallet credit",
            "refund risk",
            "refund probability",
            "risk prediction",
            "risk score"
        ]

        if any(term in message_lower for term in order_followup_terms):

            order_id = session.key_facts.get("last_order")

            if order_id:
                order_id_source = "memory"

    return {
        "raw_input": {"text": message},
        "user_message": message,
        "order_id": order_id,
        "order_id_source": order_id_source,
        "malformed_ids": malformed_ids,
        "ticket_category": category,
        "classification_error": classification_error,
        "key_facts": session.key_facts,
        "memory_context": memory_context,
        "recalled_turns": recalled_turns
    }


def reason(perceived):

    if "error" in perceived:
        return {
            "thought": "Invalid or empty user input.",
            "actions": []
        }

    message = perceived["user_message"]
    lower_message = message.lower()

    if perceived["malformed_ids"]:
        return {
            "thought": "Malformed order ID detected. Reject before calling tools.",
            "actions": []
        }

    order_id = perceived.get("order_id")

    risk_terms = [
        "refund risk",
        "refund probability",
        "risk prediction",
        "risk score"
    ]

    is_risk_request = any(
        term in lower_message for term in risk_terms
    )

    # Every valid order ID requires order lookup and compensation check.
    if order_id:

        actions = [
            {
                "action": "get_order_details",
                "action_input": {"order_id": order_id}
            },
            {
                "action": "check_delay_compensation",
                "action_input": {"order_id": order_id}
            }
        ]

        # Refund-risk prediction is an additional action.
        if is_risk_request:
            actions.append({
                "action": "predict_refund_risk",
                "action_input": {"order_id": order_id}
            })

        return {
            "thought": (
                "A valid current or remembered order ID is available. "
                "Check order details and compensation; "
                "also predict refund risk when requested."
            ),
            "actions": actions
        }

    memory_terms = [
        "remind me",
        "what did i ask",
        "asked earlier",
        "ask earlier",
        "what did i say",
        "which order i complained",
        "which order id did i tell you",
        "what order id did i tell you",
        "which order id did i share",
        "what was my order id",
        "what is my name",
        "who am i",
        "which city",
        "where do i live"
    ]

    if any(term in lower_message for term in memory_terms):
        return {
            "thought": (
                "The user is asking about previously shared information. "
                "Use conversation memory."
            ),
            "actions": [],
            "memory_question": True
        }

    if re.match(r"^(hi|hello|hey)\b", lower_message):
        return {
            "thought": (
                "Greeting detected. "
                "Respond without calling a business tool."
            ),
            "actions": [],
            "greeting": True
        }

    return {
        "thought": (
            f"Ticket category is {perceived['ticket_category']}. "
            "No applicable order ID is present. "
            "Search the policy handbook."
        ),
        "actions": [
            {
                "action": "search_policy",
                "action_input": {"query": message}
            }
        ]
    }

def act(reasoned):

    observations = []
    trace = []

    for selected_action in reasoned.get("actions", []):

        action = selected_action["action"]
        action_input = selected_action["action_input"]

        try:

            result = AVAILABLE_TOOLS[action](**action_input)

        except Exception as e:

            result = {"error": str(e)}

        observations.append({
            "tool": action,
            "result": result
        })

        trace.append({
            "thought": reasoned["thought"],
            "action": action,
            "action_input": action_input,
            "observation": result
        })

        # If order does not exist, stop after the first lookup.
        if (
            action == "get_order_details"
            and isinstance(result, dict)
            and "error" in result
        ):
            break

    return {
        "observations": observations,
        "trace": trace
    }


# --------------------------------------------------
# CONTEXT HELPERS
# --------------------------------------------------

def make_memory_chunk(perceived, session):

    message = perceived["user_message"].lower()
    facts = session.key_facts

    # Use recall captured before the current turn was stored.
    recalled = perceived.get("recalled_turns", [])

    # Handle questions asking for both order and name.
    if "which order i complained" in message:

        answer = (
            f"The order you complained about was "
            f"{facts.get('last_order', 'not available in memory')}. "
            f"Your name is "
            f"{facts.get('name', 'not available in memory')}."
        )

    elif "what is my name" in message or "who am i" in message:

        answer = (
            f"Your name is "
            f"{facts.get('name', 'not available in memory')}."
        )

    elif "which city" in message or "where do i live" in message:

        answer = (
            f"You told me you are from "
            f"{facts.get('city', 'a city not available in memory')}."
        )

    elif "what did i ask" in message or "ask earlier" in message:

        if recalled:

            best = recalled[0]

            answer = (
                f"Earlier, in turn {best['turn_number']}, "
                f"you asked: {best['text']} "
                f"(similarity: {best['score']:.4f})"
            )

        else:

            answer = (
                "I could not retrieve that earlier question from memory."
            )

    else:

        answer = f"Remembered information: {facts}."

    # Include the complete memory context in the first context chunk.
    memory_context = perceived.get("memory_context", "")

    text = answer

    if memory_context:
        text += "\n\n" + memory_context

    chunk = {
        "chunk_id": "memory_chunk",
        "policy_id": "MEMORY",
        "title": "Conversation Memory",
        "score": 1.0,
        "text": text
    }

    return chunk, recalled


def make_order_chunk(observations):

    details = None
    compensation = None
    risk = None

    for item in observations:

        if item["tool"] == "get_order_details":
            details = item["result"]

        elif item["tool"] == "check_delay_compensation":
            compensation = item["result"]

        elif item["tool"] == "predict_refund_risk":
            risk = item["result"]

    if not details:
        return None

    if "error" in details:

        return {
            "chunk_id": "tool_error",
            "policy_id": "TOOL",
            "title": "Order Lookup",
            "score": 1.0,
            "text": details["error"]
        }

    text = (
        f"Order ID: {details['order_id']}\n"
        f"City: {details['city']}\n"
        f"Payment mode: {details['payment_mode']}\n"
        f"Promised delivery: {details['promised_eta_min']} minutes\n"
        f"Actual delivery: {details['actual_delivery_min']} minutes\n"
        f"Delay: {details['delay_min']} minutes\n"
        f"Order value: INR {details['order_value']}\n"
        f"Membership: {details['membership_level']}\n"
    )

    if compensation and "error" not in compensation:

        text += (
            f"\nP01 compensation: INR "
            f"{compensation['wallet_credit_inr']}\n"
        )

        if compensation["wallet_credit_inr"] > 0:
            text += "The customer is eligible for delay compensation.\n"
        else:
            text += "The customer is not eligible for delay compensation.\n"

        text += "Source: [P01]\n"

    if risk and "error" not in risk:

        text += (
            f"\nRefund risk probability: "
            f"{risk['refund_risk_probability']}\n"
            f"Risk threshold: {risk['risk_threshold']}\n"
            f"High refund risk: {risk['high_refund_risk']}\n"
        )

    return {
        "chunk_id": "order_tool_results",
        "policy_id": "TOOL",
        "title": "Verified Order and Compensation Results",
        "score": 1.0,
        "text": text
    }


# --------------------------------------------------
# STAGE 4: OBSERVE
# --------------------------------------------------


def observe(perceived, reasoned, acted, session):

    message = perceived.get("user_message", "")

    # Invalid order ID: polite refusal without tools.
    if perceived.get("malformed_ids"):

        response = (
            "Please provide a valid order ID in the format ORD000000."
        )

    # Empty or whitespace-only input.
    elif "error" in perceived:

        response = "Please enter a valid message."

    else:

        observations = acted["observations"]

        # Unknown order: refuse after exactly one lookup.
        if observations and (
            observations[0]["tool"] == "get_order_details"
            and "error" in observations[0]["result"]
        ):

            response = (
                "Sorry, I could not find that order. "
                "Please check the order ID and try again."
            )

        else:

            retrieved_chunks = []

            # Memory questions use [MEMORY] as the first context chunk.
            if reasoned.get("memory_question"):

                memory_chunk, recalled = make_memory_chunk(
                    perceived,
                    session
                )

                retrieved_chunks.append(memory_chunk)

            # Greeting without business tools.
            elif reasoned.get("greeting"):

                response = (
                    "Hello! How can I help you with your order "
                    "or a Swiggy Care policy question?"
                )

            # Order details and compensation results.
            elif observations and observations[0]["tool"] == "get_order_details":

                order_chunk = make_order_chunk(observations)

                if order_chunk:
                    retrieved_chunks.append(order_chunk)

            # Policy retrieval results.
            elif observations and observations[0]["tool"] == "search_policy":

                policy_result = observations[0]["result"]

                if "error" not in policy_result:

                    retrieved_chunks.extend(
                        policy_result.get("results", [])
                    )

            # Build the Part D prompt only when context is available.
            if reasoned.get("greeting"):
                pass

            elif retrieved_chunks:

                history_messages = session.history_for_prompt()

                history = "\n".join(
                    f"{item['role']}: {item['text']}"
                    for item in history_messages
                )

                prompt = build_prompt(
                    message,
                    retrieved_chunks,
                    history
                )

                # mock_llm accepts exactly one prompt argument.
                response = mock_llm(prompt)

            else:
                response = REFUSAL

    session.add_message("assistant", response)

    return response


# --------------------------------------------------
# MAIN AGENT
# --------------------------------------------------

def run_agent(message, session):

    if session is None:
        session = ConversationMemory()

    # Stage 1: Perceive
    perceived = perceive(message, session)

    # Stage 2: Reason
    reasoned = reason(perceived)

    # Stage 3: Act
    acted = act(reasoned)

    # Stage 4: Observe
    response = observe(
        perceived,
        reasoned,
        acted,
        session
    )

    trace = acted["trace"]

    # Every turn must have a trace entry.
    if not trace:

        trace = [{
            "thought": reasoned.get("thought"),
            "action": None,
            "action_input": None,
            "observation": response
        }]

    return {
        "response": response,
        "trace": trace,
        "ticket_category": perceived.get("ticket_category"),
        "order_id": perceived.get("order_id"),
        "memory_context": perceived.get("memory_context", "")
    }
