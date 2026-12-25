
from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

ORDER_ID_PATTERN = re.compile(r"^ORD\d{6}$")


def _find_order(order_id):
    """Validate an order ID and retrieve its cleaned order record."""
    if not isinstance(order_id, str) or not ORDER_ID_PATTERN.fullmatch(order_id.strip()):
        return {"error": "Please provide a valid order ID in the format ORD000000."}

    orders_path = ROOT / "data" / "processed" / "orders_clean.csv"

    if not orders_path.exists():
        return {"error": "Cleaned orders data is unavailable."}

    orders = pd.read_csv(orders_path)
    order = orders.loc[orders["order_id"] == order_id.strip()]

    if order.empty:
        return {"error": f"Order {order_id.strip()} not found."}

    return order.iloc[0].to_dict()


def get_order_details(order_id):
    """Return the required details for a valid order ID."""
    order = _find_order(order_id)

    if "error" in order:
        return order

    delay = int(
        order["actual_delivery_min"] - order["promised_eta_min"]
    )

    return {
        "order_id": order["order_id"],
        "city": order["city"],
        "payment_mode": order["payment_mode"],
        "promised_eta_min": int(order["promised_eta_min"]),
        "actual_delivery_min": int(order["actual_delivery_min"]),
        "delay_min": delay,
        "order_value": float(order["order_value_inr"]),
        "membership_level": order["membership_level"]
    }


def check_delay_compensation(order_id):
    """Calculate delay compensation according to policy P01."""
    order = get_order_details(order_id)

    if "error" in order:
        return order

    delay = order["delay_min"]

    if delay >= 60:
        credit = 100
    elif delay >= 30:
        credit = 50
    else:
        credit = 0

    return {
        "order_id": order["order_id"],
        "delay_min": delay,
        "wallet_credit_inr": credit,
        "eligible": credit > 0,
        "policy_id": "P01"
    }


def predict_refund_risk(order_id):
    """Predict refund risk using the trained Part B model."""
    order = _find_order(order_id)

    if "error" in order:
        return order

    try:
        import predict

        probability = predict.predict_one(order)
        threshold = predict.RISK_THRESHOLD

        return {
            "order_id": order_id.strip(),
            "refund_risk_probability": round(float(probability), 6),
            "risk_threshold": float(threshold),
            "high_refund_risk": bool(probability >= threshold)
        }

    except Exception as e:
        return {
            "error": f"Refund risk prediction failed: {str(e)}"
        }


_POLICY_CACHE = None


def search_policy(query, top_k=3):
    """Retrieve the top matching policy sections using Part D RAG."""
    global _POLICY_CACHE

    if not isinstance(query, str) or not query.strip():
        return {"error": "A valid policy query is required."}

    try:
        if _POLICY_CACHE is None:
            import numpy as np
            from sentence_transformers import SentenceTransformer
            import rag

            store_path = ROOT / "data" / "processed" / "section_store"

            section_chunks = []
            section_embeddings = []

            for i in range(1, 13):
                policy_id = f"P{i:02d}"

                text_path = store_path / f"{policy_id}_chunk.txt"
                embedding_path = store_path / f"{policy_id}_chunk.npy"

                content = text_path.read_text(encoding="utf-8")
                lines = content.splitlines()

                section_chunks.append({
                    "chunk_id": lines[0].replace("Chunk ID: ", ""),
                    "policy_id": lines[1].replace("Policy ID: ", ""),
                    "title": lines[2].replace("Title: ", ""),
                    "text": "\n".join(lines[4:])
                })

                section_embeddings.append(np.load(embedding_path))

            embedding_model = SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2"
            )

            _POLICY_CACHE = {
                "chunks": section_chunks,
                "embeddings": np.array(section_embeddings),
                "model": embedding_model,
                "rag": rag
            }

        results = _POLICY_CACHE["rag"].retrieve_sections(
            query=query.strip(),
            section_chunks=_POLICY_CACHE["chunks"],
            section_embeddings=_POLICY_CACHE["embeddings"],
            embedding_model=_POLICY_CACHE["model"],
            top_k=top_k
        )

        return {
            "query": query.strip(),
            "results": results,
            "result_count": len(results)
        }

    except Exception as e:
        return {"error": f"Policy search failed: {str(e)}"}
