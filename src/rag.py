import re

def chunk_policy_sections(policy_text):
    sections = re.split(
        r"(?=^## P\d{2} - )",
        policy_text,
        flags=re.MULTILINE
    )

    chunks = []

    for section in sections:
        section = section.strip()

        if not section or not section.startswith("## P"):
            continue

        lines = section.splitlines()
        title = lines[0].replace("## ", "").strip()

        match = re.match(r"(P\d{2})\s+-\s+(.+)", title)

        if not match:
            continue

        policy_id = match.group(1)
        policy_title = match.group(2).strip()

        chunks.append({
            "chunk_id": f"{policy_id}_chunk",
            "policy_id": policy_id,
            "title": policy_title,
            "text": section
        })

    return chunks


def chunk_fixed_size(text, chunk_size=200):
    chunks = []

    for start in range(0, len(text), chunk_size):
        chunk = text[start:start + chunk_size]

        chunks.append({
            "chunk_id": f"fixed_{len(chunks) + 1:02d}",
            "text": chunk
        })

    return chunks


import numpy as np


def custom_cosine_similarity(a, b):
    numerator = np.dot(a, b)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return numerator / denominator


def retrieve_sections(query, section_chunks, section_embeddings,
                      embedding_model, top_k=3):

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )[0]

    scores = np.array([
        custom_cosine_similarity(query_embedding, vector)
        for vector in section_embeddings
    ])

    top_indices = np.argsort(scores)[::-1][:top_k]

    return [
        {
            "chunk_id": section_chunks[i]["chunk_id"],
            "policy_id": section_chunks[i]["policy_id"],
            "title": section_chunks[i]["title"],
            "score": float(scores[i]),
            "text": section_chunks[i]["text"]
        }
        for i in top_indices
    ]

def build_prompt(query, retrieved_chunks):
    context_parts = []

    for chunk in retrieved_chunks:
        context_parts.append(
            f"[{chunk['policy_id']}]\n{chunk['text']}"
        )

    context = "\n\n".join(context_parts)

    return f"""Goal:
Answer the customer's question using the supplied Care Policy Handbook context.

Context:
{context}

Constraint:
- Use only the supplied policy context.
- Do not invent facts or policy rules.
- Cite the relevant policy ID.
- If the context is insufficient, refuse to answer.

Format:
Answer: A concise customer-friendly response.
Source: [Policy ID]

Example 1:
Customer: My delivery arrived 45 minutes late.
Answer: You are eligible for a 50 INR wallet credit.
Source: [P01]

Example 2:
Customer: How long does an approved UPI refund take?
Answer: Your approved UPI refund should take 2-3 business days.
Source: [P02]

Customer Question:
{query}
"""


def retrieve_fixed(query, fixed_chunks, fixed_embeddings,
                   embedding_model, top_k=3):

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )[0]

    scores = np.array([
        custom_cosine_similarity(query_embedding, vector)
        for vector in fixed_embeddings
    ])

    indices = np.argsort(scores)[::-1][:top_k]

    return [
        {
            "chunk_id": fixed_chunks[i]["chunk_id"],
            "policy_id": fixed_chunks[i]["policy_id"],
            "score": float(scores[i]),
            "text": fixed_chunks[i]["text"]
        }
        for i in indices
    ]


def keyword_retrieve(query, chunks, top_k=3):
    query_words = set(
        re.findall(r"\\b[a-z0-9]+\\b", query.lower())
    )

    results = []

    for chunk in chunks:
        text_words = set(
            re.findall(r"\\b[a-z0-9]+\\b", chunk["text"].lower())
        )

        score = len(query_words.intersection(text_words))

        results.append({
            "policy_id": chunk["policy_id"],
            "score": score
        })

    results.sort(key=lambda x: x["score"], reverse=True)

    return results[:top_k]
