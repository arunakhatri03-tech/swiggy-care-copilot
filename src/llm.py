
import re

MIN_SCORE = 0.35
REFUSAL = "No policy found for this question."


def build_prompt(query, chunks, history=""):
    """
    Build a structured prompt using retrieved policy or memory chunks.
    """

    context_parts = []

    if not chunks:
        context_parts.append("INSUFFICIENT: YES")
    else:
        first_score = chunks[0].get("score", 0)

        if first_score < MIN_SCORE:
            context_parts.append("INSUFFICIENT: YES")
        else:
            context_parts.append("INSUFFICIENT: NO")

            for chunk in chunks:
                policy_id = chunk.get("policy_id", "")
                text = chunk.get("text", "")

                if policy_id == "MEMORY":
                    source_tag = "[MEMORY]"
                else:
                    source_tag = f"[{policy_id}]"

                context_parts.append(f"{source_tag}\n{text}")

    context = "\n\n".join(context_parts)

    return f"""Goal:
Answer the customer's question using the provided context.

Context:
{context}

History:
{history}

Constraint:
- Use only the provided context.
- Do not invent information.
- Cite the source policy ID or [MEMORY].
- If the context is insufficient, refuse plainly.
- Keep the answer under 80 words.

Format:
Answer: <concise answer>
Source: [POLICY_ID] or [MEMORY]

Example:
Customer Question: My food arrived late. Will I get compensation?
Context: [P01] Delays of 30 minutes or more qualify for compensation.
Answer: Delays of 30 minutes or more qualify for compensation. [P01]

Customer Question: What is the capital of Australia?
Context: INSUFFICIENT: YES
Answer: No policy found for this question.

Customer Question:
{query}
"""


def mock_llm(prompt):
    """
    Deterministic local mock LLM.
    Uses only the first context chunk.
    """

    context_match = re.search(
        r"Context:\s*(.*?)\n\nHistory:",
        prompt,
        flags=re.DOTALL
    )

    if not context_match:
        return REFUSAL

    context = context_match.group(1).strip()

    if not context or "INSUFFICIENT: YES" in context:
        return REFUSAL

    if "INSUFFICIENT: NO" in context:
        context = context.replace("INSUFFICIENT: NO", "", 1).strip()

    source_match = re.search(
        r"^\[([A-Z0-9_]+)\]\s*$",
        context,
        re.MULTILINE
    )

    if not source_match:
        return REFUSAL

    source_tag = source_match.group(1)

    first_chunk = context[source_match.end():].strip()

    first_chunk = re.split(
        r"\n\n\[[A-Z0-9_]+\]\s*\n",
        first_chunk,
        maxsplit=1
    )[0].strip()

    lines = [
        line.strip()
        for line in first_chunk.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    answer_text = " ".join(lines)
    answer_text = " ".join(answer_text.split()[:70])

    if not answer_text:
        return REFUSAL

    return f"{answer_text} [{source_tag}]"


def answer(query):
    """
    Retrieve relevant policy context and generate a deterministic answer.
    """

    from tools import search_policy

    if not isinstance(query, str) or not query.strip():
        return REFUSAL

    retrieval = search_policy(query.strip())

    if "error" in retrieval:
        return REFUSAL

    chunks = retrieval.get("results", [])

    if not chunks:
        return REFUSAL

    prompt = build_prompt(query.strip(), chunks)
    return mock_llm(prompt)
