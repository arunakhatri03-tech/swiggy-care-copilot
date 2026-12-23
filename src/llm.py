MIN_SCORE = 0.35

REFUSAL = "I cannot answer this question from the available Care Policy Handbook."

def mock_llm(query, retrieved_chunks):
    if not retrieved_chunks:
        return REFUSAL

    first_chunk = retrieved_chunks[0]

    if first_chunk["score"] < MIN_SCORE:
        return REFUSAL

    policy_id = first_chunk["policy_id"]

    lines = first_chunk["text"].splitlines()
    policy_body = "\n".join(
        line for line in lines
        if not line.strip().startswith("##")
    ).strip()

    return (
        f"Answer: {policy_body}\n"
        f"Source: [{policy_id}]"
    )
