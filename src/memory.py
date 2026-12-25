from sentence_transformers import SentenceTransformer
import numpy as np
import re

MAX_CONTEXT_TOKENS = 150
MEMORY_RECALL_K = 2


class Memory:

    def __init__(self):
        self.conversation_buffer = []
        self.key_facts = {}
        self.vector_memories = []
        self.turn_number = 0
        self.embedding_model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

    def add_message(self, role, text):
        if role == "assistant":
            role = "AI"

        self.conversation_buffer.append({
            "role": role,
            "text": text
        })

    def extract_key_facts(self, text):
        name_match = re.search(
            r"\b(?:I am|my name is)\s+([A-Za-z]+)",
            text,
            re.IGNORECASE
        )

        city_match = re.search(
            r"\bfrom\s+([A-Za-z]+)",
            text,
            re.IGNORECASE
        )

        order_match = re.search(
            r"\b(ORD\d{6})\b",
            text,
            re.IGNORECASE
        )

        if name_match:
            self.key_facts["name"] = name_match.group(1)

        if city_match:
            self.key_facts["city"] = city_match.group(1)

        if order_match:
            self.key_facts["last_order"] = order_match.group(1).upper()

    def add_vector_memory(self, turn_number, text):
        embedding = self.embedding_model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        self.vector_memories.append({
            "turn_number": turn_number,
            "text": text,
            "embedding": embedding
        })

    def recall(self, query, k=MEMORY_RECALL_K):
        if not self.vector_memories:
            return []

        query_embedding = self.embedding_model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        results = []

        for memory in self.vector_memories:
            similarity = float(
                np.dot(query_embedding, memory["embedding"])
            )

            results.append({
                "turn_number": memory["turn_number"],
                "text": memory["text"],
                "score": similarity
            })

        results.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return results[:k]

    def history_for_prompt(self):
        turns = []

        for i in range(0, len(self.conversation_buffer) - 1, 2):
            pair = self.conversation_buffer[i:i + 2]

            if pair[0]["role"] == "user" and pair[1]["role"] == "AI":
                turns.append(pair)

        selected_turns = []
        token_count = 0
        budget = MAX_CONTEXT_TOKENS

        for turn in reversed(turns):
            turn_tokens = sum(
                len(message["text"].split())
                for message in turn
            )

            # Skip a turn that cannot fit even by itself.
            if turn_tokens > budget:
                continue

            # Keep the newest consecutive complete turns.
            if token_count + turn_tokens > budget:
                break

            selected_turns.append(turn)
            token_count += turn_tokens

        return [
            message
            for turn in reversed(selected_turns)
            for message in turn
        ]

    def build_memory_context(self, query):
        recalled = self.recall(query)
        recent = self.history_for_prompt()

        context = []

        if recalled or self.key_facts:
            memory_parts = []

            if self.key_facts:
                memory_parts.append(
                    "Key facts: " + str(self.key_facts)
                )

            for item in recalled:
                memory_parts.append(
                    f"Turn {item['turn_number']}: {item['text']}"
                )

            context.append(
                "[MEMORY]\n" + "\n".join(memory_parts)
            )

        if recent:
            recent_text = "\n".join(
                f"{item['role']}: {item['text']}"
                for item in recent
            )

            context.append(
                "[RECENT CONVERSATION]\n" + recent_text
            )

        return "\n\n".join(context)


ConversationMemory = Memory
