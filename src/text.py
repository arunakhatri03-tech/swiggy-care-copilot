import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

STOP_WORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def preprocess_text(text):
    cleaned = clean_text(text)
    tokens = word_tokenize(cleaned)
    tokens = [
        STEMMER.stem(word)
        for word in tokens
        if word not in STOP_WORDS
    ]
    return " ".join(tokens)


def classify_ticket(text, embedding_model, mlp_model, label_encoder, device="cpu"):
    import torch

    processed = preprocess_text(text)
    embedding = embedding_model.encode(
        [processed],
        convert_to_numpy=True
    )

    mlp_model.eval()

    with torch.no_grad():
        tensor = torch.tensor(
            embedding,
            dtype=torch.float32,
            device=device
        )
        logits = mlp_model(tensor)
        predicted_index = torch.argmax(logits, dim=1).item()

    return label_encoder.inverse_transform([predicted_index])[0]
