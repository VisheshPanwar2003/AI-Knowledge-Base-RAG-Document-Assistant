from google import genai
from app.config import settings

client = genai.Client(api_key=settings.gemini_api_key)

def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    response = client.models.embed_content(
        model=settings.embedding_model,
        contents=texts,
    )
    return [emb.values for emb in response.embeddings]

def embed_query(query: str) -> list[float]:
    response = client.models.embed_content(
        model=settings.embedding_model,
        contents=query,
    )
    return response.embeddings[0].values