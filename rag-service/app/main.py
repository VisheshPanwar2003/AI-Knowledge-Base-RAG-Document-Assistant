from fastapi import FastAPI
from app.api.routes import router as rag_router

app = FastAPI(
    title="AI Knowledge Base - RAG Microservice",
    version="1.0.0",
    description="Zero-hallucination document ingestion, ChromaDB retrieval, and Gemini citation engine.",
)


@app.get("/health", tags=["Health"])
async def health_check() -> dict:
    return {"status": "ok", "service": "rag-service"}


app.include_router(rag_router)