from fastapi import FastAPI
from app.routes.rag_routes import router

app = FastAPI(title="AI Knowledge Base - RAG Service")
app.include_router(router, prefix="/rag", tags=["RAG"])

@app.get("/health")
def health_check():
    return {"status": "ok"}