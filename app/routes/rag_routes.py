from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from app.ingestion.parser import extract_text, chunk_document
from app.retrieval.vector_store import store_chunks, delete_document_vectors, delete_kb_vectors
from app.services.rag_pipeline import answer_question

router = APIRouter()

class QueryRequest(BaseModel):
    kb_id: str
    question: str
    top_k: int = 5

@router.post("/ingest")
async def ingest_document(
    file: UploadFile = File(...),
    kb_id: str = Form(...),
    doc_id: str = Form(...),
):
    try:
        file_bytes = await file.read()
        raw_text = extract_text(file_bytes, file.filename)
        if not raw_text:
            raise HTTPException(status_code=400, detail="No extractable text found in document.")

        chunks = chunk_document(raw_text, kb_id=kb_id, doc_id=doc_id, filename=file.filename)
        chunk_count = store_chunks(chunks)

        return {
            "status": "indexed",
            "doc_id": doc_id,
            "filename": file.filename,
            "chunk_count": chunk_count,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

@router.post("/query")
async def query_kb(payload: QueryRequest):
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    return answer_question(kb_id=payload.kb_id, question=payload.question, top_k=payload.top_k)

@router.delete("/documents/{doc_id}")
async def remove_document(doc_id: str):
    delete_document_vectors(doc_id)
    return {"status": "deleted", "doc_id": doc_id}

@router.delete("/kbs/{kb_id}")
async def remove_kb(kb_id: str):
    delete_kb_vectors(kb_id)
    return {"status": "deleted", "kb_id": kb_id}