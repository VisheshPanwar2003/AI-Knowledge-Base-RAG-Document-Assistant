from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from app.core.security import verify_internal_api_key
from app.schemas.rag_schemas import (
    DeleteDocumentResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SearchRequest,
    SearchResponse,
)
from app.services.chunker import chunk_pages
from app.services.generator import GroundedGeneratorService
from app.services.parser import parse_document
from app.services.vector_store import VectorStoreService

router = APIRouter(
    prefix="/api/v1",
    dependencies=[Depends(verify_internal_api_key)],
)

vector_store = VectorStoreService()
generator = GroundedGeneratorService()


@router.post("/ingest", response_model=IngestResponse)
async def ingest_document(
    file: UploadFile = File(...),
    kb_id: str = Form(...),
    doc_id: str = Form(...),
    source_name: str = Form(...),
) -> IngestResponse:
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")

    try:
        pages = parse_document(file_bytes=file_bytes, filename=source_name)
        chunks = chunk_pages(pages)
        chunks_created = vector_store.index_chunks(
            kb_id=kb_id,
            doc_id=doc_id,
            source_name=source_name,
            chunks=chunks,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion failed: {exc}",
        ) from exc

    return IngestResponse(
        doc_id=doc_id,
        kb_id=kb_id,
        chunks_created=chunks_created,
        pages_processed=len(pages),
    )


@router.post("/query", response_model=QueryResponse)
async def query_knowledge_base(payload: QueryRequest) -> QueryResponse:
    retrieved = vector_store.search_similar(
        kb_id=payload.kb_id,
        allowed_doc_ids=payload.allowed_doc_ids,
        query=payload.question,
        top_k=payload.top_k,
        min_similarity=payload.min_similarity,
    )
    return generator.generate_answer(
        question=payload.question,
        retrieved_chunks=retrieved,
        chat_history=payload.chat_history,
    )


@router.post("/search", response_model=SearchResponse)
async def semantic_search(payload: SearchRequest) -> SearchResponse:
    results = vector_store.search_similar(
        kb_id=payload.kb_id,
        allowed_doc_ids=payload.allowed_doc_ids,
        query=payload.query,
        top_k=payload.top_k,
        min_similarity=payload.min_similarity,
    )
    return SearchResponse(results=results)


@router.delete("/documents/{doc_id}", response_model=DeleteDocumentResponse)
async def delete_document_vectors(
    doc_id: str,
    kb_id: str = Query(..., min_length=1),
) -> DeleteDocumentResponse:
    deleted_count = vector_store.delete_document(kb_id=kb_id, doc_id=doc_id)
    return DeleteDocumentResponse(
        doc_id=doc_id,
        deleted_chunks=deleted_count,
    )