from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class Citation(BaseModel):
    citation_index: int
    doc_id: str
    source_name: str
    page_number: Optional[int] = None
    chunk_index: int
    excerpt: str
    relevance_score: float


class IngestResponse(BaseModel):
    doc_id: str
    kb_id: str
    status: Literal["indexed"] = "indexed"
    chunks_created: int
    pages_processed: int


class QueryRequest(BaseModel):
    kb_id: str = Field(..., min_length=1)
    allowed_doc_ids: List[str] = Field(default_factory=list)
    question: str = Field(..., min_length=1)
    chat_history: List[ChatMessage] = Field(default_factory=list)
    top_k: int = Field(default=5, ge=1, le=20)
    min_similarity: float = Field(default=0.60, ge=0.0, le=1.0)


class QueryResponse(BaseModel):
    grounded: bool
    answer: str
    citations: List[Citation]


class SearchRequest(BaseModel):
    kb_id: str = Field(..., min_length=1)
    allowed_doc_ids: List[str] = Field(default_factory=list)
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=8, ge=1, le=30)
    min_similarity: float = Field(default=0.55, ge=0.0, le=1.0)


class SearchResponse(BaseModel):
    results: List[Citation]


class DeleteDocumentResponse(BaseModel):
    doc_id: str
    deleted_chunks: int
    status: Literal["deleted"] = "deleted"