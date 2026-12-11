from typing import Any, Dict, List
import chromadb
from google import genai
from google.genai import types
from app.core.config import settings
from app.schemas.rag_schemas import Citation
from app.services.chunker import TextChunk


class VectorStoreService:
    def __init__(self) -> None:
        self.genai_client = genai.Client(api_key=settings.gemini_api_key)
        self.chroma_client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        self.collection = self.chroma_client.get_or_create_collection(
            name=settings.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _embed_texts(self, texts: List[str], task_type: str) -> List[List[float]]:
        response = self.genai_client.models.embed_content(
            model=settings.embedding_model,
            contents=texts,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        return [item.values for item in response.embeddings]

    def index_chunks(
        self,
        kb_id: str,
        doc_id: str,
        source_name: str,
        chunks: List[TextChunk],
    ) -> int:
        # Idempotency: clear any existing chunks for this doc_id before inserting
        self.delete_document(kb_id=kb_id, doc_id=doc_id)

        texts = [c.text for c in chunks]
        embeddings = self._embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")

        ids = [f"{doc_id}_{c.chunk_index}" for c in chunks]
        metadatas: List[Dict[str, Any]] = []
        for c in chunks:
            meta: Dict[str, Any] = {
                "kb_id": kb_id,
                "doc_id": doc_id,
                "source_name": source_name,
                "chunk_index": c.chunk_index,
            }
            if c.page_number is not None:
                meta["page_number"] = c.page_number
            metadatas.append(meta)

        self.collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(chunks)

    def search_similar(
        self,
        kb_id: str,
        allowed_doc_ids: List[str],
        query: str,
        top_k: int,
        min_similarity: float,
    ) -> List[Citation]:
        if not allowed_doc_ids:
            return []

        query_embedding = self._embed_texts([query], task_type="RETRIEVAL_QUERY")[0]

        where_filter: Dict[str, Any] = {
            "$and": [
                {"kb_id": {"$eq": kb_id}},
                {"doc_id": {"$in": allowed_doc_ids}},
            ]
        }

        raw = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        docs = raw.get("documents", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        distances = raw.get("distances", [[]])[0]

        matches: List[Citation] = []
        for doc_text, meta, dist in zip(docs, metas, distances):
            # Cosine distance in Chroma ranges from 0 (identical) to 2 (opposite)
            similarity = round(max(0.0, 1.0 - float(dist)), 4)
            if similarity < min_similarity:
                continue

            matches.append(
                Citation(
                    citation_index=len(matches) + 1,
                    doc_id=meta["doc_id"],
                    source_name=meta["source_name"],
                    page_number=meta.get("page_number"),
                    chunk_index=int(meta["chunk_index"]),
                    excerpt=doc_text,
                    relevance_score=similarity,
                )
            )

        return matches

    def delete_document(self, kb_id: str, doc_id: str) -> int:
        existing = self.collection.get(
            where={
                "$and": [
                    {"kb_id": {"$eq": kb_id}},
                    {"doc_id": {"$eq": doc_id}},
                ]
            }
        )
        existing_ids = existing.get("ids", [])
        if existing_ids:
            self.collection.delete(ids=existing_ids)
        return len(existing_ids)