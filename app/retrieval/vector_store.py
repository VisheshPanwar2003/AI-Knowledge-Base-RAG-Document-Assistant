import chromadb
from app.config import settings
from app.embeddings.gemini_embedder import embed_texts, embed_query

chroma_client = chromadb.PersistentClient(path=settings.chroma_db_path)
collection = chroma_client.get_or_create_collection(
    name="knowledge_base_chunks",
    metadata={"hnsw:space": "cosine"},
)

def store_chunks(chunks: list[dict]) -> int:
    if not chunks:
        return 0

    ids = [c["id"] for c in chunks]
    texts = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]
    embeddings = embed_texts(texts)

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    return len(chunks)

def search_kb(kb_id: str, query: str, top_k: int = 5) -> list[dict]:
    query_vector = embed_query(query)
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        where={"kb_id": kb_id},
        include=["documents", "metadatas", "distances"],
    )

    matches = []
    if not results["documents"] or not results["documents"][0]:
        return matches

    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        matches.append({
            "text": doc,
            "filename": meta["filename"],
            "doc_id": meta["doc_id"],
            "chunk_index": meta["chunk_index"],
            "score": round(1 - dist, 4),
        })
    return matches

def delete_document_vectors(doc_id: str) -> None:
    collection.delete(where={"doc_id": doc_id})

def delete_kb_vectors(kb_id: str) -> None:
    collection.delete(where={"kb_id": kb_id})