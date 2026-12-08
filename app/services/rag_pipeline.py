from google import genai
from google.genai import types
from app.config import settings
from app.retrieval.vector_store import search_kb

client = genai.Client(api_key=settings.gemini_api_key)

SYSTEM_INSTRUCTION = """You are a precise Knowledge Base Assistant.
Answer the user's question using ONLY the provided Context Snippets.
Rules:
1. Do not use outside knowledge or make assumptions beyond the context.
2. Cite your sources inline using the format.
3. If the provided context does not contain enough information to answer the question, respond strictly with: "I could not find that information in the uploaded documents."
"""

def answer_question(kb_id: str, question: str, top_k: int = 5) -> dict:
    matches = search_kb(kb_id=kb_id, query=question, top_k=top_k)

    if not matches:
        return {
            "answer": "I could not find that information in the uploaded documents.",
            "sources": [],
        }

    context_blocks = []
    for idx, m in enumerate(matches, start=1):
        context_blocks.append(
            f"--- Snippet {idx} (Source: {m['filename']}, Chunk: {m['chunk_index']}) ---\n{m['text']}"
        )
    formatted_context = "\n\n".join(context_blocks)

    prompt = f"Context Snippets:\n{formatted_context}\n\nQuestion: {question}"

    response = client.models.generate_content(
        model=settings.llm_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.2,
        ),
    )

    return {
        "answer": response.text,
        "sources": [
            {
                "doc_id": m["doc_id"],
                "filename": m["filename"],
                "chunk_index": m["chunk_index"],
                "snippet": m["text"][:250] + ("..." if len(m["text"]) > 250 else ""),
                "score": m["score"],
            }
            for m in matches
        ],
    }