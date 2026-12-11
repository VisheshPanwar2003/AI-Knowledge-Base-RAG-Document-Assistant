from typing import List
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from app.core.config import settings
from app.schemas.rag_schemas import ChatMessage, Citation, QueryResponse


class _GroundedLLMOutput(BaseModel):
    grounded: bool = Field(
        description="True ONLY if the provided sources explicitly contain enough information to answer the question. False otherwise."
    )
    answer: str = Field(
        description="Answer written strictly from the sources with inline markers like [1], [2]. If grounded is false, state that the uploaded sources do not contain this information."
    )
    used_citation_indices: List[int] = Field(
        default_factory=list,
        description="List of source numbers (e.g. [1, 2]) actually cited in the answer. Empty if grounded is false.",
    )


SYSTEM_INSTRUCTION = """You are a strict, zero-hallucination document research assistant.
Rules you must obey without exception:
1. Answer ONLY using facts explicitly stated in the provided <sources> blocks.
2. NEVER use outside knowledge, assumptions, or extrapolations.
3. Every factual statement in your answer MUST include an inline citation marker matching the source number, e.g. [1] or [1][2].
4. If the <sources> do not contain enough information to answer the question reliably, set `grounded` to false, set `used_citation_indices` to [], and set `answer` to: "I could not find any information about that in your uploaded knowledge base documents."
5. Keep your answer clear, direct, and faithful to the exact wording of the sources."""


class GroundedGeneratorService:
    def __init__(self) -> None:
        self.client = genai.Client(api_key=settings.gemini_api_key)

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: List[Citation],
        chat_history: List[ChatMessage],
    ) -> QueryResponse:
        # Anti-hallucination guardrail #1: Short-circuit if nothing cleared similarity threshold
        if not retrieved_chunks:
            return QueryResponse(
                grounded=False,
                answer="I could not find any information about that in your uploaded knowledge base documents.",
                citations=[],
            )

        formatted_sources = []
        for c in retrieved_chunks:
            page_label = f"Page {c.page_number}" if c.page_number is not None else "N/A"
            formatted_sources.append(
                f"[{c.citation_index}] File: {c.source_name} ({page_label})\nExcerpt:\n{c.excerpt}"
            )
        sources_block = "\n\n---\n\n".join(formatted_sources)

        recent_history = chat_history[-6:]  # Keep last 3 turns for follow-up context
        history_block = ""
        if recent_history:
            lines = [f"{m.role.upper()}: {m.content}" for m in recent_history]
            history_block = "<recent_chat_history>\n" + "\n".join(lines) + "\n</recent_chat_history>\n\n"

        user_prompt = (
            f"{history_block}"
            f"<sources>\n{sources_block}\n</sources>\n\n"
            f"Question: {question}"
        )

        response = self.client.models.generate_content(
            model=settings.generation_model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.0,  # Deterministic, zero-creativity grounding
                response_mime_type="application/json",
                response_schema=_GroundedLLMOutput,
            ),
        )

        parsed = _GroundedLLMOutput.model_validate_json(response.text)

        if not parsed.grounded or not parsed.used_citation_indices:
            return QueryResponse(
                grounded=False,
                answer="I could not find any information about that in your uploaded knowledge base documents.",
                citations=[],
            )

        # Keep only citations actually referenced by the LLM and re-index cleanly if needed
        chunk_by_idx = {c.citation_index: c for c in retrieved_chunks}
        verified_citations: List[Citation] = []
        for idx in dict.fromkeys(parsed.used_citation_indices):
            if idx in chunk_by_idx:
                verified_citations.append(chunk_by_idx[idx])

        if not verified_citations:
            return QueryResponse(
                grounded=False,
                answer="I could not find any information about that in your uploaded knowledge base documents.",
                citations=[],
            )

        return QueryResponse(
            grounded=True,
            answer=parsed.answer,
            citations=verified_citations,
        )