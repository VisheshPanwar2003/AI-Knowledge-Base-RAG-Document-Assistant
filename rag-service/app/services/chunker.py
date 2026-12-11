from dataclasses import dataclass
from typing import List, Optional
from app.core.config import settings
from app.services.parser import ExtractedPage


@dataclass
class TextChunk:
    chunk_index: int
    text: str
    page_number: Optional[int]


def _split_recursive(text: str, chunk_size: int, overlap: int) -> List[str]:
    if len(text) <= chunk_size:
        return [text]

    separators = ["\n\n", "\n", ". ", " "]
    chunks: List[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            split_pos = -1
            for sep in separators:
                candidate = text.rfind(sep, start + int(chunk_size * 0.5), end)
                if candidate != -1:
                    split_pos = candidate + len(sep)
                    break
            if split_pos != -1:
                end = split_pos

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break
        start = max(end - overlap, start + 1)

    return chunks


def chunk_pages(
    pages: List[ExtractedPage],
    chunk_size: int = settings.chunk_size,
    overlap: int = settings.chunk_overlap,
) -> List[TextChunk]:
    result: List[TextChunk] = []
    global_idx = 0

    for page in pages:
        pieces = _split_recursive(page.text, chunk_size=chunk_size, overlap=overlap)
        for piece in pieces:
            result.append(
                TextChunk(
                    chunk_index=global_idx,
                    text=piece,
                    page_number=page.page_number,
                )
            )
            global_idx += 1

    return result