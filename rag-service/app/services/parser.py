from dataclasses import dataclass
from io import BytesIO
from typing import List, Optional
from docx import Document as DocxDocument
from pypdf import PdfReader


@dataclass
class ExtractedPage:
    text: str
    page_number: Optional[int]


def parse_document(file_bytes: bytes, filename: str) -> List[ExtractedPage]:
    lower_name = filename.lower()

    if lower_name.endswith(".pdf"):
        reader = PdfReader(BytesIO(file_bytes))
        pages: List[ExtractedPage] = []
        for idx, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            cleaned = "\n".join(line.strip() for line in raw_text.splitlines() if line.strip())
            if cleaned:
                pages.append(ExtractedPage(text=cleaned, page_number=idx))
        if not pages:
            raise ValueError("No extractable text found in PDF (possibly scanned/image-only).")
        return pages

    if lower_name.endswith(".docx"):
        doc = DocxDocument(BytesIO(file_bytes))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
        full_text = "\n\n".join(paragraphs)
        if not full_text:
            raise ValueError("The DOCX file contains no extractable text.")
        return [ExtractedPage(text=full_text, page_number=None)]

    if lower_name.endswith((".txt", ".md")):
        text = file_bytes.decode("utf-8", errors="replace").strip()
        if not text:
            raise ValueError("The text file is empty.")
        return [ExtractedPage(text=text, page_number=None)]

    raise ValueError("Unsupported file format. Allowed formats: .pdf, .docx, .txt, .md")