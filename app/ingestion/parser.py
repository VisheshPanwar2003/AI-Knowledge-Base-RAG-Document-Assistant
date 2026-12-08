import io
from pypdf import PdfReader
from docx import Document as DocxDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", ". ", " ", ""],
)

def extract_text(file_bytes: bytes, filename: str) -> str:
    ext = filename.lower().split(".")[-1]

    if ext == "pdf":
        reader = PdfReader(io.BytesIO(file_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages).strip()

    elif ext == "docx":
        doc = DocxDocument(io.BytesIO(file_bytes))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n\n".join(paragraphs).strip()

    elif ext == "txt":
        return file_bytes.decode("utf-8", errors="ignore").strip()

    else:
        raise ValueError(f"Unsupported file format: .{ext}")

def chunk_document(text: str, kb_id: str, doc_id: str, filename: str) -> list[dict]:
    raw_chunks = text_splitter.split_text(text)
    chunks = []
    for idx, content in enumerate(raw_chunks):
        chunks.append({
            "id": f"{doc_id}_chunk_{idx}",
            "text": content,
            "metadata": {
                "kb_id": kb_id,
                "doc_id": doc_id,
                "filename": filename,
                "chunk_index": idx,
            },
        })
    return chunks