# src/pdf_utils.py
from __future__ import annotations
import io, re
from dataclasses import dataclass
from typing import List
from pypdf import PdfReader

@dataclass
class DocumentText:
    text: str
    num_pages: int

def read_pdf(file_bytes: bytes) -> DocumentText:
    buffer = io.BytesIO(file_bytes)
    reader = PdfReader(buffer)
    pages_text = [(p.extract_text() or "") for p in reader.pages]
    text = "\n\n".join(pages_text).strip()
    return DocumentText(text=text, num_pages=len(reader.pages))

def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    if not text:
        return []
    cleaned = re.sub(r"[ \t]+", " ", text)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    chunks: List[str] = []
    start = 0
    n = len(cleaned)
    while start < n:
        end = min(start + chunk_size, n)
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == n:
            break
        start = max(0, end - overlap)
    return chunks