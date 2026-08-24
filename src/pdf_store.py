from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pymupdf


def extract_text_from_pdf(pdf_path: str | Path) -> str:
    """Extract all text from a PDF using pymupdf (no OCR needed)."""
    path = Path(pdf_path).expanduser().resolve()
    doc = pymupdf.open(str(path))
    pages = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text()
        if text.strip():
            pages.append(f"--- Page {page_num + 1} ---\n{text.strip()}")
    doc.close()
    return "\n\n".join(pages)


def chunk_text(text: str, chunk_size: int = 2000, overlap: int = 200) -> list[str]:
    """Split text into overlapping chunks for embedding."""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks if chunks else [text]


def load_pdf_text(pdf_path: str | Path) -> dict[str, Any]:
    """Load a PDF and return its text content with metadata."""
    path = Path(pdf_path).expanduser().resolve()
    text = extract_text_from_pdf(path)
    chunks = chunk_text(text)
    return {
        "source_file": path.name,
        "full_text": text,
        "chunks": chunks,
        "num_pages": text.count("--- Page "),
    }
