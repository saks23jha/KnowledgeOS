"""
live_ingest.py
Runs on-the-fly when a user uploads a PDF.
Returns a FAISS index + chunk list held in memory (no disk writes needed).
"""

import re
import io
from typing import List, Dict, Tuple

import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# ── model (loaded once at import time) ──────────────────────────────────────
_embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")

CHUNK_SIZE = 450   # tokens (approx chars / 4)
OVERLAP    = 80


# ── helpers ─────────────────────────────────────────────────────────────────

def _clean(text: str) -> str:
    text = re.sub(r"\.{3,}", " ", text)
    text = re.sub(r"##\w+",  " ", text)
    text = re.sub(r"\s+",    " ", text)
    return text.strip()


def _chunk(text: str) -> List[str]:
    """Simple word-token approximate chunking (no heavy tokenizer needed live)."""
    words  = text.split()
    chunks = []
    start  = 0
    while start < len(words):
        end = start + CHUNK_SIZE
        chunks.append(" ".join(words[start:end]))
        start = end - OVERLAP
    return [c for c in chunks if len(c.strip()) > 40]


# ── main public function ─────────────────────────────────────────────────────

def ingest_pdf(
    file_bytes: bytes,
    filename: str = "uploaded.pdf",
    progress_callback=None,
) -> Tuple[faiss.IndexFlatIP, List[Dict]]:
    """
    Ingests a PDF from raw bytes.

    Returns
    -------
    index  : faiss.IndexFlatIP  – ready for similarity search
    chunks : list of dicts      – [{text, metadata: {source, page, chunk_id}}]
    """

    reader = PdfReader(io.BytesIO(file_bytes))
    total_pages = len(reader.pages)

    all_chunks: List[Dict] = []
    chunk_id = 0

    for page_no, page in enumerate(reader.pages, start=1):
        if progress_callback:
            progress_callback(
                int((page_no / total_pages) * 50),   # first 50 % = reading
                f"Reading page {page_no} / {total_pages}…"
            )

        raw = page.extract_text()
        if not raw:
            continue

        for chunk_text in _chunk(_clean(raw)):
            all_chunks.append({
                "text": chunk_text,
                "metadata": {
                    "source":   filename,
                    "page":     page_no,
                    "chunk_id": chunk_id,
                },
            })
            chunk_id += 1

    if not all_chunks:
        raise ValueError("No readable text found in the uploaded PDF.")

    # ── embed ──────────────────────────────────────────────────────────────
    texts = [c["text"] for c in all_chunks]

    if progress_callback:
        progress_callback(55, f"Embedding {len(texts)} chunks…")

    vectors = _embedder.encode(
        texts,
        normalize_embeddings=True,
        batch_size=64,
        show_progress_bar=False,
    ).astype("float32")

    if progress_callback:
        progress_callback(90, "Building search index…")

    # ── FAISS ──────────────────────────────────────────────────────────────
    dim   = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    if progress_callback:
        progress_callback(100, f"Ready! Indexed {len(all_chunks)} chunks.")

    return index, all_chunks