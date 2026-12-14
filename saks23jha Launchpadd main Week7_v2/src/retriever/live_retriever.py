"""
live_retriever.py
Hybrid retrieval (semantic + BM25) on an in-memory FAISS index.
No disk reads — works entirely with objects returned by live_ingest.
"""

from typing import List, Dict, Optional
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

_embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")


# ── BM25 builder ─────────────────────────────────────────────────────────────

def build_bm25(chunks: List[Dict]) -> BM25Okapi:
    tokenized = [c["text"].lower().split() for c in chunks]
    return BM25Okapi(tokenized)


# ── individual retrievers ────────────────────────────────────────────────────

def _semantic(
    query: str,
    index: faiss.IndexFlatIP,
    chunks: List[Dict],
    top_k: int,
) -> List[Dict]:
    qvec = _embedder.encode(
        [query], normalize_embeddings=True
    ).astype("float32")
    dists, idxs = index.search(qvec, top_k)
    results = []
    for idx, score in zip(idxs[0], dists[0]):
        if idx == -1:
            continue
        results.append({
            "chunk_id": int(idx),
            "score":    float(score),
            "source":   "semantic",
        })
    return results


def _keyword(
    query: str,
    bm25: BM25Okapi,
    top_k: int,
) -> List[Dict]:
    scores  = bm25.get_scores(query.lower().split())
    top_idx = np.argsort(scores)[::-1][:top_k]
    # normalise BM25 scores to 0-1
    max_s   = scores[top_idx[0]] if scores[top_idx[0]] > 0 else 1.0
    return [
        {
            "chunk_id": int(i),
            "score":    float(scores[i] / max_s),
            "source":   "keyword",
        }
        for i in top_idx
        if scores[i] > 0
    ]


# ── fusion + MMR ─────────────────────────────────────────────────────────────

def _fuse(semantic: List[Dict], keyword: List[Dict]) -> List[Dict]:
    """Reciprocal Rank Fusion."""
    scores: Dict[int, float] = {}
    for rank, r in enumerate(semantic, 1):
        scores[r["chunk_id"]] = scores.get(r["chunk_id"], 0) + 1 / (60 + rank)
    for rank, r in enumerate(keyword, 1):
        scores[r["chunk_id"]] = scores.get(r["chunk_id"], 0) + 1 / (60 + rank)
    return [
        {"chunk_id": cid, "score": s}
        for cid, s in sorted(scores.items(), key=lambda x: -x[1])
    ]


def _mmr(
    query: str,
    candidates: List[Dict],
    chunks: List[Dict],
    k: int,
    lambda_: float = 0.7,
) -> List[Dict]:
    if not candidates:
        return []

    cids  = [c["chunk_id"] for c in candidates]
    texts = [chunks[i]["text"] for i in cids]

    vecs  = _embedder.encode(texts, normalize_embeddings=True)
    qvec  = _embedder.encode([query], normalize_embeddings=True)[0]

    selected_idx: List[int] = []
    remaining    = list(range(len(cids)))

    while len(selected_idx) < k and remaining:
        best_i, best_s = None, -1e9
        for i in remaining:
            rel  = float(np.dot(qvec, vecs[i]))
            div  = (
                max(float(np.dot(vecs[i], vecs[j])) for j in selected_idx)
                if selected_idx else 0.0
            )
            score = lambda_ * rel - (1 - lambda_) * div
            if score > best_s:
                best_i, best_s = i, score
        selected_idx.append(best_i)
        remaining.remove(best_i)

    return [
        {
            "chunk_id": cids[i],
            "text":     chunks[cids[i]]["text"],
            "metadata": chunks[cids[i]]["metadata"],
        }
        for i in selected_idx
    ]


# ── public entry point ───────────────────────────────────────────────────────

def retrieve(
    query:  str,
    index:  faiss.IndexFlatIP,
    chunks: List[Dict],
    bm25:   BM25Okapi,
    top_k:  int = 5,
) -> List[Dict]:
    """
    Full hybrid pipeline: semantic + BM25 → RRF fusion → MMR reranking.

    Returns list of {chunk_id, text, metadata} dicts.
    """
    sem  = _semantic(query, index, chunks, top_k * 2)
    kw   = _keyword(query, bm25, top_k * 2)
    fused = _fuse(sem, kw)
    return _mmr(query, fused[: top_k * 3], chunks, k=top_k)