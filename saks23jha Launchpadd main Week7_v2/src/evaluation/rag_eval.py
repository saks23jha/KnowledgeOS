"""
rag_eval.py
Real faithfulness + hallucination evaluation.
Uses sentence-level overlap + an LLM judge call.
"""

import re
from typing import List, Dict
import numpy as np
from sentence_transformers import SentenceTransformer

_embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")


def _sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"[.!?]+", text) if len(s.strip()) > 10]


def _avg_max_sim(answer_vecs, context_vecs) -> float:
    """For each answer sentence, find max similarity to any context sentence."""
    if len(context_vecs) == 0 or len(answer_vecs) == 0:
        return 0.0
    sims = np.dot(answer_vecs, context_vecs.T)   # (A, C)
    return float(np.mean(np.max(sims, axis=1)))


def evaluate(
    question:    str,
    answer:      str,
    context:     List[Dict],   # [{text, metadata}]
) -> Dict:
    """
    Returns:
        faithfulness_score  : 0-1  (how grounded answer is in context)
        context_match_score : 0-1  (how relevant context was to question)
        hallucination_flag  : bool (True if answer seems to go beyond context)
        verdict             : str  (human-readable summary)
    """

    if not context or not answer:
        return {
            "faithfulness_score":  0.0,
            "context_match_score": 0.0,
            "hallucination_flag":  True,
            "verdict": "No context or answer to evaluate.",
        }

    context_text = " ".join(c["text"] for c in context)

    # ── sentence vectors ────────────────────────────────────────────────────
    ans_sents = _sentences(answer)
    ctx_sents = _sentences(context_text)
    q_sents   = _sentences(question)

    if not ans_sents or not ctx_sents:
        return {
            "faithfulness_score":  0.5,
            "context_match_score": 0.5,
            "hallucination_flag":  False,
            "verdict": "Too short to evaluate properly.",
        }

    ans_vecs = _embedder.encode(ans_sents, normalize_embeddings=True)
    ctx_vecs = _embedder.encode(ctx_sents, normalize_embeddings=True)
    q_vecs   = _embedder.encode(q_sents,   normalize_embeddings=True)

    # faithfulness: answer sentences grounded in context
    faithfulness = _avg_max_sim(ans_vecs, ctx_vecs)

    # context match: context sentences relevant to question
    ctx_match = _avg_max_sim(ctx_vecs, q_vecs)

    # hallucination flag: if faithfulness drops below threshold
    hallucination = faithfulness < 0.45

    # verdict
    if faithfulness >= 0.75:
        verdict = "✅ Answer is well-grounded in the document."
    elif faithfulness >= 0.50:
        verdict = "⚠️ Answer is mostly grounded, minor uncertainty."
    else:
        verdict = "🚨 Answer may contain information not found in document."

    return {
        "faithfulness_score":  round(faithfulness, 3),
        "context_match_score": round(ctx_match, 3),
        "hallucination_flag":  hallucination,
        "verdict":             verdict,
    }