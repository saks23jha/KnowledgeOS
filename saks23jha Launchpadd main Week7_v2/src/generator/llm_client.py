"""
llm_client.py
Groq-based answer generator.
Handles: text RAG answers, image answers, SQL summarization.
"""

import os
from typing import List, Dict, Optional
from groq import Groq

_client: Optional[Groq] = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise ValueError("GROQ_API_KEY not set.")
        _client = Groq(api_key=key)
    return _client


# ── TEXT RAG ─────────────────────────────────────────────────────────────────

def generate_rag_answer(
    question:   str,
    context:    List[Dict],   # [{text, metadata}]
    memory:     List[Dict],   # [{role, content}]
) -> Dict:
    """
    Returns {answer, used_context, confidence}.
    """
    client = _get_client()

    if not context:
        return {
            "answer":       "I couldn't find relevant information in your document to answer this question.",
            "used_context": [],
            "confidence":   0.0,
        }

    # build context block
    ctx_block = "\n\n".join(
        f"[Source: {c['metadata']['source']}, Page {c['metadata']['page']}]\n{c['text']}"
        for c in context
    )

    # build memory block (last 5 turns)
    history = []
    for m in memory[-10:]:   # 5 turns = 10 messages
        history.append({"role": m["role"], "content": m["content"]})

    system_prompt = """You are an intelligent document assistant.
Answer ONLY from the provided document context.
If the answer is not in the context, say: "This information is not available in the uploaded document."
Be concise, accurate, and cite the page number when possible.
Never make up information."""

    user_prompt = f"""Document Context:
{ctx_block}

Question: {question}

Answer:"""

    messages = [{"role": "system", "content": system_prompt}]
    messages += history
    messages.append({"role": "user", "content": user_prompt})

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        temperature=0.1,
        max_tokens=600,
    )

    answer = response.choices[0].message.content.strip()

    # simple confidence: avg of top retrieval scores (not returned here,
    # so we use answer length as a proxy — real scoring in rag_eval.py)
    confidence = min(1.0, len(answer) / 400)

    return {
        "answer":       answer,
        "used_context": context,
        "confidence":   round(confidence, 2),
    }


# ── IMAGE RAG ────────────────────────────────────────────────────────────────

def generate_image_answer(
    query:   str,
    caption: str,
    ocr:     str,
) -> str:
    client = _get_client()

    prompt = f"""You are an image analysis assistant.
Based on the following image information, answer the user's question.

Image Caption: {caption}
OCR Text from image: {ocr if ocr else "None"}

Question: {query}

Answer concisely based only on the image information above:"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=300,
    )
    return response.choices[0].message.content.strip()


# ── SQL SUMMARIZER ───────────────────────────────────────────────────────────

def summarize_sql_result(
    question: str,
    sql:      str,
    columns:  List[str],
    rows:     List,
) -> str:
    client = _get_client()

    # format table for LLM
    if not rows:
        return "The query returned no results."

    header   = " | ".join(columns)
    divider  = "-" * len(header)
    row_strs = "\n".join(" | ".join(str(v) for v in row) for row in rows[:20])
    table    = f"{header}\n{divider}\n{row_strs}"

    prompt = f"""You are a data analyst. Summarize the following SQL query result in plain English.
Be concise (2-3 sentences max). Highlight key numbers and trends.

Original question: {question}
SQL used: {sql}

Result table:
{table}

Summary:"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=200,
    )
    return response.choices[0].message.content.strip()