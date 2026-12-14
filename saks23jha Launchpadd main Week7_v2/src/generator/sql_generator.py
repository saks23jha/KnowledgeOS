"""
sql_generator.py  (upgraded)
Multi-line SQL support, markdown stripping, retry on failure.
"""

import os
import re
from groq import Groq

_client = None

def _get_client():
    global _client
    if _client is None:
        _client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    return _client


def _strip_markdown(text: str) -> str:
    """Remove ```sql ... ``` fences."""
    text = re.sub(r"```(?:sql)?", "", text, flags=re.IGNORECASE)
    text = text.replace("`", "").strip()
    # remove inline comments
    text = re.sub(r"--.*", "", text)
    return text.strip()


def _validate(sql: str) -> bool:
    low = sql.lower().strip()
    if not low.startswith("select"):
        return False
    for bad in ["drop", "delete", "update", "insert", "alter", "create"]:
        if bad in low:
            return False
    return True


def generate_sql(question: str, schema: str, retries: int = 2) -> str:
    client = _get_client()

    prompt = f"""You are an expert SQLite SQL generator.

Database Schema:
{schema}

Rules:
- Generate ONLY a valid SQLite SELECT query
- Multi-line SQL is fine
- Do NOT use markdown code fences
- Do NOT add explanations or comments
- Use exact table and column names from the schema

Question: {question}

SQL:"""

    for attempt in range(retries + 1):
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "You generate valid SQLite SELECT queries only."},
                {"role": "user",   "content": prompt},
            ],
            temperature=0,
            max_tokens=300,
        )

        sql = _strip_markdown(response.choices[0].message.content)

        if _validate(sql):
            return sql

        # on retry, add error context
        prompt += f"\n\nPrevious attempt was invalid: {sql}\nTry again:"

    raise ValueError(f"Could not generate valid SQL after {retries+1} attempts.")