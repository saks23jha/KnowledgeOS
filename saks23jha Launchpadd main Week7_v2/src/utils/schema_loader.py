"""
schema_loader.py  (upgraded)
Returns schema with column types + 2 sample rows per table.
Better SQL generation from LLM.
"""

import sqlite3
import pandas as pd
import io
from pathlib import Path
from typing import Optional


def load_schema(db_path: str) -> str:
    """Load schema from a SQLite DB file path."""
    conn = sqlite3.connect(db_path)
    schema_parts = []

    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [row[0] for row in cursor.fetchall()]

    for table in tables:
        # columns + types
        cursor.execute(f"PRAGMA table_info({table})")
        cols = cursor.fetchall()
        col_defs = ", ".join(f"{c[1]} ({c[2]})" for c in cols)

        # foreign keys
        cursor.execute(f"PRAGMA foreign_key_list({table})")
        fks = cursor.fetchall()
        fk_str = ""
        if fks:
            fk_str = " | FK: " + ", ".join(
                f"{f[3]} → {f[2]}.{f[4]}" for f in fks
            )

        # sample rows
        cursor.execute(f"SELECT * FROM {table} LIMIT 2")
        sample_rows = cursor.fetchall()
        col_names   = [c[1] for c in cols]

        sample_str = ""
        if sample_rows:
            header   = " | ".join(col_names)
            rows_str = "\n  ".join(
                " | ".join(str(v) for v in row) for row in sample_rows
            )
            sample_str = f"\n  Sample rows:\n  {header}\n  {rows_str}"

        schema_parts.append(
            f"Table: {table}\n  Columns: {col_defs}{fk_str}{sample_str}"
        )

    conn.close()
    return "\n\n".join(schema_parts)


def csv_to_sqlite(csv_bytes: bytes, filename: str, db_path: str) -> str:
    """
    Load a CSV file into a SQLite DB.
    Returns the table name created.
    """
    table_name = Path(filename).stem.replace(" ", "_").replace("-", "_").lower()
    df         = pd.read_csv(io.BytesIO(csv_bytes))

    conn = sqlite3.connect(db_path)
    df.to_sql(table_name, conn, if_exists="replace", index=False)
    conn.close()

    return table_name