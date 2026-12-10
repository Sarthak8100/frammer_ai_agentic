"""SQLite warehouse access: build from CSVs, describe schema, run read-only SQL."""
from __future__ import annotations

import logging
import re
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

import pandas as pd

from .config import FK_MAP, PK_MAP, TABLE_DESCRIPTIONS

logger = logging.getLogger(__name__)
_BUILD_LOCK = threading.Lock()


def ensure_database(db_path: Path, data_dir: Path) -> None:
    """Create the SQLite warehouse from ``data/*.csv`` if it does not exist yet."""
    with _BUILD_LOCK:
        if db_path.exists():
            try:
                with closing(sqlite3.connect(db_path)) as conn:
                    count = conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table'").fetchone()[0]
                if count > 0:
                    return
            except sqlite3.Error:
                logger.warning("Existing database at %s is unreadable; rebuilding", db_path)

        db_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = db_path.with_suffix(db_path.suffix + ".building")
        tmp_path.unlink(missing_ok=True)
        conn = sqlite3.connect(tmp_path)
        try:
            for table in TABLE_DESCRIPTIONS:
                csv_path = data_dir / f"{table}.csv"
                if not csv_path.exists():
                    logger.warning("Missing CSV for table %s at %s", table, csv_path)
                    continue
                df = pd.read_csv(csv_path)
                if table == "fact_input_video_operations":
                    df["User_ID"] = df["User_ID"].astype(str)
                    df["Channel_ID"] = df["Channel_ID"].astype(str)
                df.to_sql(table, conn, if_exists="replace", index=False)
            conn.commit()
        finally:
            conn.close()
        # Atomic swap so concurrent readers never see a half-built database.
        tmp_path.replace(db_path)
        logger.info("Built SQLite warehouse at %s", db_path)


def connect_readonly(db_path: Path) -> sqlite3.Connection:
    """Open the warehouse read-only: generated SQL can never modify data."""
    return sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)


def table_columns(db_path: Path) -> dict[str, list[str]]:
    with closing(connect_readonly(db_path)) as conn:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        return {t: [c[1] for c in conn.execute(f"PRAGMA table_info({t})")] for t in tables}


def build_schema_ddl(db_path: Path, selected_tables: list[str] | None = None) -> str:
    """Render CREATE TABLE statements (with PK/FK hints) for the selected tables."""
    with closing(connect_readonly(db_path)) as conn:
        all_tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        tables = [t for t in selected_tables if t in all_tables] if selected_tables else all_tables
        lines: list[str] = []
        for table in tables:
            lines.append(f"-- {TABLE_DESCRIPTIONS.get(table, 'Core Fact Table.')}")
            cols = conn.execute(f"PRAGMA table_info({table})").fetchall()
            pk_col = PK_MAP.get(table)
            col_names = {c[1] for c in cols}
            col_defs = [f"    {c[1]} {c[2] or 'VARCHAR'}{' PRIMARY KEY' if c[1] == pk_col else ''}" for c in cols]
            fk_defs = [
                f"    FOREIGN KEY ({fk_col}) REFERENCES {ref_table}({ref_col})"
                for fk_col, (ref_table, ref_col) in FK_MAP.get(table, {}).items()
                if fk_col in col_names and ref_table in tables
            ]
            lines.append(f"CREATE TABLE {table} (")
            lines.append(",\n".join(col_defs + fk_defs))
            lines.append(");\n")
    return "\n".join(lines)


_COMMENT_RE = re.compile(r"(--[^\n]*)|(/\*.*?\*/)", re.DOTALL)


def read_only_violation(sql: str) -> str | None:
    """Return a reason if ``sql`` is not a single SELECT/WITH statement, else None."""
    stripped = _COMMENT_RE.sub(" ", sql or "").strip().rstrip(";").strip()
    if not stripped:
        return "The SQL statement is empty."
    if ";" in stripped:
        return "Only a single SQL statement is allowed."
    first_word = stripped.split(None, 1)[0].upper()
    if first_word not in {"SELECT", "WITH"}:
        return f"Only read-only SELECT queries are allowed (got {first_word})."
    return None


def run_query(db_path: Path, sql: str) -> pd.DataFrame:
    violation = read_only_violation(sql)
    if violation:
        raise ValueError(violation)
    with closing(connect_readonly(db_path)) as conn:
        return pd.read_sql_query(sql, conn)
