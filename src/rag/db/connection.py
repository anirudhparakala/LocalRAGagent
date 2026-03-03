"""SQLite connection factory with WAL mode and foreign keys enabled."""

import sqlite3
from pathlib import Path
from typing import Optional


def get_db(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """Create a SQLite connection with WAL mode and foreign keys enabled.

    Args:
        db_path: Path to SQLite database file. If None, creates in-memory DB.

    Returns:
        Configured SQLite connection
    """
    if db_path is None:
        # In-memory database for testing (WAL not supported)
        conn = sqlite3.connect(":memory:")
    else:
        # Persistent database
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path))

        # Enable WAL mode for better concurrency (file-based only)
        conn.execute("PRAGMA journal_mode=WAL")

    # Enable foreign key constraints (works for both)
    conn.execute("PRAGMA foreign_keys=ON")

    # Use Row factory for dict-like access
    conn.row_factory = sqlite3.Row

    return conn
