import sqlite3
from pathlib import Path
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[1]

DB_PATH = ROOT / "database" / "churn.db"


def get_connection():

    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    return sqlite3.connect(DB_PATH)


def init_db():

    with get_connection() as conn:

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction INTEGER NOT NULL,
                probability REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


def save_prediction(
    prediction: int,
    probability: float,
):

    with get_connection() as conn:

        cursor = conn.execute(
            """
            INSERT INTO predictions (
                prediction,
                probability,
                created_at
            )
            VALUES (?, ?, ?)
            """,
            (
                prediction,
                probability,
                datetime.now(timezone.utc).isoformat(),
            ),
        )

        return cursor.lastrowid


def get_predictions():

    with get_connection() as conn:

        conn.row_factory = sqlite3.Row

        rows = conn.execute(
            """
            SELECT *
            FROM predictions
            ORDER BY id DESC
            LIMIT 100
            """
        ).fetchall()

        return [dict(row) for row in rows]