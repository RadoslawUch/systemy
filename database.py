import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "predictions_history.db"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                input_data TEXT NOT NULL,
                result TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_prediction(input_data: str, result: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO predictions (timestamp, input_data, result) VALUES (?, ?, ?)",
            (timestamp, input_data, result),
        )
        conn.commit()


def get_history(limit: int = 10) -> list[tuple]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT timestamp, input_data, result FROM predictions ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [(r["timestamp"], r["input_data"], r["result"]) for r in rows]