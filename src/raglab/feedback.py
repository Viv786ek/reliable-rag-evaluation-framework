"""Human feedback and review queue, persisted in SQLite or PostgreSQL."""

from dataclasses import dataclass
from contextlib import closing
from datetime import datetime, timezone
import sqlite3
from uuid import uuid4


@dataclass(frozen=True)
class Feedback:
    id: str
    question: str
    answer: str
    rating: int
    notes: str
    created_at: str
    reviewed: bool = False

    @classmethod
    def create(cls, question: str, answer: str, rating: int, notes: str = ""):
        if not 1 <= rating <= 5:
            raise ValueError("Rating must be between 1 and 5")
        return cls(str(uuid4()), question, answer, rating, notes, datetime.now(timezone.utc).isoformat())

    def as_tuple(self):
        return self.id, self.question, self.answer, self.rating, self.notes, self.created_at


class SQLiteFeedback:
    def __init__(self, path: str):
        self.path = path

    def connect(self):
        connection = sqlite3.connect(self.path)
        connection.execute("""CREATE TABLE IF NOT EXISTS feedback (
            id TEXT PRIMARY KEY, question TEXT NOT NULL, answer TEXT NOT NULL,
            rating INTEGER NOT NULL CHECK(rating BETWEEN 1 AND 5), notes TEXT NOT NULL,
            created_at TEXT NOT NULL, reviewed INTEGER NOT NULL DEFAULT 0)""")
        return connection

    def save_feedback(self, record: Feedback) -> None:
        with closing(self.connect()) as connection, connection:
            connection.execute("INSERT INTO feedback(id, question, answer, rating, notes, created_at) VALUES (?, ?, ?, ?, ?, ?)", record.as_tuple())

    def pending_feedback(self, limit: int) -> list[Feedback]:
        with closing(self.connect()) as connection, connection:
            rows = connection.execute("SELECT id, question, answer, rating, notes, created_at, reviewed FROM feedback WHERE reviewed = 0 ORDER BY created_at LIMIT ?", (limit,)).fetchall()
        return [Feedback(*row[:6], bool(row[6])) for row in rows]

    def review_feedback(self, feedback_id: str) -> bool:
        with closing(self.connect()) as connection, connection:
            return connection.execute("UPDATE feedback SET reviewed = 1 WHERE id = ? AND reviewed = 0", (feedback_id,)).rowcount == 1
