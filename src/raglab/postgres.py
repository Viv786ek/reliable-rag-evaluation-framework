"""PostgreSQL and pgvector storage using parameterized queries."""

from importlib.resources import files

from .domain import Document, Hit
from .embeddings import DIMENSION, Embedder
from .tokens import tokenize


def vector_literal(vector: list[float]) -> str:
    if len(vector) != DIMENSION:
        raise ValueError(f"Expected {DIMENSION} vector dimensions")
    return "[" + ",".join(str(float(value)) for value in vector) + "]"


class PostgresStore:
    def __init__(self, dsn: str, embedder: Embedder, embedding_id: str):
        self.dsn = dsn
        self.embedder = embedder
        self.embedding_id = embedding_id

    def connect(self):
        import psycopg

        return psycopg.connect(self.dsn)

    def initialize(self) -> None:
        with self.connect() as connection:
            connection.execute(files("raglab").joinpath("schema.sql").read_text(encoding="utf-8"))
            connection.execute("INSERT INTO raglab_settings(singleton, embedding_id) VALUES (true, %s) ON CONFLICT DO NOTHING", (self.embedding_id,))
            self._verify(connection)

    def _verify(self, connection) -> None:
        row = connection.execute("SELECT embedding_id FROM raglab_settings WHERE singleton = true").fetchone()
        if not row or row[0] != self.embedding_id:
            raise ValueError("Database embedding configuration differs. Use a separate database for each embedding model.")

    def upsert(self, documents: list[Document]) -> None:
        rows = [(doc.id, doc.title, doc.text, vector_literal(self.embedder.encode(doc.title + " " + doc.text))) for doc in documents]
        with self.connect() as connection:
            self._verify(connection)
            with connection.cursor() as cursor:
                cursor.executemany("""INSERT INTO raglab_documents(id, title, body, embedding) VALUES (%s, %s, %s, %s::vector)
                    ON CONFLICT(id) DO UPDATE SET title=excluded.title, body=excluded.body, embedding=excluded.embedding""", rows)

    def lexical(self, query: str, limit: int) -> list[Hit]:
        terms = tokenize(query)
        if not terms:
            return []
        with self.connect() as connection:
            self._verify(connection)
            rows = connection.execute("""WITH q AS (SELECT websearch_to_tsquery('english', %s) AS query)
                SELECT id, title, body, ts_rank_cd(search_text, q.query) AS score
                FROM raglab_documents, q WHERE search_text @@ q.query
                ORDER BY score DESC, id LIMIT %s""", (" OR ".join(terms), limit)).fetchall()
        return [Hit(Document(*row[:3]), float(row[3])) for row in rows]

    def dense(self, vector: list[float], limit: int) -> list[Hit]:
        if not any(vector):
            return []
        value = vector_literal(vector)
        with self.connect() as connection:
            self._verify(connection)
            rows = connection.execute("""SELECT id, title, body, 1 - (embedding <=> %s::vector) AS score
                FROM raglab_documents ORDER BY embedding <=> %s::vector, id LIMIT %s""", (value, value, limit)).fetchall()
        return [Hit(Document(*row[:3]), float(row[3])) for row in rows]

    def save_feedback(self, record) -> None:
        with self.connect() as connection:
            connection.execute("INSERT INTO raglab_feedback(id, question, answer, rating, notes, created_at) VALUES (%s, %s, %s, %s, %s, %s)", record.as_tuple())

    def pending_feedback(self, limit: int):
        from .feedback import Feedback

        with self.connect() as connection:
            rows = connection.execute("SELECT id, question, answer, rating, notes, created_at, reviewed FROM raglab_feedback WHERE NOT reviewed ORDER BY created_at LIMIT %s", (limit,)).fetchall()
        return [Feedback(str(row[0]), row[1], row[2], row[3], row[4], row[5].isoformat(), row[6]) for row in rows]

    def review_feedback(self, feedback_id: str) -> bool:
        with self.connect() as connection:
            return connection.execute("UPDATE raglab_feedback SET reviewed = true WHERE id = %s AND NOT reviewed", (feedback_id,)).rowcount == 1
