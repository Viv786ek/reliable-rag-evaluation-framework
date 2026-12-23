import os
import unittest
from uuid import uuid4

from raglab.domain import Document
from raglab.embeddings import HashEmbedder
from raglab.feedback import Feedback
from raglab.postgres import PostgresStore, vector_literal


class VectorTests(unittest.TestCase):
    def test_dimension_validation(self):
        with self.assertRaises(ValueError):
            vector_literal([1.0])


@unittest.skipUnless(os.getenv("RAGLAB_TEST_DATABASE_URL"), "PostgreSQL integration database not configured")
class PostgresIntegrationTests(unittest.TestCase):
    def test_search_and_feedback(self):
        embedder = HashEmbedder()
        store = PostgresStore(os.environ["RAGLAB_TEST_DATABASE_URL"], embedder, "hash-blake2b-384-v1")
        store.initialize()
        key = "test-" + str(uuid4())
        record = Feedback.create("Integration question", "Answer", 5)
        try:
            store.upsert([Document(key, "Unique lantern policy", "Lantern allowances are 42 units.")])
            self.assertIn(key, [hit.document.id for hit in store.lexical("lantern", 20)])
            self.assertIn(key, [hit.document.id for hit in store.dense(embedder.encode("Unique lantern policy Lantern allowances are 42 units."), 20)])
            store.save_feedback(record)
            self.assertIn(record.id, [item.id for item in store.pending_feedback(200)])
            self.assertTrue(store.review_feedback(record.id))
        finally:
            with store.connect() as connection:
                connection.execute("DELETE FROM raglab_documents WHERE id = %s", (key,))
                connection.execute("DELETE FROM raglab_feedback WHERE id = %s", (record.id,))
