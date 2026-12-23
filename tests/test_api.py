import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from raglab.api import create_app
from raglab.config import Runtime
from raglab.embeddings import HashEmbedder
from raglab.feedback import SQLiteFeedback
from raglab.domain import Document
from raglab.retrieval import MemoryStore, Retriever


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        embedder = HashEmbedder()
        store = MemoryStore(embedder, [Document("a", "Travel", "Flights need approval.")])
        runtime = Runtime(Retriever(store, embedder), SQLiteFeedback(str(Path(self.temp.name) / "feedback.sqlite3")), "memory", "overlap")
        self.client = TestClient(create_app(runtime))

    def tearDown(self):
        self.client.close()
        self.temp.cleanup()

    def test_search_answer_and_evaluation(self):
        request = {"query": "Do flights need approval?", "k": 1, "candidates": 2, "rerank": True}
        self.assertEqual(self.client.get("/health").status_code, 200)
        self.assertEqual(self.client.post("/search", json=request).json()["hits"][0]["document"]["id"], "a")
        answer = self.client.post("/answer", json=request).json()
        self.assertEqual(answer["citations"], ["a"])
        self.assertEqual(answer["evaluation"]["groundedness"], 1)
        response = self.client.post("/evaluate", json={"answer": "Flights need approval.", "contexts": [{"id": "a", "title": "Travel", "text": "Flights need approval."}], "ranked_ids": ["a"], "relevance": {"a": 3}, "k": 1})
        self.assertEqual(response.json()["retrieval"]["ndcg"], 1)

    def test_feedback_review_and_validation(self):
        response = self.client.post("/feedback", json={"question": "Why?", "answer": "Because.", "rating": 4})
        self.assertEqual(response.status_code, 201)
        feedback_id = response.json()["id"]
        self.assertEqual(len(self.client.get("/feedback").json()), 1)
        self.assertEqual(self.client.patch(f"/feedback/{feedback_id}/review").status_code, 200)
        self.assertEqual(self.client.get("/feedback").json(), [])
        self.assertEqual(self.client.patch(f"/feedback/{feedback_id}/review").status_code, 404)
        self.assertEqual(self.client.post("/feedback", json={"question": "Q", "answer": "A", "rating": 6}).status_code, 422)
        self.assertEqual(self.client.post("/search", json={"query": "Q", "k": 5, "candidates": 2}).status_code, 422)

    def test_document_upsert(self):
        response = self.client.post("/documents", json=[{"id": "b", "title": "Leave", "text": "Annual leave is paid."}])
        self.assertEqual(response.json()["upserted"], 1)
        result = self.client.post("/search", json={"query": "Annual leave", "mode": "lexical", "k": 1}).json()
        self.assertEqual(result["hits"][0]["document"]["id"], "b")
