import unittest

from raglab.data import load_dataset
from raglab.domain import Document, Hit
from raglab.embeddings import HashEmbedder, cosine
from raglab.fusion import reciprocal_rank_fusion
from raglab.lexical import bm25
from raglab.rerank import CrossEncoderReranker, OverlapReranker
from raglab.retrieval import MemoryStore, Retriever


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.docs = [Document("a", "Travel", "Book flights in advance."),
                     Document("b", "Leave", "Request annual leave.")]
        self.embedder = HashEmbedder()
        self.retriever = Retriever(MemoryStore(self.embedder, self.docs), self.embedder)

    def test_dataset_is_valid(self):
        docs, cases = load_dataset()
        self.assertGreaterEqual(len(docs), 20)
        self.assertGreaterEqual(len(cases), 20)

    def test_hash_is_stable_and_normalized(self):
        vector = self.embedder.encode("annual leave")
        self.assertEqual(vector, self.embedder.encode("annual leave"))
        self.assertAlmostEqual(cosine(vector, vector), 1)
        self.assertEqual(cosine(vector, self.embedder.encode("")), 0)

    def test_lexical_and_hybrid_find_matching_document(self):
        self.assertEqual(bm25("flights", self.docs)[0].document.id, "a")
        for mode in ("lexical", "dense", "hybrid"):
            self.assertEqual(self.retriever.search("flights", mode, 1, 2)[0].document.id, "a")

    def test_fusion_deduplicates(self):
        a, b = self.docs
        ranking = reciprocal_rank_fusion([[Hit(a, 1), Hit(b, 0)], [Hit(b, 1), Hit(a, 0)]])
        self.assertEqual([hit.document.id for hit in ranking], ["a", "b"])
        self.assertEqual(len(reciprocal_rank_fusion([[Hit(a, 1), Hit(a, 1)]])), 1)

    def test_rerankers_handle_empty_and_order(self):
        hits = [Hit(doc, 0) for doc in self.docs]
        self.assertEqual(OverlapReranker().rerank("annual leave", hits)[0].document.id, "b")
        cross = CrossEncoderReranker.__new__(CrossEncoderReranker)
        cross.model = type("Model", (), {"predict": lambda self, pairs: [0.1, 0.9]})()
        self.assertEqual(cross.rerank("leave", hits)[0].document.id, "b")
        self.assertEqual(cross.rerank("leave", []), [])

    def test_upsert_and_invalid_limits(self):
        self.retriever.store.upsert([Document("a", "Updated", "New policy.")])
        self.assertEqual(self.retriever.search("New policy", "lexical", 1, 2)[0].document.title, "Updated")
        with self.assertRaises(ValueError):
            self.retriever.search("policy", k=3, candidates=2)
