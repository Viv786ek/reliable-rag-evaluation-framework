import unittest

from raglab.answer_metrics import answer_relevance, groundedness
from raglab.domain import Document, Hit
from raglab.generation import extract_answer
from raglab.retrieval_metrics import retrieval_metrics


class MetricTests(unittest.TestCase):
    def test_ranked_metrics(self):
        scores = retrieval_metrics(["b", "a", "c"], {"a": 3, "c": 1}, 2)
        self.assertEqual(scores["recall"], 0.5)
        self.assertEqual(scores["precision"], 0.5)
        self.assertEqual(scores["mrr"], 0.5)
        self.assertGreater(scores["ndcg"], 0)
        self.assertEqual(retrieval_metrics([], {}, 3)["ndcg"], 0)
        with self.assertRaises(ValueError):
            retrieval_metrics(["a", "a"], {"a": 1}, 2)

    def test_groundedness_marks_unsupported_claims(self):
        doc = Document("a", "Policy", "Flights need approval. Hotels cost 100 USD.")
        result = groundedness("Flights need approval. Hotels cost 200 USD.", [doc])
        self.assertEqual(result["groundedness"], 0.5)
        self.assertEqual(result["unsupported_rate"], 0.5)
        self.assertEqual(result["hallucination_proxy"], 0.5)
        self.assertIsNone(groundedness("", [doc])["groundedness"])

    def test_answer_proxies(self):
        doc = Document("a", "Policy", "Flights need approval. Hotels cost 100 USD.")
        answer = extract_answer("Do flights need approval?", [Hit(doc, 1)])
        self.assertEqual(answer.citations, ["a"])
        self.assertEqual(groundedness(answer.text, [doc])["groundedness"], 1)
        self.assertEqual(answer_relevance("annual leave", "annual leave"), 1)
        self.assertEqual(answer_relevance("", "annual leave"), 0)
