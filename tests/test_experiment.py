import unittest
from unittest.mock import patch

from raglab.config import build_runtime
from raglab.experiment import run_experiment


class ExperimentTests(unittest.TestCase):
    def test_offline_run_is_repeatable(self):
        with patch.dict("os.environ", {"RAGLAB_BACKEND": "memory", "RAGLAB_EMBEDDING": "hash", "RAGLAB_RERANKER": "overlap"}):
            first = run_experiment(build_runtime(), 3, 10, "overlap")
            second = run_experiment(build_runtime(), 3, 10, "overlap")
        self.assertEqual(first, second)
        self.assertEqual(first["metadata"]["case_count"], 20)
        self.assertEqual(set(first["variants"]), {"lexical", "dense", "hybrid", "hybrid+overlap"})
