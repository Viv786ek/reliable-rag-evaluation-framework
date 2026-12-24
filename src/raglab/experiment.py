"""Run a reproducible retrieval and extractive-answer evaluation."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from statistics import mean

from . import __version__
from .answer_metrics import answer_relevance, groundedness
from .config import Runtime, build_runtime
from .data import data_dir, load_dataset
from .domain import Case
from .generation import extract_answer
from .retrieval_metrics import retrieval_metrics


def evaluate_case(runtime: Runtime, case: Case, mode: str, k: int, candidates: int, reranker=None) -> dict:
    hits = runtime.retriever.search(case.question, mode, k, candidates, reranker)
    ids = [hit.document.id for hit in hits]
    answer = extract_answer(case.question, hits)
    support = groundedness(answer.text, [hit.document for hit in hits])
    metrics = retrieval_metrics(ids, case.relevance, k)
    metrics.update({
        "answer_relevance_f1": answer_relevance(answer.text, case.reference),
        "groundedness": support["groundedness"],
        "unsupported_rate": support["unsupported_rate"],
        "hallucination_proxy": support["hallucination_proxy"],
        "answer_coverage": float(bool(answer.text)),
    })
    return {"case_id": case.id, "ranked_ids": ids, "answer": answer.text, "metrics": metrics}


def run_experiment(runtime: Runtime, k: int, candidates: int, reranker_name: str) -> dict:
    if not 1 <= k <= candidates:
        raise ValueError("Require 1 <= k <= candidates")
    _, cases = load_dataset()
    runtime.reranker_name = reranker_name if reranker_name != "none" else "overlap"
    variants = [("lexical", "lexical", None), ("dense", "dense", None), ("hybrid", "hybrid", None)]
    if reranker_name != "none":
        variants.append((f"hybrid+{reranker_name}", "hybrid", runtime.reranker))
    results = {}
    for name, mode, reranker in variants:
        rows = [evaluate_case(runtime, case, mode, k, candidates, reranker) for case in cases]
        keys = rows[0]["metrics"] if rows else []
        averages = {}
        for key in keys:
            values = [row["metrics"][key] for row in rows if row["metrics"][key] is not None]
            averages[key] = mean(values) if values else None
        results[name] = {"mean": averages, "cases": rows}
    digest = sha256()
    for filename in ("documents.json", "cases.json"):
        data = json.loads((data_dir() / filename).read_text(encoding="utf-8"))
        digest.update(json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    return {
        "metadata": {
            "framework_version": __version__, "python": platform.python_version(),
            "dataset_sha256": digest.hexdigest(), "case_count": len(cases),
            "backend": runtime.backend, "embedding": os.getenv("RAGLAB_EMBEDDING", "hash"),
            "embedding_model": os.getenv("RAGLAB_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2") if os.getenv("RAGLAB_EMBEDDING") == "sentence" else None,
            "embedding_revision": os.getenv("RAGLAB_EMBED_REVISION") if os.getenv("RAGLAB_EMBEDDING") == "sentence" else None,
            "cross_model": os.getenv("RAGLAB_CROSS_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2") if reranker_name == "cross" else None,
            "cross_revision": os.getenv("RAGLAB_CROSS_REVISION") if reranker_name == "cross" else None,
            "model_libraries": {name: version(name) for name in ("sentence-transformers", "transformers", "torch")}
                if reranker_name == "cross" or os.getenv("RAGLAB_EMBEDDING") == "sentence" else None,
            "k": k, "candidates": candidates, "reranker": reranker_name,
        },
        "variants": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--candidates", type=int, default=10)
    parser.add_argument("--reranker", choices=["none", "overlap", "cross"], default="overlap")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_experiment(build_runtime(), args.k, args.candidates, args.reranker)
    output = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
        print(f"Wrote {args.output}")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
