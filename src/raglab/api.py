"""Local research API for retrieval, evaluation, and human review."""

from dataclasses import asdict
from uuid import UUID

from fastapi import FastAPI, HTTPException, Query

from .answer_metrics import answer_relevance, groundedness
from .api_models import DocumentInput, EvaluationRequest, FeedbackRequest, SearchRequest
from .config import Runtime, build_runtime
from .domain import Document
from .feedback import Feedback
from .generation import extract_answer
from .retrieval_metrics import retrieval_metrics


def create_app(runtime: Runtime | None = None) -> FastAPI:
    runtime = runtime or build_runtime()
    app = FastAPI(title="Reliable RAG Evaluation Framework", version="0.1.0")

    def search(request: SearchRequest):
        if request.candidates < request.k:
            raise HTTPException(422, "candidates must be at least k")
        return runtime.retriever.search(request.query, request.mode, request.k, request.candidates,
                                        runtime.reranker if request.rerank else None)

    @app.get("/health")
    def health():
        return {"status": "ok", "backend": runtime.backend}

    @app.post("/documents")
    def upsert_documents(documents: list[DocumentInput]):
        if not documents or len(documents) > 1000:
            raise HTTPException(422, "Provide between 1 and 1000 documents")
        runtime.retriever.store.upsert([Document(**doc.model_dump()) for doc in documents])
        return {"upserted": len(documents)}

    @app.post("/search")
    def search_endpoint(request: SearchRequest):
        return {"hits": [asdict(hit) for hit in search(request)]}

    @app.post("/answer")
    def answer_endpoint(request: SearchRequest):
        hits = search(request)
        answer = extract_answer(request.query, hits)
        return {"answer": answer.text, "citations": answer.citations,
                "evaluation": groundedness(answer.text, [hit.document for hit in hits]),
                "hits": [asdict(hit) for hit in hits]}

    @app.post("/evaluate")
    def evaluate(request: EvaluationRequest):
        result = groundedness(request.answer, [Document(**doc.model_dump()) for doc in request.contexts])
        if request.reference is not None:
            result["answer_relevance_f1"] = answer_relevance(request.answer, request.reference)
        if request.ranked_ids is not None and request.relevance is not None:
            try:
                if any(grade < 1 or grade > 10 for grade in request.relevance.values()):
                    raise ValueError("Relevance grades must be between 1 and 10")
                result["retrieval"] = retrieval_metrics(request.ranked_ids, request.relevance, request.k)
            except ValueError as error:
                raise HTTPException(422, str(error)) from error
        return result

    @app.post("/feedback", status_code=201)
    def submit_feedback(request: FeedbackRequest):
        record = Feedback.create(**request.model_dump())
        runtime.feedback.save_feedback(record)
        return asdict(record)

    @app.get("/feedback")
    def pending_feedback(limit: int = Query(default=50, ge=1, le=200)):
        return [asdict(record) for record in runtime.feedback.pending_feedback(limit)]

    @app.patch("/feedback/{feedback_id}/review")
    def review_feedback(feedback_id: UUID):
        if not runtime.feedback.review_feedback(str(feedback_id)):
            raise HTTPException(404, "Pending feedback not found")
        return {"id": str(feedback_id), "reviewed": True}

    return app


app = create_app()
