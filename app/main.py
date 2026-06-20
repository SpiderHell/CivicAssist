"""FastAPI application entry point."""
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

from app.models.schemas import PolicyQuery, PolicyAnswer, VectorStoreStats
from app.agents.workflow import policy_agent, PolicyWorkflowState
from app.services.vector_store import get_vector_store_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize vector store on startup."""
    vs = get_vector_store_service()
    await vs.load_or_create()
    yield


app = FastAPI(
    title="CivicAssist",
    description="AI-Powered Policy Q&A Agent for Government Staff",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str
    staff_id: Optional[str] = None
    department: Optional[str] = None


class QueryResponse(BaseModel):
    answer: str
    query_type: str
    confidence: float
    sources: list
    needs_supervisor_review: bool
    suggested_followup: Optional[list] = None


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "civicassist"}


@app.post("/api/ask", response_model=QueryResponse)
async def ask_question(request: QueryRequest):
    """Ask a question about municipal policy."""

    query = PolicyQuery(
        question=request.question,
        staff_id=request.staff_id,
        department=request.department,
    )

    initial_state = PolicyWorkflowState(
        query=query,
        answer=None,
        error=None,
    )

    result = await policy_agent.ainvoke(initial_state)

    if result.get("error"):
        raise HTTPException(status_code=500, detail=result["error"])

    answer = result["answer"]

    return QueryResponse(
        answer=answer.answer,
        query_type=answer.query_type.value,
        confidence=answer.confidence,
        sources=[{
            "document": s.document_name,
            "page": s.page_number,
            "text": s.text[:300],
            "score": s.score,
        } for s in answer.sources],
        needs_supervisor_review=answer.needs_supervisor_review,
        suggested_followup=answer.suggested_followup,
    )


@app.post("/api/ingest")
async def ingest_documents():
    """Trigger ingestion of all PDFs in the documents folder."""
    vs = get_vector_store_service()
    results = await vs.ingest_all_pdfs()
    return {"status": "completed", "results": results}


@app.get("/api/stats", response_model=VectorStoreStats)
async def get_stats():
    """Get vector store statistics."""
    vs = get_vector_store_service()
    stats = await vs.get_stats()
    return stats


@app.post("/api/ingest/file")
async def ingest_single_file(filename: str):
    """Ingest a single PDF file by name."""
    import os
    from app.config import get_settings
    settings = get_settings()

    pdf_path = os.path.join(settings.documents_path, filename)
    if not os.path.exists(pdf_path):
        raise HTTPException(status_code=404, detail=f"File not found: {filename}")

    vs = get_vector_store_service()
    result = await vs.ingest_pdf(pdf_path)
    return result


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
