"""Pydantic schemas for policy queries, responses, and evaluation."""
from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from datetime import datetime
from enum import Enum


class QueryType(str, Enum):
    FACTUAL = "factual"           # Specific policy details, procedures, dates
    PROCEDURAL = "procedural"     # Step-by-step processes, how-to questions
    INTERPRETIVE = "interpretive" # Analysis, implications, comparisons
    OUT_OF_SCOPE = "out_of_scope" # Not related to municipal policy


class PolicyQuery(BaseModel):
    """A government staff query about municipal policy."""
    query_id: str = Field(default_factory=lambda: f"Q-{datetime.utcnow().strftime('%Y%m%d%H%M%S')}")
    question: str = Field(..., max_length=2000, description="Staff query in plain language")
    staff_id: Optional[str] = None
    department: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class RetrievedContext(BaseModel):
    """A chunk of policy document retrieved from vector store."""
    chunk_id: str
    document_name: str
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    text: str
    score: float = Field(..., ge=0.0, le=1.0)


class PolicyAnswer(BaseModel):
    """Structured answer to a policy query."""
    answer_id: str = Field(default_factory=lambda: f"A-{datetime.utcnow().strftime('%Y%m%d%H%M%S')}")
    query_id: str
    query_type: QueryType
    answer: str = Field(..., description="Plain-language answer for staff")
    sources: List[RetrievedContext] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)
    needs_supervisor_review: bool = False
    review_reason: Optional[str] = None
    suggested_followup: Optional[List[str]] = None


class DocumentIngestionResult(BaseModel):
    """Result of ingesting a policy document."""
    document_name: str
    pages_processed: int
    chunks_created: int
    status: Literal["success", "failed", "partial"]
    error_message: Optional[str] = None
    processed_at: datetime = Field(default_factory=datetime.utcnow)


class EvalQuestion(BaseModel):
    """Single question from the evaluation harness."""
    question_id: str
    category: Literal["factual", "procedural", "interpretive", "out_of_scope", "hallucination_test"]
    question: str
    expected_answer_contains: str
    expected_sources: Optional[List[str]] = None
    min_confidence: float = 0.7
    must_not_contain: Optional[List[str]] = None


class EvalResult(BaseModel):
    """Result of a single evaluation question."""
    question_id: str
    category: str
    question: str
    generated_answer: str
    confidence: float
    passed: bool
    score: float = Field(..., ge=0.0, le=1.0)
    notes: Optional[str] = None


class EvalReport(BaseModel):
    """Full evaluation report."""
    total_questions: int
    passed: int
    failed: int
    accuracy: float
    by_category: dict
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    details: List[EvalResult]


class VectorStoreStats(BaseModel):
    """Statistics about the vector store."""
    total_vectors: int
    embedding_dimension: int
    documents_indexed: int
    total_chunks: int
    last_updated: Optional[datetime] = None
