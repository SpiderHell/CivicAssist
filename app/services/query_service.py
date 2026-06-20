"""Policy query classification and answering service."""
import json
from typing import List, Optional
from pydantic import BaseModel, Field

from app.models.schemas import PolicyQuery, PolicyAnswer, QueryType, RetrievedContext
from app.services.llm_service import get_llm_service
from app.services.vector_store import get_vector_store_service
from app.prompts.policy_prompts import (
    QUERY_CLASSIFICATION_SYSTEM,
    QUERY_CLASSIFICATION_USER,
    FACTUAL_ANSWER_SYSTEM,
    FACTUAL_ANSWER_USER,
    PROCEDURAL_ANSWER_SYSTEM,
    PROCEDURAL_ANSWER_USER,
    INTERPRETIVE_ANSWER_SYSTEM,
    INTERPRETIVE_ANSWER_USER,
    OUT_OF_SCOPE_RESPONSE,
    OUT_OF_SCOPE_USER,
)
from app.config import get_settings

settings = get_settings()


class QueryClassification(BaseModel):
    """Structured classification of a staff query."""
    query_type: str = Field(pattern="^(factual|procedural|interpretive|out_of_scope)$")
    reasoning: str
    confidence: float = Field(ge=0.0, le=1.0)
    key_terms: List[str]
    department_hint: Optional[str] = None


class FactualAnswer(BaseModel):
    """Structured factual answer."""
    answer: str
    confidence: float = Field(ge=0.0, le=1.0)
    needs_supervisor_review: bool
    review_reason: Optional[str] = None
    sources_used: List[str]
    suggested_followup: Optional[List[str]] = None


class ProceduralAnswer(BaseModel):
    """Structured procedural answer."""
    answer: str
    confidence: float = Field(ge=0.0, le=1.0)
    needs_supervisor_review: bool
    review_reason: Optional[str] = None
    sources_used: List[str]
    required_forms: List[str]
    approvals_needed: List[str]
    suggested_followup: Optional[List[str]] = None


class InterpretiveAnswer(BaseModel):
    """Structured interpretive answer."""
    answer: str
    confidence: float = Field(ge=0.0, le=1.0)
    needs_supervisor_review: bool
    review_reason: Optional[str] = None
    sources_used: List[str]
    key_considerations: List[str]
    suggested_followup: Optional[List[str]] = None


class OutOfScopeAnswer(BaseModel):
    """Structured out-of-scope response."""
    answer: str
    confidence: float = 1.0
    needs_supervisor_review: bool = False
    review_reason: Optional[str] = None
    sources_used: List[str] = []
    redirect_to: str


class QueryService:
    """Service for processing policy queries end-to-end."""

    def __init__(self):
        self.llm = get_llm_service()
        self.vector_store = get_vector_store_service()

    async def process_query(self, query: PolicyQuery) -> PolicyAnswer:
        """Process a staff query through the full pipeline."""

        # Step 1: Classify the query
        classification = await self._classify_query(query.question)

        # Step 2: Route based on classification
        if classification.query_type == "out_of_scope":
            return await self._handle_out_of_scope(query, classification)

        # Step 3: Retrieve relevant documents
        search_query = " ".join(classification.key_terms + [query.question])
        contexts = await self.vector_store.retrieve(search_query)

        # Step 4: Generate answer based on query type
        if classification.query_type == "factual":
            answer_data = await self._answer_factual(query.question, contexts)
        elif classification.query_type == "procedural":
            answer_data = await self._answer_procedural(query.question, contexts)
        else:
            answer_data = await self._answer_interpretive(query.question, contexts)

        # Step 5: Build final answer
        confidence = round(answer_data.confidence, 3)
        needs_review = answer_data.needs_supervisor_review or confidence < settings.min_confidence_threshold

        return PolicyAnswer(
            query_id=query.query_id,
            query_type=QueryType(classification.query_type),
            answer=answer_data.answer,
            sources=contexts,
            confidence=confidence,
            needs_supervisor_review=needs_review,
            review_reason=answer_data.review_reason if needs_review else None,
            suggested_followup=answer_data.suggested_followup,
        )

    async def _classify_query(self, question: str) -> QueryClassification:
        """Classify a query into factual, procedural, interpretive, or out_of_scope."""

        user_prompt = QUERY_CLASSIFICATION_USER.format(question=question)

        return await self.llm.generate_structured(
            system_prompt=QUERY_CLASSIFICATION_SYSTEM,
            user_prompt=user_prompt,
            response_model=QueryClassification,
            temperature=0.1,
            max_tokens=500,
        )

    async def _answer_factual(
        self,
        question: str,
        contexts: List[RetrievedContext],
    ) -> FactualAnswer:
        """Answer a factual query using retrieved context."""

        context_text = self._format_contexts(contexts)
        user_prompt = FACTUAL_ANSWER_USER.format(
            question=question,
            context=context_text,
        )

        return await self.llm.generate_structured(
            system_prompt=FACTUAL_ANSWER_SYSTEM,
            user_prompt=user_prompt,
            response_model=FactualAnswer,
            temperature=0.1,
            max_tokens=800,
        )

    async def _answer_procedural(
        self,
        question: str,
        contexts: List[RetrievedContext],
    ) -> ProceduralAnswer:
        """Answer a procedural query with step-by-step guidance."""

        context_text = self._format_contexts(contexts)
        user_prompt = PROCEDURAL_ANSWER_USER.format(
            question=question,
            context=context_text,
        )

        return await self.llm.generate_structured(
            system_prompt=PROCEDURAL_ANSWER_SYSTEM,
            user_prompt=user_prompt,
            response_model=ProceduralAnswer,
            temperature=0.2,
            max_tokens=1000,
        )

    async def _answer_interpretive(
        self,
        question: str,
        contexts: List[RetrievedContext],
    ) -> InterpretiveAnswer:
        """Answer an interpretive query with policy analysis."""

        context_text = self._format_contexts(contexts)
        user_prompt = INTERPRETIVE_ANSWER_USER.format(
            question=question,
            context=context_text,
        )

        return await self.llm.generate_structured(
            system_prompt=INTERPRETIVE_ANSWER_SYSTEM,
            user_prompt=user_prompt,
            response_model=InterpretiveAnswer,
            temperature=0.3,
            max_tokens=1000,
        )

    async def _handle_out_of_scope(
        self,
        query: PolicyQuery,
        classification: QueryClassification,
    ) -> PolicyAnswer:
        """Handle out-of-scope queries with a professional redirect."""

        user_prompt = OUT_OF_SCOPE_USER.format(question=query.question)

        answer_data = await self.llm.generate_structured(
            system_prompt=OUT_OF_SCOPE_RESPONSE,
            user_prompt=user_prompt,
            response_model=OutOfScopeAnswer,
            temperature=0.5,
            max_tokens=400,
        )

        return PolicyAnswer(
            query_id=query.query_id,
            query_type=QueryType.OUT_OF_SCOPE,
            answer=answer_data.answer,
            sources=[],
            confidence=1.0,
            needs_supervisor_review=False,
            suggested_followup=[f"Contact {answer_data.redirect_to} for assistance."],
        )

    @staticmethod
    def _format_contexts(contexts: List[RetrievedContext]) -> str:
        """Format retrieved contexts for prompt injection."""
        lines = []
        for i, ctx in enumerate(contexts, 1):
            lines.append(f"--- EXCERPT {i} ---")
            lines.append(f"Source: {ctx.document_name}, Page {ctx.page_number or 'N/A'}")
            lines.append(f"Text: {ctx.text}")
            lines.append(f"Relevance Score: {ctx.score:.2f}")
            lines.append("")
        return "
".join(lines)


_query_service: Optional[QueryService] = None

def get_query_service() -> QueryService:
    global _query_service
    if _query_service is None:
        _query_service = QueryService()
    return _query_service
