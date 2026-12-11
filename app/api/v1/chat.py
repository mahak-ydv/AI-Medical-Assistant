import time
import json
import logging
import re
from uuid import uuid4
from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse
from app.schemas.request import SymptomQueryRequest
from app.services.conversation_memory import InMemoryConversationStore
from app.services.retrieval.reranker import MedicalRerankingRetrieverService
from app.services.generation.gemini_client import GeminiClinicalGenerationService

logger = logging.getLogger("api.v1.chat")
router = APIRouter()

# In a full enterprise app, these services can be injected via FastAPI dependencies (Depends)
# Here we reference the initialized service instances
retrieval_service = MedicalRerankingRetrieverService()
generation_service = GeminiClinicalGenerationService()
conversation_store = InMemoryConversationStore()

"""def initialize_services(retriever: MedicalRerankingRetrieverService, generator: GeminiClinicalGenerationService):
    "Hooks initialized services into the router at application startup."
    global retrieval_service, generation_service
    retrieval_service = retriever
    generation_service = generator"""

@router.post(
    "/chat",
    response_class=StreamingResponse,
    status_code=status.HTTP_200_OK,
    summary="Stream Grounded Clinical Symptom Analysis"
)
async def analyze_symptoms(payload: SymptomQueryRequest):
    """
    Retrieves relevant literature, then streams Gemini output and final metadata as SSE.
    """
    start_time = time.perf_counter()
    session_id = str(payload.session_id or uuid4())
    """initialize_services(MedicalRerankingRetrieverService(),GeminiClinicalGenerationService())"""
    if not retrieval_service or not generation_service:
        logger.critical("RAG services are not initialized.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI Medical Assistant backend services are temporarily unavailable."
        )

    try:
        history = conversation_store.get_history(session_id)
        uses_prior_context = bool(re.search(
            r"\b(it|that|this|they|them|those|these|its)\b|^(what|how) about\b|^and\b",
            payload.query,
            re.IGNORECASE
        ))
        prior_questions = [
            message["content"]
            for message in history
            if message["role"] == "user"
            and not generation_service.is_greeting(message["content"])
        ][-3:] if uses_prior_context else []
        if (
            generation_service.is_greeting(payload.query)
            or generation_service.is_history_question(payload.query)
        ):
            retrieved_docs = []
        else:
            # 1. Fetch and rerank relevant medical literature chunks
            retrieved_docs = retrieval_service.get_relevant_clinical_context(
                query="\n".join([*prior_questions, payload.query])
            )

    except Exception as exc:
        logger.error(f"Error executing RAG chat endpoint: {str(exc)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while processing the clinical assessment."
        )

    def event_stream():
        response_parts = []
        try:
            for event in generation_service.stream_symptom_analysis(
                query=payload.query,
                retrieved_docs=retrieved_docs,
                history=history
            ):
                if event["type"] == "chunk":
                    response_parts.append(event["content"])
                elif event["type"] == "metadata":
                    event["citations"] = event["citations"][:payload.max_citations]
                    event["latency_ms"] = round((time.perf_counter() - start_time) * 1000, 2)
                    conversation_store.add_exchange(
                        session_id,
                        payload.query,
                        "".join(response_parts)
                    )
                    logger.info(
                        "Query processed in %sms | Guardrail: %s",
                        event["latency_ms"],
                        event["guardrail_triggered"]
                    )
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception:
            logger.exception("Error while streaming the clinical assessment")
            error_event = {
                "type": "error",
                "message": "An internal error occurred while processing your clinical request. Please try again later."
            }
            yield f"data: {json.dumps(error_event, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Session-ID": session_id
        }
    )