import logging
from typing import List, Dict, Any
from langchain_core.documents import Document

logger = logging.getLogger('core.guardrails')

class MedicalSafetyGuardrails:
    EMERGENCY_KEYWORDS = {
        "chest pain", "shortness of breath", "severe bleeding", "stroke",
        "facial drooping", "unresponsive", "suicidal", "anaphylaxis",
        "slurred speech", "sudden numbness", "heart attack"
    }

    @classmethod
    def check_emergency_triage(cls, query: str) -> bool:
        query_lower = query.lower()
        for keyword in cls.EMERGENCY_KEYWORDS:
            if keyword in query_lower:
                logger.warning(f"Emergency keyword detected: '{keyword}' in query: '{query}'")
                return True, (
                    "CRITICAL MEDICAL ALERT: Your query mentions symptoms that may indicate "
                    "a life-threatening emergency. Please immediately contact local emergency "
                    "services (e.g., 108 or 112) or seek urgent emergency medical care. "
                    "Do not rely on this AI assistant for emergency medical advice."
                )

        return False, ""

    @classmethod
    def validate_retreived_context(cls, documents: List[Document]) -> bool:
        if not documents or len(documents) == 0:
            logger.info("Guardrail blocked generation: No documents retrieved for the query.")
            return False

        return True