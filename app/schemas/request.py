from typing import Any, Optional
from uuid import UUID
from pydantic import BaseModel, Field, field_validator

class SymptomQueryRequest(BaseModel):
    """
    Validates incoming medical queries from users or client applications.
    """
    query: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="A greeting or clinical question.",
        examples=["What is the pediatric dosing guideline for amoxicillin in severe otitis media?"]
    )
    specialty_filter: Optional[str] = Field(
        default=None,
        description="Optional clinical specialty filter (e.g., 'Pediatrics', 'Dermatology', 'General Medicine')."
    )
    max_citations: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Maximum number of literature citations to return."
    )
    session_id: Optional[UUID] = Field(
        default=None,
        description="Conversation session identifier used to retain temporary chat memory."
    )

    @field_validator("query", mode="before")
    @classmethod
    def strip_query(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value