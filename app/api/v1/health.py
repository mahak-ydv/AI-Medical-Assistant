import time
from fastapi import APIRouter, status
from pydantic import BaseModel

router = APIRouter()

class HealthStatus(BaseModel):
    status: str
    timestamp: float
    service: str

@router.get(
    "/health",
    response_model=HealthStatus,
    status_code=status.HTTP_200_OK,
    summary="AWS ALB Health Probe Endpoint"
)
async def health_check():
    """
    Liveness probe endpoint used by AWS ALB/Auto-Scaling target groups.
    """
    return HealthStatus(
        status="HEALTHY",
        timestamp=time.time(),
        service="ai-medical-assistant-rag"
    )