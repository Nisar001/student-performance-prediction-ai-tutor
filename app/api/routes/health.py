from fastapi import APIRouter
from app.schemas import HealthCheckResponse
from app.config import settings

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthCheckResponse)
async def health_check():
    """Health check endpoint."""
    return HealthCheckResponse(
        status="healthy",
        message="API is running successfully",
        version="1.0.0"
    )
