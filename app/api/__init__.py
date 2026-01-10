from fastapi import APIRouter

from app.api.routes import health, students, predictions, tutor, data_ingestion, training, reports

# Create main router
api_router = APIRouter(prefix="/api/v1")

# Include route modules
api_router.include_router(health.router)
api_router.include_router(students.router)
api_router.include_router(predictions.router)
api_router.include_router(tutor.router)
api_router.include_router(data_ingestion.router)
api_router.include_router(training.router)
api_router.include_router(reports.router)

__all__ = ["api_router"]
