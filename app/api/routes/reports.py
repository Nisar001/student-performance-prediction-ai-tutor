from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app.database.connection import get_db
from app.services import PredictionService, AnalyticsService, AITutorService
from app.schemas import ReportResponse
from app.config import get_logger
from datetime import datetime

logger = get_logger(__name__)
router = APIRouter(prefix="/report", tags=["Reports"])

tutor_service = AITutorService()


@router.get("/{student_id}", response_model=ReportResponse)
async def generate_report(student_id: str, db: Session = Depends(get_db)):
    """Generate a structured performance report for a student."""
    try:
        prediction = PredictionService.predict_performance(db, student_id)
        analytics = AnalyticsService.analyze_student_performance(db, student_id)
        advice = tutor_service.generate_personalized_feedback(
            db,
            student_id,
            prediction["predicted_score"],
            prediction["predicted_risk_level"],
            weak_subjects=analytics.weak_subjects,
        )
        return ReportResponse(
            student_id=student_id,
            predicted_score=prediction["predicted_score"],
            predicted_risk_level=prediction["predicted_risk_level"],
            pass_fail=prediction.get("pass_fail"),
            pass_fail_probability=prediction.get("pass_fail_probability"),
            improvement_probability=prediction.get("improvement_probability"),
            analytics=analytics,
            tutor_advice=advice,
        )
    except ValueError as exc:
        logger.error("Report generation validation error: %s", exc)
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except Exception as exc:
        logger.error("Report generation failed: %s", exc)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Unable to generate report")
