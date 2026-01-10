from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app.database.connection import get_db
from app.schemas import PredictionRequest, PredictionResponse, AnalyticsResponse
from app.services import PredictionService, AnalyticsService
from app.config import get_logger
from datetime import datetime

logger = get_logger(__name__)
router = APIRouter(prefix="/predictions", tags=["Predictions"])


@router.post("/", response_model=PredictionResponse)
async def predict_performance(
    request: PredictionRequest,
    db: Session = Depends(get_db)
):
    """Predict student's performance score and risk level."""
    try:
        prediction = PredictionService.predict_performance(db, request.student_id)
        
        # Determine message based on risk level
        if prediction["predicted_risk_level"] == "low":
            message = "Excellent! Student is on track for good performance."
        elif prediction["predicted_risk_level"] == "medium":
            message = "Good performance expected. Focus on identified weak areas."
        else:
            message = "Intervention recommended. Student needs additional support."
        
        return PredictionResponse(
            student_id=request.student_id,
            predicted_score=prediction["predicted_score"],
            predicted_risk_level=prediction["predicted_risk_level"],
            confidence_score=prediction["confidence_score"],
            message=message,
            pass_fail=prediction.get("pass_fail"),
            pass_fail_probability=prediction.get("pass_fail_probability"),
            improvement_probability=prediction.get("improvement_probability"),
        )
    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error making prediction: {str(e)}"
        )


@router.post("/predict", response_model=PredictionResponse)
async def predict_performance_alias(
    request: PredictionRequest,
    db: Session = Depends(get_db)
):
    """Alias endpoint for performance prediction matching spec."""
    return await predict_performance(request, db)


@router.get("/analytics/{student_id}", response_model=AnalyticsResponse)
async def get_analytics(
    student_id: str,
    db: Session = Depends(get_db)
):
    """Get educational analytics for a student."""
    try:
        analytics = AnalyticsService.analyze_student_performance(db, student_id)
        return analytics
    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Analytics error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error retrieving analytics: {str(e)}"
        )
