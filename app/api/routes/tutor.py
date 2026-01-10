from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app.database.connection import get_db
from app.schemas import AIChatRequest, AIChatResponse, PredictionRequest, PredictionResponse
from app.services import AITutorService, PredictionService, AnalyticsService
from app.config import get_logger
from datetime import datetime

logger = get_logger(__name__)
router = APIRouter(prefix="/tutor", tags=["AI Tutor"])

ai_tutor = AITutorService()


@router.post("/advice", response_model=PredictionResponse)
async def get_advice(
    request: PredictionRequest,
    db: Session = Depends(get_db)
):
    """Get AI tutor advice based on latest prediction and analytics."""
    try:
        prediction = PredictionService.predict_performance(db, request.student_id)
        analytics = AnalyticsService.analyze_student_performance(db, request.student_id)
        feedback = ai_tutor.generate_personalized_feedback(
            db,
            request.student_id,
            prediction["predicted_score"],
            prediction["predicted_risk_level"],
            weak_subjects=analytics.weak_subjects,
        )
        return PredictionResponse(
            student_id=request.student_id,
            predicted_score=prediction["predicted_score"],
            predicted_risk_level=prediction["predicted_risk_level"],
            confidence_score=prediction["confidence_score"],
            message=feedback,
            pass_fail=prediction.get("pass_fail"),
            pass_fail_probability=prediction.get("pass_fail_probability"),
            improvement_probability=prediction.get("improvement_probability"),
        )
    except Exception as exc:
        logger.error(f"Advice generation failed: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to generate advice"
        )


@router.post("/chat", response_model=AIChatResponse)
async def chat_with_tutor(
    request: AIChatRequest,
    db: Session = Depends(get_db)
):
    """Chat with AI tutor for personalized learning support."""
    try:
        ai_response = ai_tutor.chat_with_tutor(
            db,
            request.student_id,
            request.message
        )
        
        return AIChatResponse(
            student_id=request.student_id,
            user_message=request.message,
            ai_response=ai_response,
            timestamp=datetime.utcnow()
        )
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error in chat: {str(e)}"
        )


@router.post("/feedback/{student_id}")
async def get_personalized_feedback(
    student_id: str,
    predicted_score: float,
    risk_level: str,
    db: Session = Depends(get_db)
):
    """Get personalized AI-generated feedback."""
    if risk_level not in ["low", "medium", "high"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Risk level must be 'low', 'medium', or 'high'"
        )
    
    try:
        feedback = ai_tutor.generate_personalized_feedback(
            db,
            student_id,
            predicted_score,
            risk_level
        )
        
        return {
            "student_id": student_id,
            "feedback": feedback,
            "generated_at": datetime.utcnow()
        }
    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Feedback generation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error generating feedback: {str(e)}"
        )
