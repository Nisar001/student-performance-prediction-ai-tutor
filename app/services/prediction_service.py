from sqlalchemy.orm import Session
from app.database.repositories import StudentRepository, PredictionHistoryRepository
from app.ml.inference import model_inference
from app.config import get_logger
from app.schemas import AnalyticsResponse
from typing import Dict, Any, List
import json

logger = get_logger(__name__)


class PredictionService:
    """Service for making predictions."""
    
    @staticmethod
    def predict_performance(db: Session, student_id: str) -> Dict[str, Any]:
        """
        Predict student performance.
        
        Args:
            db: Database session
            student_id: Student ID
            
        Returns:
            Prediction result with score, risk level, and confidence
        """
        # Get student data
        student = StudentRepository.get_by_id(db, student_id)
        if not student:
            raise ValueError(f"Student {student_id} not found")
        
        # Prepare student data for prediction
        student_data = {
            "attendance_rate": student.attendance_rate,
            "study_hours_per_week": student.study_hours_per_week,
            "previous_score": student.previous_score,
            "class_participation": student.class_participation,
            "assignment_completion": student.assignment_completion,
            "behavioral_score": student.behavioral_score,
            "sleep_hours": student.sleep_hours,
            "practice_tests_completed": student.practice_tests_completed,
        }
        
        # Make prediction
        prediction = model_inference.predict(student_data)
        
        # Store prediction history
        PredictionHistoryRepository.create(db, {
            "student_id": student_id,
            "predicted_score": prediction["predicted_score"],
            "predicted_risk_level": prediction["predicted_risk_level"],
            "confidence_score": prediction["confidence_score"],
            "input_data": student_data,
            "model_version": "1.0.0"
        })
        
        logger.info(f"Prediction made for student {student_id}: Score={prediction['predicted_score']:.2f}, Risk={prediction['predicted_risk_level']}")
        
        return prediction


class AnalyticsService:
    """Service for educational analytics."""
    
    @staticmethod
    def analyze_student_performance(db: Session, student_id: str) -> AnalyticsResponse:
        """
        Analyze student's performance and provide insights.
        
        Args:
            db: Database session
            student_id: Student ID
            
        Returns:
            Analytics response with trends and recommendations
        """
        # Get student
        student = StudentRepository.get_by_id(db, student_id)
        if not student:
            raise ValueError(f"Student {student_id} not found")
        
        # Get prediction history
        predictions = PredictionHistoryRepository.get_by_student(db, student_id, limit=5)
        
        # Calculate average score from recent predictions
        if predictions:
            scores = [p.predicted_score for p in predictions]
            average_score = sum(scores) / len(scores)
            
            # Determine trend
            if len(scores) > 1:
                if scores[0] > scores[-1]:
                    trend = "decreasing"
                elif scores[0] < scores[-1]:
                    trend = "increasing"
                else:
                    trend = "stable"
            else:
                trend = "stable"
        else:
            average_score = student.previous_score
            trend = "stable"
        
        # Identify weak areas based on current scores
        weak_subjects = []
        strong_areas = []
        
        if student.attendance_rate < 75:
            weak_subjects.append("Attendance")
        if student.class_participation < 60:
            weak_subjects.append("Class Participation")
        if student.assignment_completion < 80:
            weak_subjects.append("Assignment Completion")
        
        if student.attendance_rate >= 90:
            strong_areas.append("Attendance")
        if student.class_participation >= 80:
            strong_areas.append("Class Participation")
        if student.assignment_completion >= 95:
            strong_areas.append("Assignment Completion")
        
        # Generate recommendation
        if average_score >= 75:
            recommendation = "Excellent performance! Continue your current study routine."
        elif average_score >= 60:
            recommendation = "Good performance. Focus on improving weak areas for better scores."
        else:
            recommendation = "Needs improvement. Increase study hours and attendance. Consider tutoring."
        
        return AnalyticsResponse(
            student_id=student_id,
            average_score=average_score,
            score_trend=trend,
            weak_subjects=weak_subjects or ["None identified"],
            strong_areas=strong_areas or ["Good balance across areas"],
            recommendation=recommendation
        )
