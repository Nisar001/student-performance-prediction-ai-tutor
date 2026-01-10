"""
API Routes - AI Tutor and Reporting Endpoints
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, List, Optional
from datetime import datetime

from app.services.tutor_service import EnhancedAITutorService
from app.services.reporting_service import ReportingService, ReportFormat
from app.services.data_service import DataService
from app.config import get_logger

logger = get_logger(__name__)


# ==================== Tutor Routes ====================

tutor_router = APIRouter(prefix="/api/v1/tutor", tags=["AI Tutor"])


class StudyPlanRequest(BaseModel):
    """Request for study plan generation."""
    student_name: str
    predicted_score: float
    weak_areas: List[str]
    strong_areas: List[str]
    time_available_hours: float = 10


class BehaviorAnalysisRequest(BaseModel):
    """Request for behavior analysis."""
    student_name: str
    attendance_rate: float
    class_participation: float
    assignment_completion: float
    study_hours_per_week: float


@tutor_router.post("/study-plan")
async def generate_study_plan(request: StudyPlanRequest):
    """
    Generate personalized 4-week study plan.
    
    - **student_name**: Student's name
    - **predicted_score**: ML predicted score
    - **weak_areas**: List of weak subject areas
    - **strong_areas**: List of strong areas
    - **time_available_hours**: Weekly hours available for study
    - **Returns**: Detailed study plan with daily schedule
    """
    try:
        student_data = {
            "name": request.student_name,
            "estimated_score": request.predicted_score,
        }
        
        study_plan = EnhancedAITutorService.generate_personalized_study_plan(
            student_data=student_data,
            predicted_score=request.predicted_score,
            weak_areas=request.weak_areas,
            strong_areas=request.strong_areas,
            time_available_hours=request.time_available_hours
        )
        
        return {
            "student_name": request.student_name,
            "study_plan": study_plan,
            "generated_at": datetime.now().isoformat(),
        }
        
    except Exception as e:
        logger.error(f"Error in generate_study_plan: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@tutor_router.post("/behavior-analysis")
async def analyze_learning_behavior(request: BehaviorAnalysisRequest):
    """
    Analyze student learning behavior and identify patterns.
    
    - **student_name**: Student's name
    - **attendance_rate**: Attendance percentage (0-100)
    - **class_participation**: Participation score (0-100)
    - **assignment_completion**: Assignment completion % (0-100)
    - **study_hours_per_week**: Hours of study per week
    - **Returns**: Behavior profile, learning style, recommendations
    """
    try:
        student_data = {
            "name": request.student_name,
            "attendance_rate": request.attendance_rate,
            "class_participation": request.class_participation,
            "assignment_completion": request.assignment_completion,
            "study_hours_per_week": request.study_hours_per_week,
        }
        
        behavior_analysis = EnhancedAITutorService.analyze_learning_behavior(
            student_data=student_data
        )
        
        return {
            "student_name": request.student_name,
            "behavior_analysis": behavior_analysis,
            "generated_at": datetime.now().isoformat(),
        }
        
    except Exception as e:
        logger.error(f"Error in analyze_learning_behavior: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@tutor_router.post("/adaptive-recommendations")
async def get_adaptive_recommendations(
    student_name: str,
    predicted_score: float,
    weak_areas: List[str],
    strong_areas: List[str],
    attendance_rate: float,
    class_participation: float,
    assignment_completion: float,
    study_hours_per_week: float,
):
    """
    Generate personalized adaptive recommendations.
    
    - **student_name**: Student's name
    - **predicted_score**: ML predicted score
    - **weak_areas**: List of weak areas
    - **strong_areas**: List of strong areas
    - **Returns**: Immediate actions, weekly/monthly goals, resources
    """
    try:
        student_profile = {
            "name": student_name,
            "estimated_score": predicted_score,
            "attendance_rate": attendance_rate,
            "class_participation": class_participation,
            "assignment_completion": assignment_completion,
            "study_hours_per_week": study_hours_per_week,
        }
        
        behavior_analysis = EnhancedAITutorService.analyze_learning_behavior(
            student_data=student_profile
        )
        
        study_plan = EnhancedAITutorService.generate_personalized_study_plan(
            student_data=student_profile,
            predicted_score=predicted_score,
            weak_areas=weak_areas,
            strong_areas=strong_areas,
        )
        
        recommendations = EnhancedAITutorService.generate_adaptive_recommendations(
            student_profile=student_profile,
            behavior_analysis=behavior_analysis,
            predicted_score=predicted_score,
            weak_areas=weak_areas
        )
        
        return {
            "student_name": student_name,
            "adaptive_recommendations": recommendations,
            "generated_at": datetime.now().isoformat(),
        }
        
    except Exception as e:
        logger.error(f"Error in get_adaptive_recommendations: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@tutor_router.get("/tutor-message/{student_name}")
async def get_tutor_message(
    student_name: str,
    current_topic: str,
    predicted_score: float = 75.0,
):
    """
    Get personalized AI tutor message.
    
    - **student_name**: Student's name
    - **current_topic**: Topic being studied
    - **predicted_score**: Student's predicted score
    - **Returns**: Encouraging, personalized tutor message
    """
    try:
        student_profile = {
            "name": student_name,
            "estimated_score": predicted_score,
        }
        
        study_plan = {
            "weak_areas": ["Study Areas"],
            "strong_areas": ["Strengths"],
        }
        
        message = EnhancedAITutorService.generate_ai_tutor_message(
            student_name=student_name,
            current_topic=current_topic,
            student_profile=student_profile,
            study_plan=study_plan
        )
        
        return {
            "student_name": student_name,
            "current_topic": current_topic,
            "tutor_message": message,
            "generated_at": datetime.now().isoformat(),
        }
        
    except Exception as e:
        logger.error(f"Error in get_tutor_message: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== Reporting Routes ====================

reporting_router = APIRouter(prefix="/api/v1/reports", tags=["Reporting & Analytics"])


class StudentReportRequest(BaseModel):
    """Request for student report."""
    student_name: str
    current_score: float
    predicted_score: float
    weak_areas: List[str]
    strong_areas: List[str]
    format: str = "json"


class ClassReportRequest(BaseModel):
    """Request for class report."""
    class_name: str
    dataset_id: str


@reporting_router.post("/student")
async def generate_student_report(request: StudentReportRequest):
    """
    Generate comprehensive student report.
    
    - **student_name**: Student's name
    - **current_score**: Current/recent score
    - **predicted_score**: ML predicted score
    - **weak_areas**: Areas needing improvement
    - **strong_areas**: Strength areas
    - **Returns**: Full student report with analysis and recommendations
    """
    try:
        report = ReportingService.generate_student_report(
            student_name=request.student_name,
            current_score=request.current_score,
            predicted_score=request.predicted_score,
            eda_insights={},  # Would come from prior EDA
            explanations={},  # Would come from XAI
            study_plan={},  # Would come from tutor service
            weak_areas=request.weak_areas,
            strong_areas=request.strong_areas,
            format=ReportFormat.JSON,
        )
        
        return {
            "student_name": request.student_name,
            "report": report,
            "generated_at": datetime.now().isoformat(),
        }
        
    except Exception as e:
        logger.error(f"Error in generate_student_report: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@reporting_router.post("/class")
async def generate_class_report(request: ClassReportRequest):
    """
    Generate class-wide analytics report.
    
    - **class_name**: Name of the class
    - **dataset_id**: Dataset ID with all students
    - **Returns**: Class performance, risk analysis, recommendations
    """
    try:
        df = DataService.get_dataset(request.dataset_id)
        if df is None:
            raise HTTPException(status_code=404, detail=f"Dataset {request.dataset_id} not found")
        
        report = ReportingService.generate_class_analytics_report(
            class_data=df,
            class_name=request.class_name,
            eda_results={},  # Would come from prior EDA
        )
        
        return {
            "class_name": request.class_name,
            "report": report,
            "generated_at": datetime.now().isoformat(),
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in generate_class_report: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@reporting_router.get("/improvement-roadmap/{student_name}")
async def get_improvement_roadmap(
    student_name: str,
    current_score: float,
    predicted_score: float,
    weak_areas: List[str] = ["Topic 1"],
):
    """
    Generate 4-phase improvement roadmap.
    
    - **student_name**: Student's name
    - **current_score**: Current score
    - **predicted_score**: Predicted score
    - **weak_areas**: Areas to improve
    - **Returns**: Phased improvement plan with milestones
    """
    try:
        roadmap = ReportingService.generate_improvement_roadmap(
            student_profile={"name": student_name},
            current_score=current_score,
            predicted_score=predicted_score,
            weak_areas=weak_areas,
            study_plan={
                "weak_areas": weak_areas,
                "resources": [],
                "milestones": [],
            }
        )
        
        return {
            "student_name": student_name,
            "roadmap": roadmap,
            "generated_at": datetime.now().isoformat(),
        }
        
    except Exception as e:
        logger.error(f"Error in get_improvement_roadmap: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@reporting_router.get("/ai-insights/{student_name}")
async def get_ai_report_summary(
    student_name: str,
    predicted_score: float,
    current_score: float,
    weak_areas: List[str] = ["Topic 1"],
):
    """
    Generate AI-powered narrative report summary.
    
    - **student_name**: Student's name
    - **predicted_score**: ML predicted score
    - **current_score**: Current score
    - **weak_areas**: Areas needing improvement
    - **Returns**: AI-generated professional summary (300-400 words)
    """
    try:
        report_data = {
            "performance_analysis": {
                "academic_metrics": {
                    "predicted_score": predicted_score,
                    "current_score": current_score,
                }
            },
            "executive_summary": {
                "overall_assessment": {
                    "risk_level": "High" if predicted_score < 60 else "Medium" if predicted_score < 75 else "Low",
                }
            },
            "performance_analysis": {
                "area_breakdown": {
                    "weak_areas": weak_areas,
                }
            }
        }
        
        summary = ReportingService.generate_ai_insights_summary(
            student_name=student_name,
            report_data=report_data
        )
        
        return {
            "student_name": student_name,
            "ai_summary": summary,
            "generated_at": datetime.now().isoformat(),
        }
        
    except Exception as e:
        logger.error(f"Error in get_ai_report_summary: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
