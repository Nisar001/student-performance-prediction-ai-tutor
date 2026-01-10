"""
API Routes - Explainable AI (XAI) Endpoints
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, Optional
import pandas as pd
from datetime import datetime

from app.services.xai_service import ExplainableAIService
from app.services.data_service import DataService
from app.config import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/api/v1/explain", tags=["Explainable AI"])


# ==================== Pydantic Models ====================

class PredictionExplanationRequest(BaseModel):
    """Request for prediction explanation."""
    model_id: str
    sample_index: int
    student_name: str
    predicted_value: float
    task_type: str = "regression"


class StudentExplanationRequest(BaseModel):
    """Request for student-readable explanation."""
    model_id: str
    sample_index: int
    student_name: str
    predicted_value: float
    task_type: str = "regression"


class TeacherExplanationRequest(BaseModel):
    """Request for teacher-readable explanation."""
    model_id: str
    sample_index: int
    student_name: str
    predicted_value: float
    task_type: str = "regression"


class CounterfactualRequest(BaseModel):
    """Request for counterfactual analysis."""
    model_id: str
    sample_index: int
    target_score: float


# ==================== Endpoints ====================

@router.get("/prediction/{model_id}/{sample_index}")
async def explain_prediction(
    model_id: str,
    sample_index: int,
    student_name: str = "Student",
    task_type: str = "regression",
):
    """
    Get comprehensive prediction explanation (SHAP-style).
    
    - **model_id**: ID of trained model
    - **sample_index**: Index of student to explain
    - **student_name**: Student's name
    - **task_type**: 'regression' or 'classification'
    - **Returns**: Feature contributions, local interpretation, confidence score
    """
    try:
        # Retrieve model and data
        model_info = DataService.get_model_info(model_id)
        if model_info is None:
            raise HTTPException(status_code=404, detail=f"Model {model_id} not found")
        
        dataset_id = model_info.get("dataset_id")
        df = DataService.get_dataset(dataset_id)
        if df is None:
            raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found")
        
        # Get model
        model = DataService.get_model(model_id)
        if model is None:
            raise HTTPException(status_code=404, detail=f"Model {model_id} not found")
        
        # Validate sample index
        if sample_index < 0 or sample_index >= len(df):
            raise HTTPException(status_code=400, detail=f"Sample index {sample_index} out of range. Dataset has {len(df)} rows.")
        
        # Prepare data
        X_original = df.iloc[:, :-1]
        # Assume X_scaled is available from preprocessing pipeline
        X_scaled = X_original.copy()  # In production, use actual scaled data
        
        # Generate explanation
        explanation = ExplainableAIService.explain_prediction(
            model=model,
            X_original=X_original,
            X_scaled=X_scaled,
            sample_idx=sample_index,
            y_pred=X_original.iloc[sample_index].mean(),  # Placeholder
            task_type=task_type
        )
        
        return {
            "model_id": model_id,
            "student_name": student_name,
            "explanation": explanation,
            "generated_at": datetime.now().isoformat(),
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in explain_prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/global-importance/{model_id}")
async def get_global_feature_importance(
    model_id: str,
    task_type: str = "regression",
):
    """
    Get global feature importance (what drives performance overall).
    
    - **model_id**: ID of trained model
    - **task_type**: 'regression' or 'classification'
    - **Returns**: Feature importance rankings, interpretation
    """
    try:
        # Retrieve model
        model = DataService.get_model(model_id)
        if model is None:
            raise HTTPException(status_code=404, detail=f"Model {model_id} not found")
        
        model_info = DataService.get_model_info(model_id)
        if model_info is None:
            raise HTTPException(status_code=404, detail=f"Model info for {model_id} not found")
        
        dataset_id = model_info.get("dataset_id")
        df = DataService.get_dataset(dataset_id)
        if df is None:
            raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found")
        
        feature_names = list(df.columns[:-1])
        
        # Generate global importance
        importance = ExplainableAIService.global_feature_importance(
            model=model,
            feature_names=feature_names,
            task_type=task_type
        )
        
        return {
            "model_id": model_id,
            "task_type": task_type,
            "global_importance": importance,
            "generated_at": datetime.now().isoformat(),
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in get_global_feature_importance: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/student-explanation")
async def get_student_explanation(request: StudentExplanationRequest):
    """
    Get student-friendly explanation of their prediction.
    
    - **model_id**: ID of trained model
    - **sample_index**: Student's data index
    - **student_name**: Student's name
    - **predicted_value**: Predicted score
    - **Returns**: Motivational, supportive explanation with study tips
    """
    try:
        # Retrieve model and data
        model = DataService.get_model(request.model_id)
        if model is None:
            raise HTTPException(status_code=404, detail=f"Model {request.model_id} not found")
        
        model_info = DataService.get_model_info(request.model_id)
        if model_info is None:
            raise HTTPException(status_code=404, detail=f"Model info for {request.model_id} not found")
        
        dataset_id = model_info.get("dataset_id")
        df = DataService.get_dataset(dataset_id)
        if df is None:
            raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found")
        
        # Validate sample index
        if request.sample_index < 0 or request.sample_index >= len(df):
            raise HTTPException(status_code=400, detail=f"Sample index {request.sample_index} out of range. Dataset has {len(df)} rows.")
        
        X_original = df.iloc[:, :-1]
        X_scaled = X_original.copy()  # In production, use actual scaled data
        
        # Generate student explanation
        explanation = ExplainableAIService.student_readable_explanation(
            model=model,
            X_original=X_original,
            X_scaled=X_scaled,
            sample_idx=request.sample_index,
            student_name=request.student_name,
            y_pred=request.predicted_value,
            task_type=request.task_type
        )
        
        return {
            "model_id": request.model_id,
            "student_name": request.student_name,
            "explanation": explanation,
            "explanation_type": "student_friendly",
            "generated_at": datetime.now().isoformat(),
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in get_student_explanation: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/teacher-explanation")
async def get_teacher_explanation(request: TeacherExplanationRequest):
    """
    Get teacher-focused explanation with intervention recommendations.
    
    - **model_id**: ID of trained model
    - **sample_index**: Student's data index
    - **student_name**: Student's name
    - **predicted_value**: Predicted score
    - **Returns**: Analysis with actionable interventions
    """
    try:
        # Retrieve model and data
        model = DataService.get_model(request.model_id)
        if model is None:
            raise HTTPException(status_code=404, detail=f"Model {request.model_id} not found")
        
        model_info = DataService.get_model_info(request.model_id)
        if model_info is None:
            raise HTTPException(status_code=404, detail=f"Model info for {request.model_id} not found")
        
        dataset_id = model_info.get("dataset_id")
        df = DataService.get_dataset(dataset_id)
        if df is None:
            raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found")
        
        # Validate sample index
        if request.sample_index < 0 or request.sample_index >= len(df):
            raise HTTPException(status_code=400, detail=f"Sample index {request.sample_index} out of range. Dataset has {len(df)} rows.")
        
        X_original = df.iloc[:, :-1]
        X_scaled = X_original.copy()  # In production, use actual scaled data
        
        # Generate teacher explanation
        explanation = ExplainableAIService.teacher_readable_explanation(
            model=model,
            X_original=X_original,
            X_scaled=X_scaled,
            sample_idx=request.sample_index,
            student_name=request.student_name,
            y_pred=request.predicted_value,
            task_type=request.task_type
        )
        
        return {
            "model_id": request.model_id,
            "student_name": request.student_name,
            "explanation": explanation,
            "explanation_type": "teacher_focused",
            "generated_at": datetime.now().isoformat(),
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in get_teacher_explanation: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ai-powered-explanation")
async def get_ai_explanation(
    model_id: str,
    sample_index: int,
    student_name: str,
    predicted_value: float,
    audience: str = "student",  # 'student' or 'teacher'
    task_type: str = "regression",
):
    """
    Generate Gemini-powered AI explanation.
    
    - **model_id**: ID of trained model
    - **sample_index**: Student's data index
    - **student_name**: Student's name
    - **predicted_value**: Predicted score
    - **audience**: 'student' or 'teacher'
    - **Returns**: AI-generated explanation tailored to audience
    """
    try:
        # Retrieve model and data
        model = DataService.get_model(model_id)
        if model is None:
            raise HTTPException(status_code=404, detail=f"Model {model_id} not found")
        
        model_info = DataService.get_model_info(model_id)
        if model_info is None:
            raise HTTPException(status_code=404, detail=f"Model info for {model_id} not found")
        
        dataset_id = model_info.get("dataset_id")
        df = DataService.get_dataset(dataset_id)
        if df is None:
            raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found")
        
        # Validate sample index
        if sample_index < 0 or sample_index >= len(df):
            raise HTTPException(status_code=400, detail=f"Sample index {sample_index} out of range. Dataset has {len(df)} rows.")
        
        X_original = df.iloc[:, :-1]
        X_scaled = X_original.copy()
        
        # Generate AI explanation
        explanation = ExplainableAIService.generate_ai_explanation(
            model=model,
            X_original=X_original,
            X_scaled=X_scaled,
            sample_idx=sample_index,
            student_name=student_name,
            y_pred=predicted_value,
            task_type=task_type,
            audience=audience
        )
        
        return {
            "model_id": model_id,
            "student_name": student_name,
            "audience": audience,
            "explanation": explanation,
            "explanation_type": "ai_powered",
            "generated_at": datetime.now().isoformat(),
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in get_ai_explanation: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/counterfactual/{model_id}/{sample_index}")
async def get_counterfactual_analysis(
    model_id: str,
    sample_index: int,
    target_score: float = 85.0,
):
    """
    Generate counterfactual explanations (what-if scenarios).
    
    - **model_id**: ID of trained model
    - **sample_index**: Student's data index
    - **target_score**: Desired target score
    - **Returns**: Recommendations for score improvement
    """
    try:
        # Retrieve model and data
        model = DataService.get_model(model_id)
        if model is None:
            raise HTTPException(status_code=404, detail=f"Model {model_id} not found")
        
        model_info = DataService.get_model_info(model_id)
        if model_info is None:
            raise HTTPException(status_code=404, detail=f"Model info for {model_id} not found")
        
        dataset_id = model_info.get("dataset_id")
        df = DataService.get_dataset(dataset_id)
        if df is None:
            raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found")
        
        # Validate sample index
        if sample_index < 0 or sample_index >= len(df):
            raise HTTPException(status_code=400, detail=f"Sample index {sample_index} out of range. Dataset has {len(df)} rows.")
        
        X_original = df.iloc[:, :-1]
        X_scaled = X_original.copy()
        
        # Generate counterfactual analysis
        analysis = ExplainableAIService.counterfactual_analysis(
            model=model,
            X_original=X_original,
            X_scaled=X_scaled,
            sample_idx=sample_index,
            target_score=target_score
        )
        
        return {
            "model_id": model_id,
            "sample_index": sample_index,
            "counterfactual_analysis": analysis,
            "generated_at": datetime.now().isoformat(),
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in get_counterfactual_analysis: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/confidence-analysis/{model_id}/{sample_index}")
async def get_confidence_analysis(
    model_id: str,
    sample_index: int,
):
    """
    Get prediction confidence and uncertainty analysis.
    
    - **model_id**: ID of trained model
    - **sample_index**: Student's data index
    - **Returns**: Confidence score, uncertainty estimates, reliability
    """
    try:
        # Retrieve model and data
        model = DataService.get_model(model_id)
        if model is None:
            raise HTTPException(status_code=404, detail=f"Model {model_id} not found")
        
        model_info = DataService.get_model_info(model_id)
        if model_info is None:
            raise HTTPException(status_code=404, detail=f"Model info for {model_id} not found")
        
        dataset_id = model_info.get("dataset_id")
        df = DataService.get_dataset(dataset_id)
        if df is None:
            raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found")
        
        # Validate sample index
        if sample_index < 0 or sample_index >= len(df):
            raise HTTPException(status_code=400, detail=f"Sample index {sample_index} out of range. Dataset has {len(df)} rows.")
        
        X_original = df.iloc[:, :-1]
        X_scaled = X_original.copy()
        
        # Get prediction with confidence
        if hasattr(model, 'predict_proba'):
            try:
                sample = X_scaled.iloc[sample_index:sample_index+1]
                proba = model.predict_proba(sample)[0]
                confidence = float(max(proba))
                uncertainty = float(1 - confidence)
            except:
                confidence = 0.75
                uncertainty = 0.25
        else:
            confidence = 0.75
            uncertainty = 0.25
        
        return {
            "model_id": model_id,
            "sample_index": sample_index,
            "confidence_score": confidence,
            "uncertainty_score": uncertainty,
            "reliability": "High" if confidence > 0.8 else "Medium" if confidence > 0.6 else "Low",
            "generated_at": datetime.now().isoformat(),
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in get_confidence_analysis: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
