"""
API Routes - ML Model Endpoints
"""

from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import Dict, Any, List, Optional
import pandas as pd
from datetime import datetime

from app.ml.advanced_feature_engineering import AdvancedFeatureEngineering
from app.ml.advanced_ml_engine import AdvancedMLEngine
from app.services.data_service import DataService
from app.config import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/api/v1/models", tags=["ML Models"])


# ==================== Pydantic Models ====================

class TrainingRequest(BaseModel):
    """Request for model training."""
    dataset_id: str
    task_type: str  # 'regression' or 'classification'
    target_column: str
    test_size: float = 0.2
    enable_tuning: bool = True
    enable_ensemble: bool = True


class TrainingResponse(BaseModel):
    """Response for model training."""
    model_id: str
    dataset_id: str
    task_type: str
    status: str
    training_timestamp: str
    cv_results: Dict[str, Any]
    best_model: str
    metrics: Dict[str, float]


class PredictionRequest(BaseModel):
    """Request for predictions."""
    model_id: str
    sample_data: Dict[str, Any]


class PredictionResponse(BaseModel):
    """Response for predictions."""
    model_id: str
    prediction: float
    confidence_score: float
    prediction_timestamp: str


class HyperparameterTuningRequest(BaseModel):
    """Request for hyperparameter tuning."""
    dataset_id: str
    task_type: str
    target_column: str
    model_type: str  # 'random_forest', 'gradient_boosting', 'ridge', 'logistic_regression'


# ==================== Endpoints ====================

@router.post("/train", response_model=Dict[str, Any])
async def train_model(
    request: TrainingRequest,
    background_tasks: BackgroundTasks = None,
):
    """
    Train ML model with cross-validation and hyperparameter tuning.
    
    - **dataset_id**: ID of dataset to train on
    - **task_type**: 'regression' or 'classification'
    - **target_column**: Name of target column
    - **Returns**: Model ID and training results
    """
    try:
        # Retrieve dataset
        df = DataService.get_dataset(request.dataset_id)
        if df is None:
            raise HTTPException(status_code=404, detail=f"Dataset {request.dataset_id} not found")
        
        # Validate target column exists
        if request.target_column not in df.columns:
            raise HTTPException(
                status_code=400, 
                detail=f"Target column '{request.target_column}' not found in dataset. Available columns: {list(df.columns)}"
            )
        
        # Feature engineering
        fe_service = AdvancedFeatureEngineering()
        X_engineered = fe_service.automated_feature_engineering(df)
        
        X_selected = fe_service.automated_feature_selection(
            X_engineered, 
            df[request.target_column],
            task_type=request.task_type
        )
        
        X_preprocessed = fe_service.create_preprocessing_pipeline(
            X_selected,
            df[request.target_column],
            task_type=request.task_type
        )
        
        y = df[request.target_column]
        
        # Train with cross-validation
        ml_engine = AdvancedMLEngine()
        cv_results = ml_engine.train_with_cross_validation(
            X_preprocessed,
            y,
            task_type=request.task_type
        )
        
        # Hyperparameter tuning
        tuning_results = {}
        if request.enable_tuning:
            tuning_results = ml_engine.hyperparameter_tuning(
                X_preprocessed,
                y,
                task_type=request.task_type
            )
        
        # Model comparison
        comparison_results = ml_engine.model_comparison(
            X_preprocessed,
            y,
            task_type=request.task_type
        )
        
        # Generate model ID
        model_id = f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Save model info
        DataService.save_model_version(
            model_id=model_id,
            dataset_id=request.dataset_id,
            model_type=request.task_type,
            metrics=comparison_results.get("best_score", 0),
            hyperparameters=tuning_results.get("best_parameters", {}),
        )
        
        logger.info(f"Model training completed: {model_id}")
        
        return {
            "status": "success",
            "model_id": model_id,
            "dataset_id": request.dataset_id,
            "task_type": request.task_type,
            "training_timestamp": datetime.now().isoformat(),
            "cv_results": cv_results,
            "tuning_results": tuning_results,
            "comparison_results": comparison_results,
            "best_model": comparison_results.get("best_model"),
            "best_score": comparison_results.get("best_score"),
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in train_model: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/cross-validation/{dataset_id}/{task_type}")
async def get_cv_results(dataset_id: str, task_type: str):
    """
    Get cross-validation results for a dataset.
    
    - **dataset_id**: Dataset ID
    - **task_type**: 'regression' or 'classification'
    - **Returns**: CV metrics, fold results, model comparisons
    """
    try:
        df = DataService.get_dataset(dataset_id)
        if df is None:
            raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found")
        
        # Determine target column (inference)
        target_col = df.columns[-1]  # Last column is typically target
        
        # Feature engineering
        fe_service = AdvancedFeatureEngineering()
        X_preprocessed = fe_service.create_preprocessing_pipeline(
            df.iloc[:, :-1],
            df[target_col],
            task_type=task_type
        )
        
        # CV analysis
        ml_engine = AdvancedMLEngine()
        cv_results = ml_engine.train_with_cross_validation(
            X_preprocessed,
            df[target_col],
            task_type=task_type
        )
        
        return {
            "dataset_id": dataset_id,
            "task_type": task_type,
            "cv_results": cv_results,
            "generated_at": datetime.now().isoformat(),
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in get_cv_results: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/hyperparameter-tuning")
async def run_hyperparameter_tuning(request: HyperparameterTuningRequest):
    """
    Run hyperparameter tuning for a specific model.
    
    - **dataset_id**: Dataset ID
    - **task_type**: 'regression' or 'classification'
    - **target_column**: Target column name
    - **model_type**: 'random_forest', 'gradient_boosting', 'ridge', 'logistic_regression'
    - **Returns**: Best parameters, best score, grid search results
    """
    try:
        df = DataService.get_dataset(request.dataset_id)
        if df is None:
            raise HTTPException(status_code=404, detail=f"Dataset {request.dataset_id} not found")
        
        # Feature engineering
        fe_service = AdvancedFeatureEngineering()
        X_preprocessed = fe_service.create_preprocessing_pipeline(
            df.iloc[:, :-1],
            df[request.target_column],
            task_type=request.task_type
        )
        
        y = df[request.target_column]
        
        # Hyperparameter tuning
        ml_engine = AdvancedMLEngine()
        tuning_results = ml_engine.hyperparameter_tuning(
            X_preprocessed,
            y,
            task_type=request.task_type,
            model_type=request.model_type
        )
        
        return {
            "dataset_id": request.dataset_id,
            "model_type": request.model_type,
            "task_type": request.task_type,
            "tuning_results": tuning_results,
            "generated_at": datetime.now().isoformat(),
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in run_hyperparameter_tuning: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/comparison/{dataset_id}/{task_type}")
async def get_model_comparison(dataset_id: str, task_type: str):
    """
    Get model comparison results.
    
    - **dataset_id**: Dataset ID
    - **task_type**: 'regression' or 'classification'
    - **Returns**: All models with metrics, best model, recommendations
    """
    try:
        df = DataService.get_dataset(dataset_id)
        if df is None:
            raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found")
        
        target_col = df.columns[-1]
        
        # Feature engineering
        fe_service = AdvancedFeatureEngineering()
        X_preprocessed = fe_service.create_preprocessing_pipeline(
            df.iloc[:, :-1],
            df[target_col],
            task_type=task_type
        )
        
        # Model comparison
        ml_engine = AdvancedMLEngine()
        comparison_results = ml_engine.model_comparison(
            X_preprocessed,
            df[target_col],
            task_type=task_type
        )
        
        return {
            "dataset_id": dataset_id,
            "task_type": task_type,
            "comparison_results": comparison_results,
            "generated_at": datetime.now().isoformat(),
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in get_model_comparison: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/ensemble/{dataset_id}/{task_type}")
async def get_ensemble_model(dataset_id: str, task_type: str):
    """
    Get ensemble model results (Voting Classifier/Regressor).
    
    - **dataset_id**: Dataset ID
    - **task_type**: 'regression' or 'classification'
    - **Returns**: Ensemble metrics, constituent models, weighted predictions
    """
    try:
        df = DataService.get_dataset(dataset_id)
        if df is None:
            raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found")
        
        target_col = df.columns[-1]
        
        # Feature engineering
        fe_service = AdvancedFeatureEngineering()
        X_preprocessed = fe_service.create_preprocessing_pipeline(
            df.iloc[:, :-1],
            df[target_col],
            task_type=task_type
        )
        
        # Ensemble training
        ml_engine = AdvancedMLEngine()
        ensemble_results = ml_engine.train_ensemble_model(
            X_preprocessed,
            df[target_col],
            task_type=task_type
        )
        
        return {
            "dataset_id": dataset_id,
            "task_type": task_type,
            "ensemble_results": ensemble_results,
            "generated_at": datetime.now().isoformat(),
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in get_ensemble_model: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/feature-importance/{dataset_id}")
async def get_feature_importance(dataset_id: str, task_type: str = "regression"):
    """
    Get comprehensive feature importance analysis.
    
    - **dataset_id**: Dataset ID
    - **task_type**: 'regression' or 'classification'
    - **Returns**: Tree-based, permutation, correlation, mutual information importance
    """
    try:
        df = DataService.get_dataset(dataset_id)
        if df is None:
            raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found")
        
        target_col = df.columns[-1]
        
        # Feature engineering
        fe_service = AdvancedFeatureEngineering()
        X_preprocessed = fe_service.create_preprocessing_pipeline(
            df.iloc[:, :-1],
            df[target_col],
            task_type=task_type
        )
        
        # Feature importance
        importance_results = fe_service.compute_feature_importance(
            X_preprocessed,
            df[target_col],
            task_type=task_type
        )
        
        return {
            "dataset_id": dataset_id,
            "task_type": task_type,
            "feature_importance": importance_results,
            "generated_at": datetime.now().isoformat(),
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in get_feature_importance: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/model-info/{model_id}")
async def get_model_info(model_id: str):
    """
    Get detailed information about a trained model.
    
    - **model_id**: Model ID
    - **Returns**: Model metadata, hyperparameters, performance metrics
    """
    try:
        model_info = DataService.get_model_info(model_id)
        if model_info is None:
            raise HTTPException(status_code=404, detail=f"Model {model_id} not found")
        
        return model_info
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in get_model_info: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
