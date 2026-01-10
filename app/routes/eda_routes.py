"""
API Routes - EDA and Insights Endpoints
"""

from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks
from pydantic import BaseModel, ConfigDict
from typing import Dict, Any, List, Optional
import pandas as pd
import io
from datetime import datetime

from app.services.data_service import DataIngestionService, DataService
from app.services.eda_service import EDAService
from app.services.eda_insights_service import EDAInsightsService
from app.config import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/api/v1/eda", tags=["EDA & Insights"])


# ==================== Pydantic Models ====================

class EDARequest(BaseModel):
    """Request for EDA analysis."""
    dataset_id: str
    include_clustering: bool = True
    include_risk_analysis: bool = True
    include_educational_analytics: bool = True


class EDAResponse(BaseModel):
    """Response for EDA analysis."""
    dataset_id: str
    analysis_timestamp: str
    dataset_shape: Dict[str, int]
    descriptive_stats: Dict[str, Dict[str, float]]
    distribution_analysis: Dict[str, Dict[str, Any]]
    correlation_analysis: Dict[str, Any]
    outlier_analysis: Dict[str, Any]
    missing_value_analysis: Dict[str, Any]
    student_segmentation: Optional[Dict[str, Any]]
    risk_group_analysis: Optional[Dict[str, Any]]
    educational_insights: Optional[Dict[str, Any]]
    data_quality_score: float
    
    # Pydantic v2 config
    model_config = ConfigDict(json_schema_extra={
        "example": {
            "dataset_id": "dataset_001",
            "analysis_timestamp": "2024-01-01T12:00:00",
            "dataset_shape": {"rows": 100, "columns": 12},
            "data_quality_score": 85.5,
        }
    })


class InsightsRequest(BaseModel):
    """Request for AI insights."""
    eda_results: Dict[str, Any]
    audience: str = "management"  # 'management', 'teacher', 'student'
    include_alerts: bool = True
    include_patterns: bool = True
    include_bias_analysis: bool = True


# ==================== Endpoints ====================

@router.post("/upload-and-analyze", response_model=Dict[str, Any])
async def upload_and_analyze(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = None,
):
    """
    Upload CSV and run comprehensive EDA analysis.
    
    - **file**: CSV file with student data
    - **Returns**: Dataset ID and EDA results
    """
    try:
        # Validate file
        if file.filename is None or file.size == 0:
            raise HTTPException(status_code=400, detail="File is empty or invalid")
        
        if not file.filename.endswith(('.csv', '.json')):
            raise HTTPException(status_code=400, detail="Only CSV and JSON files are supported")
        
        # Read file
        contents = await file.read()
        
        # Parse CSV
        try:
            if file.filename.endswith('.csv'):
                df = pd.read_csv(io.BytesIO(contents))
            else:
                df = pd.read_json(io.BytesIO(contents))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid file format: {str(e)}")
        
        if df.empty:
            raise HTTPException(status_code=400, detail="Dataset is empty")
        
        # Save to database
        dataset_id = DataService.save_dataset(
            filename=file.filename,
            data=df,
            description=f"Uploaded {file.filename} at {datetime.now().isoformat()}",
        )
        
        # Run EDA
        eda_service = EDAService()
        eda_results = eda_service.run_full_eda(df)
        
        logger.info(f"EDA completed for dataset {dataset_id}")
        
        return {
            "status": "success",
            "dataset_id": dataset_id,
            "filename": file.filename,
            "shape": {"rows": df.shape[0], "columns": df.shape[1]},
            "eda_summary": {
                "data_quality_score": eda_results.get("data_quality_score"),
                "columns_analyzed": len(eda_results.get("descriptive_stats", {})),
                "risk_groups_identified": eda_results.get("risk_group_analysis", {}).get("risk_distribution", {}),
            },
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in upload_and_analyze: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/analysis/{dataset_id}", response_model=EDAResponse)
async def get_eda_analysis(
    dataset_id: str,
    include_clustering: bool = True,
    include_risk_analysis: bool = True,
):
    """
    Retrieve comprehensive EDA analysis for a dataset.
    
    - **dataset_id**: ID of uploaded dataset
    - **Returns**: Full EDA results with all statistical analyses
    """
    try:
        # Retrieve dataset
        df = DataService.get_dataset(dataset_id)
        if df is None:
            raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found")
        
        # Run/retrieve EDA
        eda_service = EDAService()
        eda_results = eda_service.run_full_eda(df)
        
        return EDAResponse(
            dataset_id=dataset_id,
            analysis_timestamp=datetime.now().isoformat(),
            **eda_results,
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in get_eda_analysis: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/insights/{dataset_id}")
async def generate_insights(
    dataset_id: str,
    eda_results: Optional[Dict[str, Any]] = None,
    audience: str = "management",
    include_alerts: bool = True,
    include_patterns: bool = True,
    include_bias_analysis: bool = True,
):
    """
    Generate AI-powered insights from EDA results.
    
    - **dataset_id**: Dataset ID
    - **eda_results**: Optional EDA results (will retrieve if not provided)
    - **audience**: 'management', 'teacher', or 'student'
    - **Returns**: Executive summary, alerts, patterns, bias analysis
    """
    try:
        # Retrieve EDA if not provided
        if eda_results is None:
            df = DataService.get_dataset(dataset_id)
            if df is None:
                raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found")
            eda_service = EDAService()
            eda_results = eda_service.run_full_eda(df)
        
        # Generate insights
        insights_service = EDAInsightsService()
        
        response = {
            "dataset_id": dataset_id,
            "audience": audience,
            "generated_at": datetime.now().isoformat(),
        }
        
        # Executive summary
        if audience in ["management", "teacher"]:
            summary = insights_service.generate_executive_summary(eda_results) if audience == "management" else insights_service.generate_teacher_insights(eda_results)
            response["summary"] = summary
        
        # Data quality alerts
        if include_alerts:
            alerts = insights_service.detect_data_quality_alerts(eda_results)
            response["alerts"] = alerts
        
        # Hidden patterns
        if include_patterns:
            patterns = insights_service.detect_hidden_patterns(eda_results)
            response["patterns"] = patterns
        
        # Bias analysis
        if include_bias_analysis:
            bias = insights_service.generate_bias_analysis(eda_results)
            response["bias_analysis"] = bias
        
        logger.info(f"Insights generated for dataset {dataset_id}")
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in generate_insights: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/data-quality/{dataset_id}")
async def get_data_quality_report(dataset_id: str):
    """
    Get detailed data quality report.
    
    - **dataset_id**: Dataset ID
    - **Returns**: Data quality score, missing values, outliers, recommendations
    """
    try:
        df = DataService.get_dataset(dataset_id)
        if df is None:
            raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found")
        
        eda_service = EDAService()
        eda_results = eda_service.run_full_eda(df)
        
        return {
            "dataset_id": dataset_id,
            "data_quality_score": eda_results.get("data_quality_score"),
            "quality_level": "Excellent" if eda_results.get("data_quality_score", 0) >= 85 else "Good" if eda_results.get("data_quality_score", 0) >= 70 else "Fair" if eda_results.get("data_quality_score", 0) >= 50 else "Poor",
            "missing_values": eda_results.get("missing_value_analysis"),
            "outliers": eda_results.get("outlier_analysis"),
            "recommendations": [
                "Handle missing values with appropriate imputation" if eda_results.get("missing_value_analysis", {}).get("total_sparsity_percentage", 0) > 5 else None,
                "Investigate and treat outliers" if eda_results.get("outlier_analysis", {}).get("total_outlier_rows", 0) > 0 else None,
            ]
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in get_data_quality_report: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/correlation-analysis/{dataset_id}")
async def get_correlation_analysis(dataset_id: str):
    """
    Get detailed correlation analysis and multicollinearity assessment.
    
    - **dataset_id**: Dataset ID
    - **Returns**: Correlation matrix, high correlation pairs, VIF estimates
    """
    try:
        df = DataService.get_dataset(dataset_id)
        if df is None:
            raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found")
        
        eda_service = EDAService()
        eda_results = eda_service.run_full_eda(df)
        
        return {
            "dataset_id": dataset_id,
            "correlation_analysis": eda_results.get("correlation_analysis"),
            "multicollinearity_risk": eda_results.get("correlation_analysis", {}).get("multicollinearity_risk", "Low"),
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in get_correlation_analysis: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/risk-groups/{dataset_id}")
async def get_risk_groups(dataset_id: str):
    """
    Get student risk group analysis.
    
    - **dataset_id**: Dataset ID
    - **Returns**: Risk distribution, at-risk students, recommendations
    """
    try:
        df = DataService.get_dataset(dataset_id)
        if df is None:
            raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found")
        
        eda_service = EDAService()
        eda_results = eda_service.run_full_eda(df)
        
        return {
            "dataset_id": dataset_id,
            "risk_analysis": eda_results.get("risk_group_analysis"),
            "at_risk_percentage": (eda_results.get("risk_group_analysis", {}).get("at_risk_students", 0) / len(df) * 100) if len(df) > 0 else 0,
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in get_risk_groups: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/student-clustering/{dataset_id}")
async def get_student_clustering(dataset_id: str):
    """
    Get student segmentation/clustering results.
    
    - **dataset_id**: Dataset ID
    - **Returns**: Cluster assignments, cluster characteristics, centroids
    """
    try:
        df = DataService.get_dataset(dataset_id)
        if df is None:
            raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found")
        
        eda_service = EDAService()
        eda_results = eda_service.run_full_eda(df)
        
        return {
            "dataset_id": dataset_id,
            "clustering": eda_results.get("student_segmentation"),
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in get_student_clustering: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
