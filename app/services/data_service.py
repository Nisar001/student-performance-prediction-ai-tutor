import os
import json
import pandas as pd
import numpy as np
from typing import Dict, Any
from datetime import datetime
from fastapi import UploadFile
from app.config import settings, get_logger
from app.database.repositories import DatasetRepository

logger = get_logger(__name__)


class DataIngestionService:
    """Handle dataset uploads, validation, and schema inference."""

    SUPPORTED_TYPES = {"text/csv": "csv", "application/json": "json", "text/json": "json"}

    @staticmethod
    def _to_serializable(value: Any) -> Any:
        """Normalize numpy/pandas scalars to built-in Python types for JSON safety."""
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return None
        if isinstance(value, (pd.Timestamp, pd.Timedelta)):
            return value.isoformat()
        if isinstance(value, np.generic):
            return value.item()
        return value

    @staticmethod
    def _ensure_directories():
        os.makedirs(settings.dataset_upload_path, exist_ok=True)

    @staticmethod
    def _save_file(upload_file: UploadFile) -> str:
        DataIngestionService._ensure_directories()
        file_ext = "csv" if upload_file.filename.endswith(".csv") else "json"
        safe_name = upload_file.filename.replace(" ", "_")
        stored_path = os.path.join(settings.dataset_upload_path, safe_name)
        with open(stored_path, "wb") as out_file:
            out_file.write(upload_file.file.read())
        return stored_path

    @staticmethod
    def _infer_schema(df: pd.DataFrame) -> Dict[str, Any]:
        schema = {}
        for col in df.columns:
            col_dtype = str(df[col].dtype)
            missing = int(df[col].isna().sum())
            sample_raw = df[col].dropna().iloc[0] if not df[col].dropna().empty else None
            sample = DataIngestionService._to_serializable(sample_raw)
            schema[col] = {
                "dtype": col_dtype,
                "missing": missing,
                "sample": sample,
            }
        return schema

    @staticmethod
    def _clean_data(df: pd.DataFrame) -> pd.DataFrame:
        cleaned = df.copy()
        for col in cleaned.columns:
            if pd.api.types.is_numeric_dtype(cleaned[col]):
                cleaned[col] = cleaned[col].fillna(cleaned[col].median())
            else:
                if not cleaned[col].mode().empty:
                    cleaned[col] = cleaned[col].fillna(cleaned[col].mode().iloc[0])
                else:
                    cleaned[col] = cleaned[col].fillna("")
        return cleaned

    @staticmethod
    def ingest_dataset(upload_file: UploadFile, db) -> Dict[str, Any]:
        if upload_file.content_type not in DataIngestionService.SUPPORTED_TYPES:
            raise ValueError("Unsupported file type. Please upload CSV or JSON.")

        file_type = DataIngestionService.SUPPORTED_TYPES[upload_file.content_type]
        stored_path = DataIngestionService._save_file(upload_file)

        if file_type == "csv":
            df = pd.read_csv(stored_path)
        else:
            df = pd.read_json(stored_path)

        df = DataIngestionService._clean_data(df)
        schema = DataIngestionService._infer_schema(df)

        dataset = DatasetRepository.create(db, {
            "filename": upload_file.filename,
            "stored_path": stored_path,
            "file_type": file_type,
            "schema": json.dumps(schema),
            "row_count": int(df.shape[0]),
            "column_count": int(df.shape[1]),
        })

        logger.info("Dataset %s ingested with %d rows and %d columns", dataset.id, dataset.row_count, dataset.column_count)

        return {
            "dataset_id": dataset.id,
            "rows": dataset.row_count,
            "columns": dataset.column_count,
            "schema": schema,
        }


data_ingestion_service = DataIngestionService()

# ==================== Additional data handling methods ====================

class DataService:
    """Wrapper service for dataset and model operations."""
    
    _datasets = {}  # In-memory storage for datasets
    _models = {}    # In-memory storage for models
    _model_info = {}  # In-memory storage for model metadata
    
    @staticmethod
    def save_dataset(filename: str, data, description: str = None) -> str:
        """Save dataset to storage and return dataset_id."""
        import uuid
        dataset_id = str(uuid.uuid4())
        
        # Store metadata
        DataService._datasets[dataset_id] = {
            "filename": filename,
            "data": data,
            "description": description,
        }
        
        logger.info(f"Dataset {dataset_id} saved: {filename}")
        return dataset_id
    
    @staticmethod
    def get_dataset(dataset_id: str):
        """Retrieve dataset by ID."""
        if dataset_id not in DataService._datasets:
            logger.warning(f"Dataset {dataset_id} not found")
            return None
        
        return DataService._datasets[dataset_id].get("data")
    
    @staticmethod
    def delete_dataset(dataset_id: str) -> bool:
        """Delete dataset from storage."""
        if dataset_id in DataService._datasets:
            del DataService._datasets[dataset_id]
            logger.info(f"Dataset {dataset_id} deleted")
            return True
        return False
    
    @staticmethod
    def save_model(model_id: str, model, model_type: str = "regression") -> str:
        """Save model to storage and return model_id."""
        DataService._models[model_id] = {
            "model": model,
            "model_type": model_type,
            "created_at": datetime.utcnow().isoformat(),
        }
        
        logger.info(f"Model {model_id} saved with type {model_type}")
        return model_id
    
    @staticmethod
    def get_model(model_id: str):
        """Retrieve model by ID."""
        if model_id not in DataService._models:
            logger.warning(f"Model {model_id} not found")
            return None
        
        return DataService._models[model_id].get("model")
    
    @staticmethod
    def delete_model(model_id: str) -> bool:
        """Delete model from storage."""
        if model_id in DataService._models:
            del DataService._models[model_id]
            if model_id in DataService._model_info:
                del DataService._model_info[model_id]
            logger.info(f"Model {model_id} deleted")
            return True
        return False
    
    @staticmethod
    def save_model_version(
        model_id: str,
        dataset_id: str,
        model_type: str = "regression",
        metrics: Dict[str, Any] = None,
        hyperparameters: Dict[str, Any] = None,
    ) -> str:
        """Save model metadata/version information."""
        DataService._model_info[model_id] = {
            "model_id": model_id,
            "dataset_id": dataset_id,
            "model_type": model_type,
            "metrics": metrics or {},
            "hyperparameters": hyperparameters or {},
            "created_at": datetime.utcnow().isoformat(),
        }
        
        logger.info(f"Model version {model_id} saved for dataset {dataset_id}")
        return model_id
    
    @staticmethod
    def get_model_info(model_id: str) -> Dict[str, Any]:
        """Retrieve model metadata by ID."""
        if model_id not in DataService._model_info:
            logger.warning(f"Model info {model_id} not found")
            return None
        
        return DataService._model_info[model_id]
    
    @staticmethod
    def list_models() -> Dict[str, Dict[str, Any]]:
        """List all stored models."""
        return dict(DataService._model_info)
    
    @staticmethod
    def list_datasets() -> Dict[str, str]:
        """List all stored datasets."""
        return {k: v.get("filename", "Unknown") for k, v in DataService._datasets.items()}