from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional
import os
from pathlib import Path


class Settings(BaseSettings):
    """Application configuration settings."""
    
    # Database Configuration
    database_url: str = "sqlite:///./student_ai_tutor.db"
    
    # API Configuration
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_debug: bool = True
    api_title: str = "Student AI Tutor API"
    api_version: str = "1.0.0"
    
    # Google Gemini API
    gemini_api_key: str = ""

    # Redis / Celery
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"
    celery_task_timeout: int = 600
    
    # ML Configuration
    ml_model_path: str = "./models/saved_models"
    model_registry_path: str = "./models/registry"
    dataset_upload_path: str = "./data/uploads"
    reports_path: str = "./data/reports"
    random_seed: int = 42
    test_size: float = 0.2
    validation_size: float = 0.1
    feature_scaler_type: str = "standard"
    pass_fail_threshold: float = 60.0
    improvement_target_delta: float = 10.0
    
    # Logging
    log_level: str = "INFO"
    log_file: str = "./logs/app.log"
    
    # Feature names (must match training)
    feature_names: list = [
        "attendance_rate",
        "study_hours_per_week",
        "previous_score",
        "class_participation",
        "assignment_completion",
        "behavioral_score",
        "sleep_hours",
        "practice_tests_completed"
    ]
    
    # Pydantic v2 config
    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False)
    
    @property
    def is_postgres(self) -> bool:
        """Check if using PostgreSQL."""
        return "postgresql" in self.database_url
    
    @property
    def model_regression_path(self) -> str:
        """Path to regression model."""
        return os.path.join(self.ml_model_path, "regression_model.pkl")
    
    @property
    def model_classification_path(self) -> str:
        """Path to classification model."""
        return os.path.join(self.ml_model_path, "classification_model.pkl")

    @property
    def model_pass_fail_path(self) -> str:
        """Path to pass/fail classifier."""
        return os.path.join(self.ml_model_path, "pass_fail_model.pkl")

    @property
    def model_improvement_path(self) -> str:
        """Path to improvement probability model."""
        return os.path.join(self.ml_model_path, "improvement_model.pkl")
    
    @property
    def scaler_path(self) -> str:
        """Path to feature scaler."""
        return os.path.join(self.ml_model_path, "scaler.pkl")
    
    @property
    def encoder_path(self) -> str:
        """Path to label encoder."""
        return os.path.join(self.ml_model_path, "label_encoder.pkl")


# Create global settings instance
settings = Settings()
