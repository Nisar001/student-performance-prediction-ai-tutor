from sqlalchemy import Column, Integer, String, Float, DateTime, Boolean, Text
from sqlalchemy.orm import declarative_base
from datetime import datetime, UTC
import uuid

Base = declarative_base()


class Student(Base):
    """Student model for storing student information."""
    
    __tablename__ = "students"
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String(255), nullable=False, index=True)
    email = Column(String(255), nullable=False, unique=True, index=True)
    grade_level = Column(Integer, nullable=False)  # 1-12
    
    # Academic features
    attendance_rate = Column(Float, nullable=False, default=0.0)  # 0-100
    study_hours_per_week = Column(Float, nullable=False, default=0.0)
    previous_score = Column(Float, nullable=False, default=0.0)  # 0-100
    class_participation = Column(Float, nullable=False, default=0.0)  # 0-100
    assignment_completion = Column(Float, nullable=False, default=0.0)  # 0-100
    
    # Behavioral features
    behavioral_score = Column(Float, nullable=False, default=0.0)  # 0-100
    sleep_hours = Column(Float, nullable=False, default=0.0)  # hours per day
    practice_tests_completed = Column(Integer, nullable=False, default=0)
    
    # Metadata
    created_at = Column(DateTime, default=lambda: datetime.now(UTC), nullable=False)
    updated_at = Column(DateTime, default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC))
    is_active = Column(Boolean, default=True)


class PredictionHistory(Base):
    """Store prediction history for tracking model performance."""
    
    __tablename__ = "prediction_history"
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    student_id = Column(String, nullable=False, index=True)
    
    # Predictions
    predicted_score = Column(Float, nullable=False)
    predicted_risk_level = Column(String(20), nullable=False)  # low, medium, high
    confidence_score = Column(Float, nullable=False)  # 0-1
    
    # Input features
    input_data = Column(Text, nullable=False)  # JSON string of input features
    
    # Model metadata
    model_version = Column(String(50), nullable=False, default="1.0.0")
    
    # Timestamp
    created_at = Column(DateTime, default=lambda: datetime.now(UTC), nullable=False)


class AIChatHistory(Base):
    """Store AI tutor chat history."""
    
    __tablename__ = "ai_chat_history"
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    student_id = Column(String, nullable=False, index=True)
    
    # Chat messages
    user_message = Column(Text, nullable=False)
    ai_response = Column(Text, nullable=False)
    
    # Context
    context_data = Column(Text, nullable=False)  # JSON string
    
    # Metadata
    created_at = Column(DateTime, default=lambda: datetime.now(UTC), nullable=False)
    is_helpful = Column(Boolean, nullable=True)  # User feedback


class DatasetUpload(Base):
    """Track uploaded datasets and inferred schema."""

    __tablename__ = "dataset_uploads"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    filename = Column(String(255), nullable=False)
    stored_path = Column(String(500), nullable=False)
    file_type = Column(String(50), nullable=False)  # csv or json
    schema = Column(Text, nullable=False)  # JSON schema description
    row_count = Column(Integer, nullable=False, default=0)
    column_count = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime, default=lambda: datetime.now(UTC), nullable=False)


class TrainingJob(Base):
    """Track background training jobs."""

    __tablename__ = "training_jobs"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    dataset_id = Column(String, nullable=True, index=True)
    status = Column(String(50), nullable=False, default="pending")  # pending, running, failed, completed
    job_type = Column(String(50), nullable=False, default="train")
    metrics = Column(Text, nullable=True)  # JSON metrics
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(UTC), nullable=False)
    updated_at = Column(DateTime, default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC))
    completed_at = Column(DateTime, nullable=True)


class ModelVersion(Base):
    """Model registry entry for versioned artifacts."""

    __tablename__ = "model_versions"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    model_type = Column(String(50), nullable=False)  # regression, risk_classifier, pass_fail, improvement
    version = Column(String(50), nullable=False)
    path = Column(String(500), nullable=False)
    metrics = Column(Text, nullable=True)  # JSON metrics
    created_at = Column(DateTime, default=lambda: datetime.now(UTC), nullable=False)
