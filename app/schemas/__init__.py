from pydantic import BaseModel, EmailStr, Field, ConfigDict
from typing import Optional, List
from datetime import datetime


class StudentBase(BaseModel):
    """Base student schema."""
    name: str = Field(..., min_length=1, max_length=255)
    email: EmailStr
    grade_level: int = Field(..., ge=1, le=12)
    attendance_rate: float = Field(default=0.0, ge=0.0, le=100.0)
    study_hours_per_week: float = Field(default=0.0, ge=0.0)
    previous_score: float = Field(default=0.0, ge=0.0, le=100.0)
    class_participation: float = Field(default=0.0, ge=0.0, le=100.0)
    assignment_completion: float = Field(default=0.0, ge=0.0, le=100.0)
    behavioral_score: float = Field(default=0.0, ge=0.0, le=100.0)
    sleep_hours: float = Field(default=0.0, ge=0.0, le=24.0)
    practice_tests_completed: int = Field(default=0, ge=0)


class StudentCreate(StudentBase):
    """Schema for creating a student."""
    pass


class StudentUpdate(BaseModel):
    """Schema for updating a student."""
    name: Optional[str] = Field(None, min_length=1, max_length=255)
    email: Optional[EmailStr] = None
    grade_level: Optional[int] = Field(None, ge=1, le=12)
    attendance_rate: Optional[float] = Field(None, ge=0.0, le=100.0)
    study_hours_per_week: Optional[float] = Field(None, ge=0.0)
    previous_score: Optional[float] = Field(None, ge=0.0, le=100.0)
    class_participation: Optional[float] = Field(None, ge=0.0, le=100.0)
    assignment_completion: Optional[float] = Field(None, ge=0.0, le=100.0)
    behavioral_score: Optional[float] = Field(None, ge=0.0, le=100.0)
    sleep_hours: Optional[float] = Field(None, ge=0.0, le=24.0)
    practice_tests_completed: Optional[int] = Field(None, ge=0)


class StudentResponse(StudentBase):
    """Schema for returning student data."""
    id: str
    created_at: datetime
    updated_at: datetime
    is_active: bool
    
    # Pydantic v2 config
    model_config = ConfigDict(from_attributes=True)


class PredictionRequest(BaseModel):
    """Schema for prediction request."""
    student_id: str


class PredictionResponse(BaseModel):
    """Schema for prediction response."""
    student_id: str
    predicted_score: float
    predicted_risk_level: str
    confidence_score: float
    message: str
    pass_fail: Optional[str] = None
    pass_fail_probability: Optional[float] = None
    improvement_probability: Optional[float] = None


class AnalyticsResponse(BaseModel):
    """Schema for analytics response."""
    student_id: str
    average_score: float
    score_trend: str  # increasing, decreasing, stable
    weak_subjects: List[str]
    strong_areas: List[str]
    recommendation: str


class AIChatRequest(BaseModel):
    """Schema for AI chat request."""
    student_id: str
    message: str


class AIChatResponse(BaseModel):
    """Schema for AI chat response."""
    student_id: str
    user_message: str
    ai_response: str
    timestamp: datetime


class HealthCheckResponse(BaseModel):
    """Schema for health check response."""
    status: str
    message: str
    version: str


class ErrorResponse(BaseModel):
    """Schema for error response."""
    error: str
    detail: str
    timestamp: datetime


class DatasetUploadResponse(BaseModel):
    """Schema for dataset upload result."""
    dataset_id: str
    rows: int
    columns: int
    schema_info: dict = Field(..., alias="schema")
    
    # Pydantic v2 config
    model_config = ConfigDict(populate_by_name=True)


class TrainingJobStatus(BaseModel):
    """Schema for training job status."""
    job_id: str
    status: str
    metrics: Optional[str] = None
    error_message: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    completed_at: Optional[datetime] = None


class ReportResponse(BaseModel):
    """Schema for student performance report."""
    student_id: str
    predicted_score: float
    predicted_risk_level: str
    pass_fail: Optional[str] = None
    pass_fail_probability: Optional[float] = None
    improvement_probability: Optional[float] = None
    analytics: AnalyticsResponse
    tutor_advice: Optional[str] = None
