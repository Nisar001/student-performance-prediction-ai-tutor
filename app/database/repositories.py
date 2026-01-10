from sqlalchemy.orm import Session
from app.database.models import Student, PredictionHistory, AIChatHistory, DatasetUpload, TrainingJob, ModelVersion
from datetime import datetime
from typing import List, Optional
import json


class StudentRepository:
    """Repository for student data access."""
    
    @staticmethod
    def create(db: Session, student_data: dict) -> Student:
        """Create a new student."""
        student = Student(**student_data)
        db.add(student)
        db.commit()
        db.refresh(student)
        return student
    
    @staticmethod
    def get_by_id(db: Session, student_id: str) -> Optional[Student]:
        """Get student by ID."""
        return db.query(Student).filter(Student.id == student_id).first()
    
    @staticmethod
    def get_by_email(db: Session, email: str) -> Optional[Student]:
        """Get student by email."""
        return db.query(Student).filter(Student.email == email).first()
    
    @staticmethod
    def get_all_active(db: Session, skip: int = 0, limit: int = 100) -> List[Student]:
        """Get all active students."""
        return db.query(Student).filter(Student.is_active == True).offset(skip).limit(limit).all()
    
    @staticmethod
    def update(db: Session, student_id: str, student_data: dict) -> Optional[Student]:
        """Update student information."""
        student = StudentRepository.get_by_id(db, student_id)
        if not student:
            return None
        
        for key, value in student_data.items():
            if hasattr(student, key) and key != "id":
                setattr(student, key, value)
        
        student.updated_at = datetime.utcnow()
        db.commit()
        db.refresh(student)
        return student
    
    @staticmethod
    def delete(db: Session, student_id: str) -> bool:
        """Soft delete a student."""
        student = StudentRepository.get_by_id(db, student_id)
        if not student:
            return False
        
        student.is_active = False
        db.commit()
        return True
    
    @staticmethod
    def count_active(db: Session) -> int:
        """Count active students."""
        return db.query(Student).filter(Student.is_active == True).count()


class PredictionHistoryRepository:
    """Repository for prediction history."""
    
    @staticmethod
    def create(db: Session, prediction_data: dict) -> PredictionHistory:
        """Create prediction history record."""
        # Convert input_data dict to JSON string if needed
        if isinstance(prediction_data.get("input_data"), dict):
            prediction_data["input_data"] = json.dumps(prediction_data["input_data"])
        
        prediction = PredictionHistory(**prediction_data)
        db.add(prediction)
        db.commit()
        db.refresh(prediction)
        return prediction
    
    @staticmethod
    def get_by_student(db: Session, student_id: str, limit: int = 10) -> List[PredictionHistory]:
        """Get prediction history for a student."""
        return db.query(PredictionHistory).filter(
            PredictionHistory.student_id == student_id
        ).order_by(PredictionHistory.created_at.desc()).limit(limit).all()
    
    @staticmethod
    def get_latest_by_student(db: Session, student_id: str) -> Optional[PredictionHistory]:
        """Get latest prediction for a student."""
        return db.query(PredictionHistory).filter(
            PredictionHistory.student_id == student_id
        ).order_by(PredictionHistory.created_at.desc()).first()


class AIChatHistoryRepository:
    """Repository for AI chat history."""
    
    @staticmethod
    def create(db: Session, chat_data: dict) -> AIChatHistory:
        """Create chat history record."""
        # Convert context_data dict to JSON string if needed
        if isinstance(chat_data.get("context_data"), dict):
            chat_data["context_data"] = json.dumps(chat_data["context_data"])
        
        chat = AIChatHistory(**chat_data)
        db.add(chat)
        db.commit()
        db.refresh(chat)
        return chat
    
    @staticmethod
    def get_by_student(db: Session, student_id: str, limit: int = 50) -> List[AIChatHistory]:
        """Get chat history for a student."""
        return db.query(AIChatHistory).filter(
            AIChatHistory.student_id == student_id
        ).order_by(AIChatHistory.created_at.desc()).limit(limit).all()


class DatasetRepository:
    """Repository for dataset uploads."""

    @staticmethod
    def create(db: Session, data: dict) -> DatasetUpload:
        dataset = DatasetUpload(**data)
        db.add(dataset)
        db.commit()
        db.refresh(dataset)
        return dataset

    @staticmethod
    def get_latest(db: Session) -> DatasetUpload:
        return db.query(DatasetUpload).order_by(DatasetUpload.created_at.desc()).first()

    @staticmethod
    def get_by_id(db: Session, dataset_id: str) -> Optional[DatasetUpload]:
        return db.query(DatasetUpload).filter(DatasetUpload.id == dataset_id).first()


class TrainingJobRepository:
    """Repository for training jobs."""

    @staticmethod
    def create(db: Session, data: dict) -> TrainingJob:
        job = TrainingJob(**data)
        db.add(job)
        db.commit()
        db.refresh(job)
        return job

    @staticmethod
    def update_status(db: Session, job_id: str, status: str, metrics: dict = None, error_message: str = None):
        job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
        if not job:
            return None
        job.status = status
        if metrics is not None:
            job.metrics = json.dumps(metrics)
        if error_message:
            job.error_message = error_message
        if status == "completed":
            job.completed_at = datetime.utcnow()
        job.updated_at = datetime.utcnow()
        db.commit()
        db.refresh(job)
        return job

    @staticmethod
    def get_by_id(db: Session, job_id: str) -> Optional[TrainingJob]:
        return db.query(TrainingJob).filter(TrainingJob.id == job_id).first()


class ModelRegistryRepository:
    """Repository for model registry entries."""

    @staticmethod
    def create(db: Session, data: dict) -> ModelVersion:
        entry = ModelVersion(**data)
        db.add(entry)
        db.commit()
        db.refresh(entry)
        return entry

    @staticmethod
    def get_latest(db: Session, model_type: str) -> Optional[ModelVersion]:
        return db.query(ModelVersion).filter(ModelVersion.model_type == model_type).order_by(ModelVersion.created_at.desc()).first()
