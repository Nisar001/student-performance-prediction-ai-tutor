import json
import pandas as pd
from celery import shared_task
from sqlalchemy.orm import Session
from app.celery_app import celery_app
from app.database.connection import SessionLocal
from app.database.repositories import DatasetRepository, TrainingJobRepository, ModelRegistryRepository
from app.ml.training import model_trainer
from app.config import get_logger, settings

logger = get_logger(__name__)


def _get_db() -> Session:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@celery_app.task(name="train_models_task")
def train_models_task(job_id: str, dataset_id: str = None):
    """Background task to train models using uploaded dataset or synthetic fallback."""
    db_gen = _get_db()
    db = next(db_gen)
    try:
        TrainingJobRepository.update_status(db, job_id, status="running")

        df = None
        if dataset_id:
            dataset = DatasetRepository.get_by_id(db, dataset_id)
            if dataset:
                try:
                    if dataset.file_type == "csv":
                        df = pd.read_csv(dataset.stored_path)
                    elif dataset.file_type == "json":
                        df = pd.read_json(dataset.stored_path)
                except Exception as exc:
                    logger.error(f"Failed to load dataset {dataset_id}: {exc}")

        metrics = model_trainer.train(df)

        # Persist registry entries
        ModelRegistryRepository.create(db, {
            "model_type": "regression",
            "version": metrics.get("version", "1.0.0"),
            "path": settings.model_regression_path,
            "metrics": json.dumps(metrics.get("regression", {}))
        })
        ModelRegistryRepository.create(db, {
            "model_type": "risk_classifier",
            "version": metrics.get("version", "1.0.0"),
            "path": settings.model_classification_path,
            "metrics": json.dumps(metrics.get("classification", {}))
        })
        if metrics.get("pass_fail"):
            ModelRegistryRepository.create(db, {
                "model_type": "pass_fail",
                "version": metrics.get("version", "1.0.0"),
                "path": settings.model_pass_fail_path,
                "metrics": json.dumps(metrics.get("pass_fail", {}))
            })
        if metrics.get("improvement"):
            ModelRegistryRepository.create(db, {
                "model_type": "improvement",
                "version": metrics.get("version", "1.0.0"),
                "path": settings.model_improvement_path,
                "metrics": json.dumps(metrics.get("improvement", {}))
            })

        TrainingJobRepository.update_status(db, job_id, status="completed", metrics=metrics)
        logger.info(f"Training job {job_id} completed")
    except Exception as exc:
        logger.error(f"Training job {job_id} failed: {exc}")
        TrainingJobRepository.update_status(db, job_id, status="failed", error_message=str(exc))
        raise
    finally:
        try:
            next(db_gen)
        except StopIteration:
            pass
