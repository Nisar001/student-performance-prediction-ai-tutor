from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app.database.connection import get_db
from app.database.repositories import TrainingJobRepository, DatasetRepository
from app.tasks.training_tasks import train_models_task
from app.config import get_logger
from datetime import datetime

logger = get_logger(__name__)
router = APIRouter(prefix="/train", tags=["Training"])


@router.post("/", status_code=status.HTTP_202_ACCEPTED)
async def trigger_training(dataset_id: str | None = None, db: Session = Depends(get_db)):
    """Trigger background training using the latest or specified dataset."""
    if dataset_id:
        dataset = DatasetRepository.get_by_id(db, dataset_id)
        if not dataset:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found")
    else:
        dataset = DatasetRepository.get_latest(db)

    job = TrainingJobRepository.create(db, {
        "dataset_id": dataset.id if dataset else None,
        "status": "pending",
        "job_type": "train",
    })

    train_models_task.delay(job.id, dataset.id if dataset else None)
    logger.info("Training job %s enqueued", job.id)
    return {"job_id": job.id, "status": job.status, "dataset_id": job.dataset_id}


@router.get("/status/{job_id}")
async def get_training_status(job_id: str, db: Session = Depends(get_db)):
    """Check the status of a background training job."""
    job = TrainingJobRepository.get_by_id(db, job_id)
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")

    return {
        "job_id": job.id,
        "status": job.status,
        "metrics": job.metrics and job.metrics,
        "error_message": job.error_message,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
        "completed_at": job.completed_at,
    }
