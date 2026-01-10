from fastapi import APIRouter, Depends, UploadFile, File, HTTPException, status
from sqlalchemy.orm import Session
from app.database.connection import get_db
from app.services.data_service import data_ingestion_service
from app.config import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/upload", tags=["Data Ingestion"])


@router.post("/", status_code=status.HTTP_201_CREATED)
async def upload_dataset(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """Upload a CSV or JSON dataset for training."""
    try:
        result = data_ingestion_service.ingest_dataset(file, db)
        return {
            "dataset_id": result["dataset_id"],
            "rows": result["rows"],
            "columns": result["columns"],
            "schema": result["schema"],
        }
    except ValueError as exc:
        logger.error("Validation error during upload: %s", exc)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        logger.error("Unexpected error during upload: %s", exc)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Error processing dataset")
