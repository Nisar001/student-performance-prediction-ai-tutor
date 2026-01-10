from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from app.database.connection import get_db
from app.database.repositories import StudentRepository
from app.schemas import StudentCreate, StudentUpdate, StudentResponse
from app.config import get_logger
from typing import List

logger = get_logger(__name__)
router = APIRouter(prefix="/students", tags=["Students"])


@router.post("/", response_model=StudentResponse, status_code=status.HTTP_201_CREATED)
async def create_student(
    student: StudentCreate,
    db: Session = Depends(get_db)
):
    """Create a new student."""
    # Check if student already exists
    existing = StudentRepository.get_by_email(db, student.email)
    if existing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Student with email {student.email} already exists"
        )
    
    try:
        created_student = StudentRepository.create(db, student.model_dump())
        logger.info(f"Created new student: {created_student.id}")
        return created_student
    except Exception as e:
        logger.error(f"Error creating student: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@router.get("/{student_id}", response_model=StudentResponse)
async def get_student(
    student_id: str,
    db: Session = Depends(get_db)
):
    """Get student by ID."""
    student = StudentRepository.get_by_id(db, student_id)
    if not student:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Student {student_id} not found"
        )
    return student


@router.get("/", response_model=List[StudentResponse])
async def list_students(
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db)
):
    """List all active students."""
    students = StudentRepository.get_all_active(db, skip=skip, limit=limit)
    return students


@router.put("/{student_id}", response_model=StudentResponse)
async def update_student(
    student_id: str,
    student_update: StudentUpdate,
    db: Session = Depends(get_db)
):
    """Update student information."""
    student = StudentRepository.get_by_id(db, student_id)
    if not student:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Student {student_id} not found"
        )
    
    try:
        # Filter out None values
        update_data = student_update.model_dump(exclude_unset=True)
        updated_student = StudentRepository.update(db, student_id, update_data)
        logger.info(f"Updated student: {student_id}")
        return updated_student
    except Exception as e:
        logger.error(f"Error updating student: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@router.delete("/{student_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_student(
    student_id: str,
    db: Session = Depends(get_db)
):
    """Delete (soft delete) a student."""
    success = StudentRepository.delete(db, student_id)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Student {student_id} not found"
        )
    logger.info(f"Deleted student: {student_id}")
    return None
