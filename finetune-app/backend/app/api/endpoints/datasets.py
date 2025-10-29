from fastapi import APIRouter, UploadFile, Form, File, Depends, HTTPException
from sqlalchemy.orm import Session
from app.schemas import schemas
from app.models import domain
from app.api.deps import get_db
import uuid

router = APIRouter()

@router.post("/datasets/upload", response_model=schemas.Dataset)
async def upload_dataset(
    file: UploadFile = File(...),
    task_type: str = Form(...),
    name: str = Form(...),
    db: Session = Depends(get_db)
):
    """Upload and validate dataset"""
    # In a real app, we'd save the file and validate it.
    # For now, we'll just create a dummy record.
    file_path = f"/uploads/{uuid.uuid4()}_{file.filename}"

    # Dummy validation
    num_examples = 100
    validated = True
    validation_errors = {}

    dataset = domain.Dataset(
        user_id="user123",  # dummy user
        name=name,
        file_path=file_path,
        num_examples=num_examples,
        task_type=task_type,
        validated=validated,
        validation_errors=validation_errors,
    )
    db.add(dataset)
    db.commit()
    db.refresh(dataset)
    return dataset

@router.get("/datasets/{dataset_id}", response_model=schemas.Dataset)
async def get_dataset(dataset_id: uuid.UUID, db: Session = Depends(get_db)):
    """Get dataset details"""
    dataset = db.query(domain.Dataset).filter(domain.Dataset.id == dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return dataset

@router.get("/datasets/{dataset_id}/preview")
async def preview_dataset(dataset_id: uuid.UUID, limit: int = 10):
    """Preview first N examples"""
    # In a real app, we'd read the file and return the first N lines.
    return {"examples": [{"text": f"This is example {i}"} for i in range(limit)]}
