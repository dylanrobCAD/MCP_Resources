from fastapi import APIRouter, Depends, HTTPException, WebSocket
from sqlalchemy.orm import Session
from app.schemas import schemas
from app.models import domain
from app.api.deps import get_db
from app.workers.tasks import training_task
import uuid

router = APIRouter()

@router.post("/jobs/create", response_model=schemas.Job)
async def create_training_job(
    job_create: schemas.JobCreate,
    db: Session = Depends(get_db)
):
    """Create and queue training job"""
    dataset = db.query(domain.Dataset).filter(domain.Dataset.id == job_create.dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    # Dummy cost estimation
    cost_estimate = 1.23

    job = domain.Job(
        user_id="user123",  # dummy user
        dataset_id=job_create.dataset_id,
        model_name=job_create.config.base_model,
        config=job_create.config.dict(),
        cost_estimate=cost_estimate,
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    # Queue Celery task
    training_task.delay(job_id=str(job.id), config=job.config)

    return job

@router.get("/jobs/{job_id}", response_model=schemas.Job)
async def get_job_status(job_id: uuid.UUID, db: Session = Depends(get_db)):
    """Get job status and metrics"""
    job = db.query(domain.Job).filter(domain.Job.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job

@router.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: uuid.UUID, db: Session = Depends(get_db)):
    """Cancel running job"""
    # In a real app, we'd revoke the Celery task.
    job = db.query(domain.Job).filter(domain.Job.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    job.status = "cancelled"
    db.commit()
    return {"status": "cancelled"}

from app.core.websocket import manager

@router.websocket("/jobs/{job_id}/progress")
async def job_progress_websocket(websocket: WebSocket, job_id: str):
    """Real-time progress updates"""
    await manager.connect(websocket, job_id)
    try:
        while True:
            # Keep the connection alive
            await websocket.receive_text()
    except Exception:
        manager.disconnect(websocket, job_id)
