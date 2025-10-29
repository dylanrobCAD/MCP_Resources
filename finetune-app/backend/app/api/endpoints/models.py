from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from app.schemas import schemas
from app.models import domain
from app.api.deps import get_db
import uuid

router = APIRouter()

@router.get("/models/available")
async def list_available_models():
    """List base models available for fine-tuning"""
    return {
        "models": [
            {
                "id": "SmolLM-135M",
                "name": "SmolLM 135M",
                "parameters": "135M",
                "vram_required": "2-4GB",
                "recommended": True
            },
            {
                "id": "SmolLM-360M",
                "name": "SmolLM 360M",
                "parameters": "360M",
                "vram_required": "4-6GB",
                "recommended": False
            },
        ]
    }

@router.get("/models/trained", response_model=list[schemas.Model])
async def list_trained_models(user_id: str, db: Session = Depends(get_db)):
    """List user's fine-tuned models"""
    models = db.query(domain.Model).filter(domain.Model.user_id == user_id).all()
    return models

@router.get("/models/{model_id}/download")
async def download_model(model_id: uuid.UUID):
    """Download fine-tuned adapter"""
    # In a real app, this would generate a signed URL for S3/MinIO.
    return {"download_url": f"/models/{model_id}/adapter.zip", "expires_in": 3600}

@router.post("/models/{model_id}/inference")
async def run_inference(model_id: uuid.UUID, prompt: str, max_length: int = 100):
    """Test model with inference"""
    # In a real app, this would load the model and run inference.
    return {"generated_text": f"Generated text for prompt: '{prompt}'"}
