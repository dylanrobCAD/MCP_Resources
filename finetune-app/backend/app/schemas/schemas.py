from pydantic import BaseModel, Field
from typing import Optional, Literal, List
from uuid import UUID
from datetime import datetime

# --- Training Configuration Schemas ---

class LoRAConfig(BaseModel):
    r: int = Field(default=8, ge=4, le=64)
    lora_alpha: int = Field(default=16, ge=8, le=128)
    target_modules: list[str] = ["q_proj", "k_proj", "v_proj", "o_proj"]
    lora_dropout: float = Field(default=0.05, ge=0.0, le=0.5)
    bias: str = "none"

class TrainingConfig(BaseModel):
    # Model
    base_model: str = "HuggingFaceTB/SmolLM-135M"
    model_type: Literal["SmolLM-135M", "SmolLM-360M", "DistilGPT2", "GPT2"] = "SmolLM-135M"

    # LoRA
    use_lora: bool = True
    lora_config: LoRAConfig = Field(default_factory=LoRAConfig)

    # Training
    num_epochs: int = Field(default=3, ge=1, le=10)
    learning_rate: float = Field(default=2e-4, ge=1e-5, le=1e-3)
    per_device_train_batch_size: int = Field(default=4, ge=1, le=32)
    gradient_accumulation_steps: int = Field(default=4, ge=1, le=32)
    warmup_steps: int = Field(default=100, ge=0, le=1000)
    max_seq_length: int = Field(default=512, ge=128, le=2048)

    # Optimization
    use_quantization: bool = False  # QLoRA
    fp16: bool = True
    gradient_checkpointing: bool = True

    # Saving
    save_steps: int = Field(default=500, ge=100, le=5000)
    eval_steps: int = Field(default=500, ge=100, le=5000)
    logging_steps: int = Field(default=10, ge=1, le=100)

# --- API Schemas ---

# Dataset Schemas
class DatasetCreate(BaseModel):
    name: str
    task_type: Literal["text_generation", "classification", "instruction"]

class Dataset(DatasetCreate):
    id: UUID
    user_id: str
    file_path: str
    num_examples: int
    validated: bool
    validation_errors: Optional[dict]
    created_at: datetime

    class Config:
        orm_mode = True

# Job Schemas
class JobCreate(BaseModel):
    dataset_id: UUID
    config: TrainingConfig

class Job(BaseModel):
    id: UUID
    user_id: str
    status: str
    model_name: str
    dataset_id: UUID
    progress: float
    metrics: Optional[dict]
    created_at: datetime
    completed_at: Optional[datetime]
    error_message: Optional[str]
    cost_estimate: Optional[float]
    actual_cost: Optional[float]

    class Config:
        orm_mode = True

# Model Schemas
class Model(BaseModel):
    id: UUID
    user_id: str
    job_id: UUID
    name: str
    base_model: str
    adapter_path: str
    metrics: Optional[dict]
    created_at: datetime

    class Config:
        orm_mode = True

# WebSocket Schemas
class WebSocketProgress(BaseModel):
    message: str
    progress: float
    metrics: Optional[dict] = None
