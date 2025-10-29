import enum
import uuid
from sqlalchemy import (
    Column,
    String,
    JSON,
    Float,
    Integer,
    DateTime,
    Enum as SAEnum,
    Boolean,
    ForeignKey,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import declarative_base, relationship
from datetime import datetime

Base = declarative_base()

# Enums
class JobStatus(str, enum.Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"

class TaskType(str, enum.Enum):
    TEXT_GENERATION = "text_generation"
    CLASSIFICATION = "classification"
    INSTRUCTION = "instruction"


# Models
class Job(Base):
    __tablename__ = "jobs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(String, index=True)
    status = Column(SAEnum(JobStatus), default=JobStatus.QUEUED, index=True)
    model_name = Column(String, default="HuggingFaceTB/SmolLM-135M")
    dataset_id = Column(UUID(as_uuid=True), ForeignKey("datasets.id"))
    config = Column(JSON)
    progress = Column(Float, default=0.0)
    current_epoch = Column(Integer)
    total_epochs = Column(Integer)
    current_loss = Column(Float)
    metrics = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)
    started_at = Column(DateTime)
    completed_at = Column(DateTime)
    error_message = Column(String)
    output_path = Column(String)
    cost_estimate = Column(Float)
    actual_cost = Column(Float)

    dataset = relationship("Dataset")


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(String, index=True)
    name = Column(String)
    file_path = Column(String, unique=True)
    num_examples = Column(Integer)
    task_type = Column(SAEnum(TaskType))
    validated = Column(Boolean, default=False)
    validation_errors = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)


class Model(Base):
    __tablename__ = "models"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(String, index=True)
    job_id = Column(UUID(as_uuid=True), ForeignKey("jobs.id"), unique=True)
    name = Column(String)
    base_model = Column(String)
    adapter_path = Column(String, unique=True)
    config = Column(JSON)
    metrics = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)

    job = relationship("Job")
