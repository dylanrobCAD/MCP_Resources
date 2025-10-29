from celery import Task
from .celery_app import celery_app
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    TrainerCallback
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import load_dataset
import torch
import os
import shutil

import redis
import json

# --- Redis Publisher ---
redis_client = redis.Redis.from_url(os.environ.get("REDIS_URL", "redis://redis:6379/0"))

def publish_message(channel, data):
    redis_client.publish(channel, json.dumps(data))

def update_job_status(job_id: str, status: str, error: str = None, output_path: str = None, metrics: dict = None):
    publish_message(f"job_{job_id}", {"type": "status", "status": status, "error": error, "output_path": output_path, "metrics": metrics})

def send_progress(job_id: str, message: str, progress: float, metrics: dict = None):
    publish_message(f"job_{job_id}", {"type": "progress", "message": message, "progress": progress, "metrics": metrics})

def upload_to_storage(output_dir: str, job_id: str) -> str:
    # Placeholder for S3/MinIO upload
    storage_path = f"s3://finetune-models/{job_id}"
    print(f"Uploading model from {output_dir} to {storage_path}")
    return storage_path

# --- Custom Callback for Progress ---
class ProgressCallback(TrainerCallback):
    def __init__(self, job_id, total_epochs):
        self.job_id = job_id
        self.total_epochs = total_epochs

    def on_log(self, args, state, control, logs=None, **kwargs):
        progress = state.global_step / state.max_steps
        # Progress is mapped from 15% to 95% of the total job time
        send_progress(
            self.job_id,
            f"Epoch {state.epoch:.2f}/{self.total_epochs}",
            0.15 + (progress * 0.80),
            metrics={
                "loss": logs.get("loss"),
                "learning_rate": logs.get("learning_rate"),
                "epoch": state.epoch,
                "step": state.global_step
            }
        )

# --- Celery Training Task ---
@celery_app.task(bind=True, base=Task)
def training_task(self, job_id: str, config: dict):
    """Execute the fine-tuning job"""
    try:
        update_job_status(job_id, "running")

        send_progress(job_id, "Loading model and tokenizer...", 0.05)
        model_name = config.get("base_model", "HuggingFaceTB/SmolLM-135M")
        use_quantization = config.get("use_quantization", False)
        fp16 = config.get("fp16", True)

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if fp16 else torch.float32,
            load_in_8bit=use_quantization,
            device_map="auto"
        )

        if config.get("use_lora", True):
            send_progress(job_id, "Configuring LoRA...", 0.10)
            lora_config_data = config.get("lora_config", {})
            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=lora_config_data.get("r", 8),
                lora_alpha=lora_config_data.get("lora_alpha", 16),
                target_modules=lora_config_data.get("target_modules", ["q_proj", "v_proj"]),
                lora_dropout=lora_config_data.get("lora_dropout", 0.05),
                bias=lora_config_data.get("bias", "none")
            )
            model = get_peft_model(model, lora_config)
            model.print_trainable_parameters()

        send_progress(job_id, "Loading and tokenizing dataset...", 0.15)
        # This assumes the dataset is a local file path accessible by the worker.
        dataset = load_dataset("json", data_files=config.get("dataset_path", {}))

        def tokenize_function(examples):
            return tokenizer(
                examples["text"],
                truncation=True,
                padding="max_length",
                max_length=config.get("max_seq_length", 512)
            )

        tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=next(iter(dataset.values())).column_names)

        output_dir = f"./models/{job_id}"
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=config.get("num_epochs", 3),
            per_device_train_batch_size=config.get("per_device_train_batch_size", 4),
            gradient_accumulation_steps=config.get("gradient_accumulation_steps", 4),
            learning_rate=config.get("learning_rate", 2e-4),
            warmup_steps=config.get("warmup_steps", 100),
            fp16=fp16,
            gradient_checkpointing=config.get("gradient_checkpointing", True),
            save_steps=config.get("save_steps", 500),
            logging_steps=config.get("logging_steps", 10),
            report_to="none"
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_dataset["train"],
            callbacks=[ProgressCallback(job_id, config.get("num_epochs", 3))]
        )

        send_progress(job_id, "Starting training...", 0.15)
        trainer.train()

        send_progress(job_id, "Saving model adapters...", 0.95)
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)

        send_progress(job_id, "Uploading to storage...", 0.98)
        storage_path = upload_to_storage(output_dir, job_id)

        update_job_status(
            job_id,
            "completed",
            output_path=storage_path,
            metrics=trainer.state.log_history
        )
        send_progress(job_id, "Training complete!", 1.0)

        # Clean up local model files
        shutil.rmtree(output_dir)

    except Exception as e:
        update_job_status(job_id, "failed", error=str(e))
        # Re-raise the exception so Celery knows the task failed
        raise
