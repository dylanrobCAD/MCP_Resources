import json
from app.schemas.schemas import TrainingConfig
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch

# --- Cost Estimation ---
def estimate_cost(config: TrainingConfig, num_examples: int) -> float:
    """Estimate training cost based on configuration"""

    # Base time per example (seconds)
    time_per_example = {
        "SmolLM-135M": 0.02,
        "SmolLM-360M": 0.04,
        "GPT2": 0.03,
        "DistilGPT2": 0.025
    }[config.model_type]

    # Adjust for LoRA (faster)
    if config.use_lora:
        time_per_example *= 0.7

    # Adjust for quantization (slower)
    if config.use_quantization:
        time_per_example *= 1.3

    # Total time
    total_time_seconds = (
        num_examples *
        config.num_epochs *
        time_per_example /
        (config.per_device_train_batch_size * config.gradient_accumulation_steps)
    )

    # GPU cost (e.g., RTX 4090 @ $0.69/hour)
    gpu_cost_per_hour = 0.69
    estimated_cost = (total_time_seconds / 3600) * gpu_cost_per_hour

    return round(estimated_cost, 2)

# --- Data Validation ---
def validate_dataset(file_path: str, task_type: str) -> dict:
    """Validate dataset format and content"""

    errors = []
    warnings = []

    try:
        with open(file_path, 'r') as f:
            data = [json.loads(line) for line in f]
    except (json.JSONDecodeError, IOError) as e:
        return {"valid": False, "errors": [f"Failed to read or parse file: {e}"], "warnings": [], "num_examples": 0}

    # Check required fields based on task type
    if task_type == "text_generation":
        required_fields = ["text"]
    elif task_type == "classification":
        required_fields = ["text", "label"]
    elif task_type == "instruction":
        required_fields = ["instruction", "output"]
    else:
        errors.append(f"Invalid task_type: {task_type}")
        return {"valid": False, "errors": errors, "warnings": warnings, "num_examples": len(data)}

    for i, example in enumerate(data, 1):
        for field in required_fields:
            if field not in example:
                errors.append(f"Row {i}: Missing required field '{field}'")

        # Check text length (example validation)
        text_content = example.get("text") or example.get("instruction", "")
        if len(text_content) < 10:
            warnings.append(f"Row {i}: Text may be too short ({len(text_content)} chars)")
        if len(text_content) > 8192:
            warnings.append(f"Row {i}: Text may be too long ({len(text_content)} chars)")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "num_examples": len(data)
    }

# --- Model Loading & Inference ---
class ModelManager:
    def __init__(self):
        self.loaded_models = {}  # Cache for loaded models

    def get_job_config(self, db, job_id: str):
        # This is a placeholder. In a real application, this would fetch
        # the job configuration from the database.
        # For now, we'll return a default config.
        from app.models.domain import Job
        job = db.query(Job).filter(Job.id == job_id).first()
        if not job:
            raise FileNotFoundError(f"Job with id {job_id} not found.")
        return job.config

    def load_finetuned_model(self, db, job_id: str):
        """Load base model and apply LoRA adapters."""
        if job_id in self.loaded_models:
            return self.loaded_models[job_id]

        try:
            config_dict = self.get_job_config(db, job_id)
            base_model_name = config_dict.get("base_model", "HuggingFaceTB/SmolLM-135M")
            adapter_path = f"./models/{job_id}" # Placeholder path

            tokenizer = AutoTokenizer.from_pretrained(base_model_name)
            model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                torch_dtype=torch.float16,
                device_map="auto"
            )

            # Load and apply the LoRA adapter
            model = PeftModel.from_pretrained(model, adapter_path)

            self.loaded_models[job_id] = (model, tokenizer)
            return model, tokenizer
        except Exception as e:
            # Handle errors, e.g., model not found, adapter not found
            print(f"Error loading model for job {job_id}: {e}")
            return None, None

    def generate(self, job_id: str, prompt: str, max_length: int = 100):
        """Generate text using the fine-tuned model."""
        model, tokenizer = self.load_finetuned_model(job_id)
        if not model or not tokenizer:
            return "Failed to load model."

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

        return tokenizer.decode(outputs[0], skip_special_tokens=True)
