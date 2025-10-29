from celery import Celery
import os

# Get the Redis URL from environment variables, with a default for local development
redis_url = os.environ.get("REDIS_URL", "redis://redis:6379/0")

# Create a Celery instance
# The first argument is the name of the current module.
# The 'broker' argument specifies the URL of the message broker (Redis).
# The 'backend' argument specifies the URL of the result backend (also Redis).
celery_app = Celery(
    "worker",
    broker=redis_url,
    backend=redis_url,
    include=["app.workers.tasks"]  # List of modules to import when the worker starts
)

# Optional configuration
celery_app.conf.update(
    task_track_started=True,
    result_expires=3600,
)

if __name__ == "__main__":
    celery_app.start()
