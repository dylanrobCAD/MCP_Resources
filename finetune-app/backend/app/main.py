from fastapi import FastAPI

from app.api.endpoints import datasets, training, models

from app.core.websocket import redis_listener
import asyncio

app = FastAPI(
    title="Fine-Tune App",
    description="API for fine-tuning small language models.",
    version="0.1.0",
)

@app.on_event("startup")
async def startup_event():
    asyncio.create_task(redis_listener())

app.include_router(datasets.router, prefix="/api", tags=["datasets"])
app.include_router(training.router, prefix="/api", tags=["training"])
app.include_router(models.router, prefix="/api", tags=["models"])

@app.get("/")
async def read_root():
    return {"message": "Welcome to the Fine-Tune App API"}
