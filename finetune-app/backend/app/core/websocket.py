from fastapi import WebSocket
from typing import Dict, List

class WebSocketManager:
    def __init__(self):
        # Dictionary to store active connections, mapping a job_id to a list of WebSockets
        self.active_connections: Dict[str, List[WebSocket]] = {}

    async def connect(self, websocket: WebSocket, job_id: str):
        """Accept a new WebSocket connection and associate it with a job_id."""
        await websocket.accept()
        if job_id not in self.active_connections:
            self.active_connections[job_id] = []
        self.active_connections[job_id].append(websocket)
        print(f"WebSocket connected for job_id: {job_id}")

    def disconnect(self, websocket: WebSocket, job_id: str):
        """Disconnect a WebSocket."""
        if job_id in self.active_connections:
            self.active_connections[job_id].remove(websocket)
            if not self.active_connections[job_id]:
                del self.active_connections[job_id]
        print(f"WebSocket disconnected for job_id: {job_id}")

    async def send_json_to_job(self, job_id: str, message: dict):
        """Send a JSON message to all WebSockets connected for a specific job_id."""
        if job_id in self.active_connections:
            # Create a list of tasks to send messages concurrently
            # This is more efficient than awaiting each send sequentially
            send_tasks = [
                websocket.send_json(message)
                for websocket in self.active_connections[job_id]
            ]
            # Execute all send tasks
            # The 'return_exceptions=True' argument can be used for debugging if needed
            if send_tasks:
                import asyncio
                await asyncio.gather(*send_tasks)

import redis.asyncio as redis
import asyncio
import json
import os

# Create a single instance of the manager to be used across the application
manager = WebSocketManager()
redis_client = redis.Redis.from_url(os.environ.get("REDIS_URL", "redis://redis:6379/0"), decode_responses=True)

async def redis_listener():
    pubsub = redis_client.pubsub()
    await pubsub.psubscribe("job_*")
    while True:
        message = await pubsub.get_message(ignore_subscribe_messages=True)
        if message:
            job_id = message["channel"].split("_")[1]
            data = json.loads(message["data"])
            await manager.send_json_to_job(job_id, data)
        await asyncio.sleep(0.01)

# --- Integration with Celery Worker ---
# The Celery worker is in a separate process, so it cannot directly access the
# WebSocket manager's state. Communication must happen through a message broker
# like Redis Pub/Sub. The following function simulates this.

async def broadcast_job_progress(job_id: str, message: str, progress: float, metrics: dict = None):
    """
    Broadcasts job progress. In a real application, this would be triggered
    by a message from a Redis Pub/Sub channel that the Celery worker publishes to.
    """
    payload = {
        "job_id": job_id,
        "message": message,
        "progress": progress,
        "metrics": metrics or {}
    }
    await manager.send_json_to_job(job_id, payload)
