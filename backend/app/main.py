from fastapi import FastAPI, Response, Query
from fastapi.middleware.cors import CORSMiddleware
from .logic import generate_layout
from .renderer import render_building

app = FastAPI()

# Allow CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/api/generate")
async def generate_design(type: str = Query("studio", description="Building type: studio, 1bed, 2bed")):
    """
    Generates a 3D isometric view of the requested building type.
    """
    # 1. Generate Layout
    containers = generate_layout(type)

    # 2. Render
    img_bytes = render_building(containers)

    # 3. Return Image
    return Response(content=img_bytes, media_type="image/png")

@app.get("/")
def read_root():
    return {"message": "Modular Building Generator API is running."}
