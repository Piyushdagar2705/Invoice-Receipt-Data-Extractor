"""
main.py
───────
FastAPI application entry point.

Run with:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
"""

import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Add project root to Python path so `python api/main.py` works directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.routes import router

# ─── Environment ──────────────────────────────────────────────────────────────
load_dotenv()

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Startup / Shutdown ───────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Run startup tasks before serving requests."""
    # Ensure output directories exist
    output_dir = Path(os.getenv("OUTPUT_DIR", "outputs/json_results"))
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Document AI System v1.0.0 starting up…")
    logger.info("Output directory: %s", output_dir.resolve())
    yield
    logger.info("Document AI System shutting down.")


# ─── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Intelligent Document Understanding System",
    description=(
        "AI-powered API for extracting structured information from invoices, receipts, and forms. "
        "Combines OCR (PaddleOCR), document layout analysis (LayoutParser), "
        "and NER-based field extraction (spaCy)."
    ),
    version="1.0.0",
    contact={"name": "Document AI Team"},
    license_info={"name": "MIT"},
    lifespan=lifespan,
    docs_url="/docs",         # Swagger UI
    redoc_url="/redoc",       # ReDoc UI
)

# ─── CORS ─────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Static Files ─────────────────────────────────────────────────────────────
# Mount the outputs directory so visualizations and JSONs are accessible via URL
OUTPUTS_PATH = Path("outputs")
OUTPUTS_PATH.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_PATH)), name="outputs")

# ─── Routes ───────────────────────────────────────────────────────────────────
app.include_router(router, prefix="")

if __name__ == "__main__":
    import uvicorn
    
    print("\n" + "=" * 60)
    print("🚀 API SERVER IS STARTING...")
    print("👉 Click here to open Swagger UI: http://127.0.0.1:8000/docs")
    print("=" * 60 + "\n")
    
    uvicorn.run("api.main:app", host="127.0.0.1", port=8000, reload=True)
