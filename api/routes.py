"""
routes.py
─────────
FastAPI route handlers for the Document AI System.

Endpoints:
  GET  /health         — liveness probe
  POST /extract        — single document extraction
  POST /batch          — multiple documents extraction
  POST /visualize      — extract + return annotated image
"""

import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import List

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse

from api.schemas import (
    BatchExtractionResponse,
    ExtractionResponse,
    ExtractedFields,
    HealthResponse,
    LayoutBlock,
    OCRBlock,
)

logger = logging.getLogger(__name__)
router = APIRouter()

# Allowed MIME types / extensions
ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "outputs/json_results"))


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _validate_extension(filename: str) -> None:
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type: '{suffix}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )


def _pipeline_result_to_response(raw: dict) -> ExtractionResponse:
    """Convert pipeline dict to validated Pydantic response model."""
    fields = ExtractedFields(**raw.get("fields", {}))

    ocr_blocks = []
    for b in raw.get("ocr_blocks", []):
        try:
            ocr_blocks.append(OCRBlock(
                text=b.get("text", ""),
                bbox=b.get("bbox", []),
                confidence=b.get("confidence", 0.0),
            ))
        except Exception:
            pass

    layout_blocks = []
    for b in raw.get("layout_blocks", []):
        try:
            layout_blocks.append(LayoutBlock(
                type=b.get("type", "body"),
                bbox=b.get("bbox", [0, 0, 0, 0]),
                text=b.get("text", ""),
                score=b.get("score"),
            ))
        except Exception:
            pass

    return ExtractionResponse(
        filename=raw["filename"],
        status=raw["status"],
        processing_time=raw["processing_time"],
        fields=fields,
        raw_text=raw.get("raw_text", ""),
        ocr_blocks=ocr_blocks,
        layout_blocks=layout_blocks,
        visualization_path=raw.get("visualization_path"),
        error=raw.get("error"),
    )


async def _save_upload(upload: UploadFile) -> Path:
    """Save uploaded file to a temp location and return the path."""
    suffix = Path(upload.filename or "doc").suffix.lower()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        contents = await upload.read()
        tmp.write(contents)
        tmp.flush()
    finally:
        tmp.close()
    return Path(tmp.name)


# ─── Routes ───────────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """Liveness probe — always returns 200 if the server is running."""
    return HealthResponse(status="ok", version="1.0.0")


@router.post(
    "/extract",
    response_model=ExtractionResponse,
    tags=["Extraction"],
    summary="Extract structured fields from a single document",
)
async def extract_document(file: UploadFile = File(...)) -> ExtractionResponse:
    """
    Upload a PDF, PNG, or JPG document and receive structured extraction results.

    **Returns:** vendor, invoice_number, date, total_amount, address, email, phone, and more.
    """
    _validate_extension(file.filename or "")
    tmp_path = await _save_upload(file)

    try:
        from src.pipeline import process_document
        raw = process_document(tmp_path, save_vis=True)
    finally:
        tmp_path.unlink(missing_ok=True)

    response = _pipeline_result_to_response(raw)

    # Auto-save JSON to outputs/
    if raw["status"] == "success":
        try:
            from utils.file_loader import save_json
            stem = Path(file.filename or "result").stem
            out_path = OUTPUT_DIR / f"{stem}_result.json"
            save_json(raw, out_path)
        except Exception as exc:
            logger.warning("Could not auto-save JSON: %s", exc)

    return response


@router.post(
    "/batch",
    response_model=BatchExtractionResponse,
    tags=["Extraction"],
    summary="Extract from multiple documents in one request",
)
async def batch_extract(files: List[UploadFile] = File(...)) -> BatchExtractionResponse:
    """
    Upload multiple documents (up to 20) and process them all.
    Results are returned in the same order as the uploaded files.
    """
    if len(files) > 20:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Maximum 20 files per batch request.",
        )

    results = []
    for upload in files:
        _validate_extension(upload.filename or "")
        tmp_path = await _save_upload(upload)
        try:
            from src.pipeline import process_document
            raw = process_document(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)
        results.append(_pipeline_result_to_response(raw))

    return BatchExtractionResponse(total=len(results), results=results)


@router.post(
    "/visualize",
    tags=["Visualization"],
    summary="Extract and return annotated image with bounding boxes",
    response_class=FileResponse,
)
async def visualize_document(file: UploadFile = File(...)) -> FileResponse:
    """
    Process a document and return the image annotated with OCR + layout bounding boxes.
    """
    _validate_extension(file.filename or "")
    tmp_path = await _save_upload(file)
    vis_path = tmp_path.with_suffix(".vis.png")

    try:
        from src.pipeline import process_document
        from utils.file_loader import load_document
        from utils.visualizer import save_visualization

        raw = process_document(tmp_path)
        pil_image = load_document(tmp_path)
        save_visualization(
            pil_image,
            vis_path,
            ocr_blocks=raw.get("ocr_blocks"),
            layout_blocks=raw.get("layout_blocks"),
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    return FileResponse(
        path=str(vis_path),
        media_type="image/png",
        filename=f"{Path(file.filename or 'doc').stem}_annotated.png",
        background=None,
    )
