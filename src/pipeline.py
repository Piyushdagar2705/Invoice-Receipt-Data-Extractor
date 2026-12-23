"""
pipeline.py
───────────
Master orchestration pipeline.

Usage:
    from src.pipeline import process_document
    result = process_document("path/to/invoice.png")
"""

import logging
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def process_document(file_path: str | Path, save_vis: bool = False) -> dict[str, Any]:
    """
    End-to-end document processing pipeline.

    Args:
        file_path: Path to a PDF, PNG, JPG, JPEG, TIFF, or BMP file.
        save_vis:  Whether to save an annotated visualization image.

    Returns:
        {
            "filename":         str,
            "processing_time":  float,
            "raw_text":         str,
            "ocr_blocks":       list[dict],
            "layout_blocks":    list[dict],
            "fields":           dict,
            "visualization_path": str | None,
            "status":           "success" | "error",
            "error":            str | None,
        }
    """
    file_path = Path(file_path)
    result: dict[str, Any] = {
        "filename": file_path.name,
        "processing_time": 0.0,
        "raw_text": "",
        "ocr_blocks": [],
        "layout_blocks": [],
        "fields": {},
        "visualization_path": None,
        "status": "success",
        "error": None,
    }

    start = time.perf_counter()

    try:
        # ── Step 1: Load document ─────────────────────────────────────────────
        logger.info("[Pipeline] Loading document: %s", file_path)
        from utils.file_loader import load_document
        pil_image = load_document(file_path)

        # ── Step 2: Preprocess image ──────────────────────────────────────────
        logger.info("[Pipeline] Preprocessing image")
        import numpy as np
        import cv2
        from src.preprocess import preprocess_from_pil
        preprocessed = preprocess_from_pil(pil_image)

        # Keep an original BGR copy for layout detection and visualization
        original_bgr = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)

        # ── Step 3: OCR ───────────────────────────────────────────────────────
        logger.info("[Pipeline] Running OCR")
        from src.ocr_engine import extract_text
        ocr_result = extract_text(preprocessed)
        result["raw_text"] = ocr_result["text"]
        result["ocr_blocks"] = ocr_result["blocks"]

        # ── Step 4: Layout Detection ──────────────────────────────────────────
        logger.info("[Pipeline] Detecting layout")
        from src.layout_detection import detect_layout
        layout_blocks = detect_layout(original_bgr, ocr_result["blocks"])
        result["layout_blocks"] = layout_blocks

        # ── Step 5: Information Extraction ────────────────────────────────────
        logger.info("[Pipeline] Extracting fields")
        from src.information_extraction import extract_fields
        fields = extract_fields(ocr_result["text"], ocr_result["blocks"])
        result["fields"] = fields

        # ── Step 6: Visualization (Optional) ──────────────────────────────────
        if save_vis:
            logger.info("[Pipeline] Saving visualization")
            from utils.visualizer import save_visualization
            vis_dir = Path("outputs/visualizations")
            vis_path = vis_dir / f"vis_{file_path.stem}.png"
            
            saved_path = save_visualization(
                original_bgr, 
                vis_path,
                ocr_blocks=ocr_result["blocks"],
                layout_blocks=layout_blocks
            )
            # Store relative path for API use
            result["visualization_path"] = f"outputs/visualizations/{vis_path.name}"

    except Exception as exc:
        logger.exception("[Pipeline] Unexpected error")
        result["status"] = "error"
        result["error"] = str(exc)

    result["processing_time"] = round(time.perf_counter() - start, 3)
    logger.info("[Pipeline] Done in %.3fs — status=%s", result["processing_time"], result["status"])
    return result
