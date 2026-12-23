"""
ocr_engine.py
─────────────
OCR wrapper around EasyOCR (switched from PaddleOCR for Python 3.14 compatibility).
Initialised once at module-level to avoid repeated model loading.
"""

import logging
import os
from typing import Any

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# ─── EasyOCR Singleton ────────────────────────────────────────────────────────
_ocr_instance = None
_OCR_AVAILABLE = False

try:
    import easyocr  # type: ignore

    _OCR_LANG = os.getenv("OCR_LANG", "en")
    _OCR_USE_GPU = os.getenv("OCR_USE_GPU", "False").lower() == "true"

    # Initialize EasyOCR Reader
    _ocr_instance = easyocr.Reader([_OCR_LANG], gpu=_OCR_USE_GPU)
    _OCR_AVAILABLE = True
    logger.info("EasyOCR initialised (lang=%s, gpu=%s)", _OCR_LANG, _OCR_USE_GPU)

except ImportError:
    logger.warning("EasyOCR not installed — OCR will return empty results. "
                   "Run: pip install easyocr")
except Exception as exc:
    logger.error("EasyOCR failed to initialise: %s", exc)


# ─── Public API ────────────────────────────────────────────────────────────────

def extract_text(image: np.ndarray) -> dict[str, Any]:
    """
    Run OCR on a preprocessed grayscale or BGR numpy image.

    Args:
        image: numpy array (H×W) grayscale or (H×W×3) BGR

    Returns:
        {
            "text":   str,          # full concatenated text
            "blocks": [             # one entry per detected line
                {
                    "text":       str,
                    "bbox":       [[x1,y1],[x2,y1],[x2,y2],[x1,y2]],
                    "confidence": float
                },
                ...
            ]
        }
    """
    if not _OCR_AVAILABLE or _ocr_instance is None:
        logger.warning("OCR unavailable — returning empty result")
        return {"text": "", "blocks": []}

    # EasyOCR accepts numpy arrays directly
    if image.dtype != np.uint8:
        image = image.astype(np.uint8)

    try:
        raw_result = _ocr_instance.readtext(image)
    except Exception as exc:
        logger.error("EasyOCR readtext() raised: %s", exc)
        return {"text": "", "blocks": []}

    blocks = []
    lines: list[str] = []

    # EasyOCR result format: list of (bbox, text, prob)
    # bbox is [[x1, y1], [x2, y1], [x2, y2], [x1, y2]] (ints or floats)
    for bbox, text, confidence in raw_result:
        # standardise bbox coordinate types to floats
        formatted_bbox = [[float(pt[0]), float(pt[1])] for pt in bbox]
        blocks.append({
            "text": text,
            "bbox": formatted_bbox,
            "confidence": float(confidence),
        })
        lines.append(text)

    return {
        "text": "\n".join(lines),
        "blocks": blocks,
    }


def extract_text_from_pil(pil_image: Image.Image) -> dict[str, Any]:
    """Convenience wrapper for PIL images."""
    np_img = np.array(pil_image.convert("RGB"))
    import cv2  # local import to avoid issues if cv2 missing
    bgr = cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR)
    return extract_text(bgr)
