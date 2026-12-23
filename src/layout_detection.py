"""
layout_detection.py
────────────────────
Document layout analysis using LayoutParser (PubLayNet model).
Falls back gracefully if LayoutParser / Detectron2 is not installed.

Block types returned:
  title | paragraph | table | figure | list | header | footer | body
"""

import logging
import os
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_LAYOUT_AVAILABLE = False
_layout_model = None

# ─── Try to load LayoutParser ─────────────────────────────────────────────────
try:
    import layoutparser as lp  # type: ignore

    _SCORE_THRESHOLD = float(os.getenv("LAYOUT_SCORE_THRESHOLD", "0.5"))
    _MODEL_CONFIG = os.getenv(
        "LAYOUT_MODEL",
        "lp://PubLayNet/faster_rcnn_R_50_FPN_3x/config"
    )

    _layout_model = lp.Detectron2LayoutModel(
        config_path=_MODEL_CONFIG,
        extra_config=["MODEL.ROI_HEADS.SCORE_THRESH_TEST", _SCORE_THRESHOLD],
        label_map={0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"},
    )
    _LAYOUT_AVAILABLE = True
    logger.info("LayoutParser Detectron2 model loaded")

except ImportError:
    logger.warning("layoutparser not installed — using rule-based layout fallback. "
                   "Run: pip install layoutparser[layoutmodels]")
except Exception as exc:
    logger.warning("LayoutParser model failed to load (%s) — using rule-based fallback", exc)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _bbox_from_lp_block(block: Any) -> list[float]:
    """Convert LayoutParser block coordinates to [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = (
        block.block.x_1,
        block.block.y_1,
        block.block.x_2,
        block.block.y_2,
    )
    return [x1, y1, x2, y2]


def _rule_based_layout(ocr_blocks: list[dict]) -> list[dict]:
    """
    Simple heuristic layout classifier when LayoutParser is unavailable.
    Classifies text blocks by position (top 10% → header, bottom 5% → footer,
    short lines → title, everything else → paragraph).
    """
    if not ocr_blocks:
        return []

    # Derive image height estimate from bbox coordinates
    all_y2 = [b["bbox"][2][1] for b in ocr_blocks if b.get("bbox")]
    max_y = max(all_y2) if all_y2 else 1000

    result = []
    for block in ocr_blocks:
        text = block.get("text", "")
        bbox = block.get("bbox", [])
        if not bbox:
            continue

        # Quad bbox → [x1, y1, x2, y2]
        x1 = min(pt[0] for pt in bbox)
        y1 = min(pt[1] for pt in bbox)
        x2 = max(pt[0] for pt in bbox)
        y2 = max(pt[1] for pt in bbox)

        if y1 < max_y * 0.10:
            block_type = "header"
        elif y2 > max_y * 0.95:
            block_type = "footer"
        elif len(text) < 50 and text.isupper():
            block_type = "title"
        else:
            block_type = "paragraph"

        result.append({
            "type": block_type,
            "bbox": [x1, y1, x2, y2],
            "text": text,
        })
    return result


# ─── Public API ───────────────────────────────────────────────────────────────

def detect_layout(image: np.ndarray, ocr_blocks: list[dict] | None = None) -> list[dict]:
    """
    Detect document layout blocks.

    Args:
        image:      BGR numpy array of the original (un-binarised) document image
        ocr_blocks: OCR output blocks (used for rule-based fallback)

    Returns:
        List of dicts:
        [
            {"type": "title"|"paragraph"|"table"|..., "bbox": [x1,y1,x2,y2], "text": str},
            ...
        ]
    """
    if _LAYOUT_AVAILABLE and _layout_model is not None:
        try:
            # LayoutParser needs RGB
            if len(image.shape) == 2:
                import cv2
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            elif image.shape[2] == 3:
                import cv2
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            layout = _layout_model.detect(image)
            blocks = []
            for block in layout:
                blocks.append({
                    "type": block.type.lower(),
                    "bbox": _bbox_from_lp_block(block),
                    "text": "",  # text is filled by OCR
                    "score": float(block.score),
                })
            logger.debug("LayoutParser detected %d blocks", len(blocks))
            return blocks
        except Exception as exc:
            logger.error("LayoutParser inference failed: %s — falling back", exc)

    # ── Fallback ──────────────────────────────────────────────────────────────
    if ocr_blocks:
        return _rule_based_layout(ocr_blocks)

    # Last resort: single full-page block
    h, w = image.shape[:2] if image is not None else (1000, 800)
    return [{"type": "body", "bbox": [0, 0, w, h], "text": ""}]
