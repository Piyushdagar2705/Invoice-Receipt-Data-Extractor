"""
visualizer.py
─────────────
Draw bounding boxes on document images for visual debugging.
Colour-codes boxes by block type.
"""

import logging
from pathlib import Path
from typing import Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

# Colour map: block_type → (R, G, B)
TYPE_COLOURS: dict[str, tuple[int, int, int]] = {
    "title":     (255, 87, 34),    # deep orange
    "header":    (33, 150, 243),   # blue
    "footer":    (156, 39, 176),   # purple
    "paragraph": (76, 175, 80),    # green
    "table":     (255, 193, 7),    # amber
    "figure":    (0, 188, 212),    # cyan
    "list":      (121, 85, 72),    # brown
    "body":      (96, 125, 139),   # blue-grey
}
DEFAULT_COLOUR = (255, 255, 255)


def _get_colour(block_type: str) -> tuple[int, int, int]:
    return TYPE_COLOURS.get(block_type.lower(), DEFAULT_COLOUR)


def draw_ocr_boxes(image: np.ndarray, ocr_blocks: list[dict]) -> np.ndarray:
    """
    Draw OCR word/line bounding boxes on a BGR numpy image.

    Args:
        image:      BGR numpy array
        ocr_blocks: List of OCR blocks with 'bbox' (quad) and 'text' keys

    Returns:
        Annotated BGR numpy array
    """
    canvas = image.copy()
    for block in ocr_blocks:
        bbox = block.get("bbox")
        text = block.get("text", "")
        if not bbox:
            continue
        pts = np.array(bbox, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts], isClosed=True, color=(0, 200, 0), thickness=2)
        x1 = int(min(p[0] for p in bbox))
        y1 = int(min(p[1] for p in bbox))
        cv2.putText(canvas, text[:30], (x1, max(0, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 0), 1)
    return canvas


def draw_layout_boxes(image: np.ndarray, layout_blocks: list[dict]) -> np.ndarray:
    """
    Draw layout region boxes colour-coded by block type.

    Args:
        image:         BGR numpy array
        layout_blocks: List of layout blocks with 'bbox' [x1,y1,x2,y2] and 'type'

    Returns:
        Annotated BGR numpy array
    """
    canvas = image.copy()
    for block in layout_blocks:
        block_type = block.get("type", "body")
        bbox = block.get("bbox", [])
        if len(bbox) < 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox]
        r, g, b = _get_colour(block_type)
        colour_bgr = (b, g, r)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), colour_bgr, 2)
        cv2.putText(canvas, block_type, (x1 + 4, y1 + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour_bgr, 2)
    return canvas


def draw_boxes(
    image: Union[np.ndarray, Image.Image],
    ocr_blocks: list[dict] | None = None,
    layout_blocks: list[dict] | None = None,
) -> np.ndarray:
    """
    Master visualization: draws both OCR and layout boxes.

    Args:
        image:         PIL Image or BGR numpy array
        ocr_blocks:    OCR word blocks (quad bbox)
        layout_blocks: Layout region blocks ([x1,y1,x2,y2])

    Returns:
        Annotated BGR numpy array
    """
    if isinstance(image, Image.Image):
        img_np = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    else:
        img_np = image.copy()

    if layout_blocks:
        img_np = draw_layout_boxes(img_np, layout_blocks)
    if ocr_blocks:
        img_np = draw_ocr_boxes(img_np, ocr_blocks)

    return img_np


def save_visualization(
    image: Union[np.ndarray, Image.Image],
    output_path: Union[str, Path],
    ocr_blocks: list[dict] | None = None,
    layout_blocks: list[dict] | None = None,
) -> Path:
    """
    Draw boxes and save the annotated image to disk.

    Returns:
        Resolved path of the saved image.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    annotated = draw_boxes(image, ocr_blocks=ocr_blocks, layout_blocks=layout_blocks)
    cv2.imwrite(str(output_path), annotated)
    logger.info("Visualization saved: %s", output_path)
    return output_path.resolve()
