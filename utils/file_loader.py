"""
file_loader.py
──────────────
Loads PDF and image files, returning a PIL Image.
Supports: PDF, PNG, JPG, JPEG, TIFF, BMP, WEBP
"""

import json
import logging
from pathlib import Path
from typing import Union

from PIL import Image

logger = logging.getLogger(__name__)

# Supported image extensions
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}
PDF_EXTENSION = ".pdf"


def load_document(path: Union[str, Path]) -> Image.Image:
    """
    Load a document file and return the first page as a PIL Image.

    Args:
        path: Path to PDF or image file.

    Returns:
        PIL Image in RGB mode.

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if the file type is unsupported.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    suffix = path.suffix.lower()

    if suffix == PDF_EXTENSION:
        return _load_pdf(path)
    elif suffix in IMAGE_EXTENSIONS:
        return _load_image(path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}. Supported: PDF + {IMAGE_EXTENSIONS}")


def _load_pdf(path: Path) -> Image.Image:
    """Convert first page of a PDF to PIL Image using PyMuPDF (fitz), fallback to pdf2image."""
    # Try PyMuPDF (faster, no external dependency)
    try:
        import fitz  # PyMuPDF  # type: ignore
        doc = fitz.open(str(path))
        page = doc[0]
        mat = fitz.Matrix(2.0, 2.0)   # 2× scale = ~144 DPI
        pix = page.get_pixmap(matrix=mat)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        logger.debug("Loaded PDF via PyMuPDF: %s", path.name)
        return img
    except ImportError:
        logger.debug("PyMuPDF not available, trying pdf2image")

    # Fallback: pdf2image (requires poppler on PATH)
    try:
        from pdf2image import convert_from_path  # type: ignore
        pages = convert_from_path(str(path), dpi=200, first_page=1, last_page=1)
        if pages:
            logger.debug("Loaded PDF via pdf2image: %s", path.name)
            return pages[0].convert("RGB")
    except ImportError:
        pass

    raise ImportError(
        "Cannot load PDF: install PyMuPDF (`pip install PyMuPDF`) "
        "or pdf2image + poppler."
    )


def _load_image(path: Path) -> Image.Image:
    """Load an image file as PIL Image."""
    img = Image.open(path).convert("RGB")
    logger.debug("Loaded image: %s (%dx%d)", path.name, img.width, img.height)
    return img


def save_json(data: dict, output_path: Union[str, Path]) -> Path:
    """
    Save extraction result dict to a JSON file.

    Args:
        data:        Dictionary to serialize.
        output_path: File path to write (will create parent dirs).

    Returns:
        Resolved Path of the written file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)

    logger.info("JSON saved to: %s", output_path)
    return output_path.resolve()
