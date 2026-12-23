"""
test_ocr.py
───────────
Unit tests for src/ocr_engine.py.
Tests verify response structure; actual OCR quality depends on model availability.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ocr_engine import extract_text, extract_text_from_pil


def _make_text_image(text: str = "Invoice INV-2026-001 Total $540") -> np.ndarray:
    """Create a synthetic image with a text string burned in."""
    img = Image.new("RGB", (600, 100), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except OSError:
        font = ImageFont.load_default()
    draw.text((20, 30), text, fill=(0, 0, 0), font=font)
    return np.array(img)


class TestExtractText:
    def test_returns_dict(self):
        img = _make_text_image()
        result = extract_text(img)
        assert isinstance(result, dict)

    def test_has_required_keys(self):
        img = _make_text_image()
        result = extract_text(img)
        assert "text" in result
        assert "blocks" in result

    def test_text_is_string(self):
        img = _make_text_image()
        result = extract_text(img)
        assert isinstance(result["text"], str)

    def test_blocks_is_list(self):
        img = _make_text_image()
        result = extract_text(img)
        assert isinstance(result["blocks"], list)

    def test_block_structure(self):
        img = _make_text_image()
        result = extract_text(img)
        for block in result["blocks"]:
            assert "text" in block
            assert "bbox" in block
            assert "confidence" in block
            assert 0.0 <= block["confidence"] <= 1.0

    def test_grayscale_input(self):
        """OCR should handle single-channel grayscale arrays."""
        gray = np.ones((100, 400), dtype=np.uint8) * 255
        result = extract_text(gray)
        assert "text" in result
        assert "blocks" in result

    def test_empty_image(self):
        """Blank white image should return empty/near-empty text."""
        blank = np.ones((100, 400, 3), dtype=np.uint8) * 255
        result = extract_text(blank)
        assert isinstance(result["text"], str)
        assert isinstance(result["blocks"], list)


class TestExtractTextFromPil:
    def test_pil_wrapper(self):
        pil_img = Image.new("RGB", (400, 100), color=(255, 255, 255))
        result = extract_text_from_pil(pil_img)
        assert "text" in result
        assert "blocks" in result
