"""
test_preprocess.py
──────────────────
Unit tests for src/preprocess.py — no external models required.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

# Make sure project root is on path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocess import (
    apply_threshold,
    deskew,
    preprocess,
    preprocess_from_pil,
    remove_noise,
    to_grayscale,
)


@pytest.fixture
def white_image() -> np.ndarray:
    """255-white BGR image 200×400."""
    return np.ones((200, 400, 3), dtype=np.uint8) * 255


@pytest.fixture
def gray_image() -> np.ndarray:
    """Grayscale image with a black rectangle to give OCR something to work with."""
    img = np.ones((200, 400), dtype=np.uint8) * 255
    img[50:150, 50:350] = 0   # black rectangle
    return img


class TestToGrayscale:
    def test_bgr_to_gray(self, white_image):
        result = to_grayscale(white_image)
        assert result.ndim == 2, "Output should be 2D (grayscale)"

    def test_already_gray(self, gray_image):
        result = to_grayscale(gray_image)
        assert result.ndim == 2

    def test_shape_preserved(self, white_image):
        gray = to_grayscale(white_image)
        assert gray.shape == (200, 400)

    def test_rgba_input(self):
        rgba = np.ones((100, 100, 4), dtype=np.uint8) * 200
        result = to_grayscale(rgba)
        assert result.ndim == 2


class TestRemoveNoise:
    def test_output_same_shape(self, gray_image):
        result = remove_noise(gray_image)
        assert result.shape == gray_image.shape

    def test_output_dtype(self, gray_image):
        result = remove_noise(gray_image)
        assert result.dtype == np.uint8


class TestApplyThreshold:
    def test_binary_output(self, gray_image):
        result = apply_threshold(gray_image)
        unique = set(result.flatten().tolist())
        assert unique.issubset({0, 255}), "Threshold output must be binary (0 or 255)"

    def test_shape_preserved(self, gray_image):
        result = apply_threshold(gray_image)
        assert result.shape == gray_image.shape


class TestDeskew:
    def test_no_crash_on_blank(self):
        blank = np.ones((200, 400), dtype=np.uint8) * 255
        result = deskew(blank)
        assert result.shape == (200, 400)

    def test_output_same_shape(self, gray_image):
        result = deskew(gray_image)
        assert result.shape == gray_image.shape


class TestPreprocess:
    def test_returns_ndarray(self, white_image):
        result = preprocess(white_image)
        assert isinstance(result, np.ndarray)

    def test_output_is_grayscale(self, white_image):
        result = preprocess(white_image)
        assert result.ndim == 2, "Preprocessed image should be 2D"

    def test_pipeline_on_text_image(self):
        """Simulate a document image: white bg, black text rectangle."""
        img = np.ones((300, 600, 3), dtype=np.uint8) * 255
        img[80:120, 50:550] = 30   # dark "text" band
        result = preprocess(img)
        assert result.ndim == 2


class TestPreprocessFromPil:
    def test_pil_input(self):
        from PIL import Image
        pil_img = Image.new("RGB", (200, 200), color=(255, 255, 255))
        result = preprocess_from_pil(pil_img)
        assert isinstance(result, np.ndarray)
        assert result.ndim == 2
