"""
preprocess.py
─────────────
Image preprocessing pipeline for document images.
Steps: load → grayscale → denoise → threshold → deskew
"""

import math
import cv2
import numpy as np
from PIL import Image


# ─── Individual Steps ──────────────────────────────────────────────────────────

def to_grayscale(img: np.ndarray) -> np.ndarray:
    """Convert BGR or RGBA image to grayscale."""
    if len(img.shape) == 2:
        return img  # already grayscale
    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def remove_noise(img: np.ndarray) -> np.ndarray:
    """Apply Gaussian blur to reduce noise."""
    return cv2.GaussianBlur(img, (3, 3), 0)


def apply_threshold(img: np.ndarray) -> np.ndarray:
    """
    Binarize image using Otsu's method.
    Works best on grayscale input.
    """
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def deskew(img: np.ndarray) -> np.ndarray:
    """
    Detect skew angle via Hough line transform and rotate to correct it.
    Returns the corrected image.
    """
    # Invert for edge detection (text should be white on black)
    inverted = cv2.bitwise_not(img)
    coords = np.column_stack(np.where(inverted > 0))
    if len(coords) == 0:
        return img

    angle = cv2.minAreaRect(coords)[-1]

    # cv2.minAreaRect returns angles in [-90, 0); correct to [-45, 45)
    if angle < -45:
        angle = 90 + angle
    else:
        angle = -angle  # negate for clockwise->CCW

    # Only deskew if tilt is significant
    if abs(angle) < 0.5:
        return img

    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        img, rotation_matrix, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )
    return rotated


# ─── Master Function ───────────────────────────────────────────────────────────

def preprocess(image: np.ndarray) -> np.ndarray:
    """
    Run the full preprocessing pipeline on a numpy image array.

    Args:
        image: BGR or grayscale numpy array (from cv2.imread or PIL→numpy)

    Returns:
        Preprocessed grayscale numpy array ready for OCR.
    """
    img = to_grayscale(image)
    img = remove_noise(img)
    img = apply_threshold(img)
    img = deskew(img)
    return img


def preprocess_from_pil(pil_image: Image.Image) -> np.ndarray:
    """Convenience wrapper: accepts PIL Image, returns preprocessed numpy array."""
    np_img = np.array(pil_image.convert("RGB"))
    bgr = cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR)
    return preprocess(bgr)
