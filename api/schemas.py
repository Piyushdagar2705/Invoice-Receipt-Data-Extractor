"""
schemas.py
──────────
Pydantic v2 models for API request/response validation.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


# ─── Shared Sub-models ────────────────────────────────────────────────────────

class ExtractedFields(BaseModel):
    """The structured fields extracted from a document."""
    invoice_number: str | None = Field(None, description="Invoice or bill number")
    date:           str | None = Field(None, description="Invoice / issue date")
    vendor:         str | None = Field(None, description="Seller / vendor name")
    total_amount:   str | None = Field(None, description="Grand total or amount due")
    address:        str | None = Field(None, description="Address detected in the document")
    email:          str | None = Field(None, description="Email address found")
    phone:          str | None = Field(None, description="Phone number found")
    tax_id:         str | None = Field(None, description="Tax / VAT / GST ID")
    po_number:      str | None = Field(None, description="Purchase order number")


class OCRBlock(BaseModel):
    """A single text detection block returned by the OCR engine."""
    text:       str
    bbox:       list[Any]   # quad [[x,y]×4] or flat [x1,y1,x2,y2]
    confidence: float = Field(ge=0.0, le=1.0)


class LayoutBlock(BaseModel):
    """A document layout region."""
    type:  str             # title | paragraph | table | …
    bbox:  list[float]     # [x1, y1, x2, y2]
    text:  str = ""
    score: float | None = None


# ─── Response Models ──────────────────────────────────────────────────────────

class ExtractionResponse(BaseModel):
    """Full extraction result returned by POST /extract."""
    filename:         str = Field(description="Original uploaded filename")
    status:           str = Field(description="success | error")
    processing_time:  float = Field(description="Wall-clock time in seconds")
    fields:           ExtractedFields
    raw_text:         str = Field(description="Full concatenated OCR text")
    ocr_blocks:       list[OCRBlock] = []
    layout_blocks:    list[LayoutBlock] = []
    visualization_path: str | None = Field(None, description="URL or relative path to the annotated image")
    error:            str | None = None


class BatchExtractionResponse(BaseModel):
    """Response for POST /batch."""
    total:    int
    results:  list[ExtractionResponse]


class HealthResponse(BaseModel):
    """Response for GET /health."""
    status:  str = "ok"
    version: str = "1.0.0"
