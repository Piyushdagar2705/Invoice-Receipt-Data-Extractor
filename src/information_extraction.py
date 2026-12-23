"""
information_extraction.py
──────────────────────────
Extracts structured fields from OCR text using:
  1. Regular expressions (fast, deterministic)
  2. spaCy NER (for vendor/address)
  3. Rule-based heuristics (position in document)

Fields extracted:
  invoice_number | date | vendor | total_amount | address | email | phone
"""

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

# ─── spaCy Singleton ──────────────────────────────────────────────────────────
_nlp = None
_SPACY_AVAILABLE = False

try:
    import spacy  # type: ignore
    _nlp = spacy.load("en_core_web_sm")
    _SPACY_AVAILABLE = True
    logger.info("spaCy en_core_web_sm model loaded")
except ImportError:
    logger.warning("spaCy not installed — NER disabled. Run: pip install spacy && python -m spacy download en_core_web_sm")
except OSError:
    logger.warning("spaCy model 'en_core_web_sm' not found. Run: python -m spacy download en_core_web_sm")


# ─── Regex Patterns ───────────────────────────────────────────────────────────

PATTERNS: dict[str, list[str]] = {
    "invoice_number": [
        r"(?:invoice|inv|bill|order)[#\s\-:_no\.]*([A-Z0-9]{2,}\-[A-Z0-9\-]{2,})", # INV-2026-001
        r"(?:invoice\s*(?:#|no\.?))[:\s]*([A-Z0-9\-]{3,20})",
        r"INV-([0-9\-]{4,20})",
    ],
    "date": [
        r"\b(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})\b",   # DD/MM/YYYY
        r"\b(\d{4}[\/\-\.][01]\d[\/\-\.][0-3]\d)\b",      # YYYY-MM-DD (stricter)
        r"\b([A-Z][a-z]+ \d{1,2},?\s*\d{4})\b",           # March 10, 2026
        r"\b(\d{1,2} [A-Z][a-z]+ \d{4})\b",               # 10 March 2026
    ],
    "total_amount": [
        r"(?:total|amount due|grand total|balance due)[:\s]*S?(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)", # Capture S as $ if needed
        r"(?:total|amount due)[:\s]*[\$€£¥]?\s*([\d,]+\.?\d{0,2})",
        r"TOTAL\s*AMOUNT\s*S?([\d,]+\.\d{2})",
    ],
    "email": [
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
    ],
    "phone": [
        r"(?:phone|tel|fax|mobile|mob)[:\s]*([+\d\s\(\)\-]{10,20})", # longer to avoid invoice nums
        r"\b(\+?\(?\d{2,4}\)?[\s\-\.]?\d{3,5}[\s\-\.]?\d{4})\b",
    ],
    "tax_id": [
        r"(?:tax\s*id|vat|gst|tin)[:\s#]*([A-Z0-9\-]{5,20})",
    ],
    "po_number": [
        r"(?:p\.?o\.?\s*(?:number|no\.?|#))[:\s]*([A-Z0-9\-]{3,20})",
    ],
}


def _apply_patterns(text: str, field: str) -> str | None:
    """Try each regex pattern for a field; return first match or None."""
    for pattern in PATTERNS.get(field, []):
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return None


def _extract_with_regex(text: str) -> dict[str, Any]:
    """Run all regex patterns against full OCR text."""
    return {field: _apply_patterns(text, field) for field in PATTERNS}


def _extract_with_spacy(text: str) -> dict[str, Any]:
    """Use spaCy NER to find vendor (ORG) and address (GPE, LOC, FAC)."""
    result: dict[str, Any] = {"vendor": None, "address": None}
    if not _SPACY_AVAILABLE or _nlp is None:
        return result

    doc = _nlp(text[:5000])  # cap to avoid slow processing on huge docs

    orgs, locations = [], []
    for ent in doc.ents:
        if ent.label_ == "ORG":
            orgs.append(ent.text.strip())
        elif ent.label_ in ("GPE", "LOC", "FAC"):
            locations.append(ent.text.strip())

    if orgs:
        result["vendor"] = orgs[0]
    if locations:
        result["address"] = ", ".join(locations[:3])

    return result


def _merge_results(*dicts: dict) -> dict:
    """Merge multiple extraction dicts; earlier values win."""
    merged: dict = {}
    for d in dicts:
        for k, v in d.items():
            if merged.get(k) is None and v is not None:
                merged[k] = v
    return merged


# ─── Public API ───────────────────────────────────────────────────────────────

def extract_fields(text: str, blocks: list[dict] | None = None) -> dict[str, Any]:
    """
    Extract structured fields from OCR text.

    Args:
        text:   Full OCR text string
        blocks: Optional list of OCR/layout blocks for positional heuristics

    Returns:
        {
            "invoice_number": str | None,
            "date":           str | None,
            "vendor":         str | None,
            "total_amount":   str | None,
            "address":        str | None,
            "email":          str | None,
            "phone":          str | None,
            "tax_id":         str | None,
            "po_number":      str | None,
        }
    """
    regex_result = _extract_with_regex(text)
    ner_result = _extract_with_spacy(text)

    final = _merge_results(regex_result, ner_result)

    # Guarantee all expected keys are present
    expected_keys = [
        "invoice_number", "date", "vendor", "total_amount",
        "address", "email", "phone", "tax_id", "po_number",
    ]
    for key in expected_keys:
        if key not in final:
            final[key] = None

    return final
