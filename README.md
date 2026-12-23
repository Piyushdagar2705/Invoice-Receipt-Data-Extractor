# Intelligent Document Understanding System

A FastAPI service that reads invoices, receipts and forms (image or PDF) and returns key fields as JSON. It uses OpenCV for image cleanup, EasyOCR for text recognition, and regular expressions with spaCy for field extraction.

## Features

- Extracts invoice number, date, vendor, total, address, email, phone, tax ID and PO number
- Accepts PNG, JPG, TIFF, BMP, WEBP and PDF (first page only)
- Single-file and batch processing (up to 20 files)
- Returns an annotated image showing the detected text regions
- Runs locally, with no paid API or API key

## How it works

```mermaid
flowchart LR
    A[Image or PDF] --> B[OpenCV cleanup] --> C[EasyOCR] --> D[Layout labels] --> E[Regex + spaCy] --> F[JSON]
```

Layout labels (header, title, paragraph, footer) come from simple position and capitalisation rules. [LayoutParser](https://github.com/Layout-Parser/layout-parser) is used instead if you install it and Detectron2 yourself.

## Tech stack

| Area | Tools |
|------|-------|
| API | FastAPI, Uvicorn, Pydantic |
| OCR | EasyOCR |
| Image and PDF handling | OpenCV, Pillow, PyMuPDF |
| Field extraction | Regular expressions, spaCy (`en_core_web_sm`) |
| Testing | PyTest |

## Getting started

You need Python 3.10 or newer.

```bash
git clone https://github.com/Piyushdagar2705/document-extraction.git
cd document-extraction
python -m venv venv
```

Activate the environment:

```bash
# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

Install the dependencies and the spaCy model, then start the server:

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
uvicorn api.main:app --reload
```

Open **http://127.0.0.1:8000/docs** to try the API in your browser.

The first document takes longer because EasyOCR downloads its models (about 100 MB). Run the server from the project root, since output paths are relative.

## API

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Check that the server is running |
| POST | `/extract` | Extract fields from one file (form field `file`) |
| POST | `/batch` | Extract from up to 20 files (form field `files`) |
| POST | `/visualize` | Get the annotated image (form field `file`) |

Examples (in Windows PowerShell, type `curl.exe` instead of `curl`):

```bash
curl -F "file=@data/invoices/sample_invoice.png" http://127.0.0.1:8000/extract

curl -F "file=@data/invoices/sample_invoice.png" http://127.0.0.1:8000/visualize --output annotated.png
```

Response from `/extract` for the sample invoice (long values shortened):

```json
{
  "filename": "tmpwhhwnp_c.png",
  "status": "success",
  "processing_time": 10.183,
  "fields": {
    "invoice_number": "2026-001",
    "date": "2026-03-10",
    "vendor": "ABC ELECTRONICS LTD",
    "total_amount": "648.00",
    "address": "New York, billing@abcelectronics, US",
    "email": null,
    "phone": "555) 987-6543",
    "tax_id": null,
    "po_number": null
  },
  "raw_text": "ABC ELECTRONICS LTD.\nINVOICE\n...",
  "ocr_blocks": ["..."],
  "layout_blocks": ["..."],
  "visualization_path": "outputs/visualizations/vis_tmpwhhwnp_c.png",
  "error": null
}
```

Processing time depends on your hardware. `/extract` also saves the result to `outputs/json_results/`.

## Configuration

Optional. Copy `.env.example` to `.env` and edit it.

| Variable | Default | Description |
|----------|---------|-------------|
| `OCR_LANG` | `en` | EasyOCR language code |
| `OCR_USE_GPU` | `False` | Use a GPU for OCR |
| `LAYOUT_SCORE_THRESHOLD` | `0.5` | Confidence threshold (LayoutParser only) |

## Project structure

```
├── api/
│   ├── main.py                    # FastAPI app
│   ├── routes.py                  # Endpoints
│   └── schemas.py                 # Response models
├── src/
│   ├── preprocess.py              # Image cleanup
│   ├── ocr_engine.py              # EasyOCR wrapper
│   ├── layout_detection.py        # Layout labels
│   ├── information_extraction.py  # Field extraction
│   └── pipeline.py                # Connects the steps
├── utils/
│   ├── file_loader.py             # Loads files, saves JSON
│   └── visualizer.py              # Draws bounding boxes
├── tests/
├── data/invoices/                 # Sample invoice
├── conftest.py
└── requirements.txt
```

## Tests

```bash
python -m pytest tests/ -v
```

The tests check that each stage runs and returns the expected structure. They do not measure extraction accuracy.

## Known limitations

- For local use only: there is no authentication, CORS allows every origin, and saved results are served under `/outputs`.
- Email and address extraction are unreliable, as the sample response shows.
- Deskewing corrects a tilt in one direction but worsens it in the other.
- Requests are processed on the server's main loop, so it stalls while reading a document.
- The response `filename` is a temporary name, not the uploaded one.
- An unreadable file returns HTTP 200 with `"status": "error"` from `/extract`, and HTTP 500 from `/visualize`.
- `/visualize` leaves a temporary image on disk.

