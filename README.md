# Scanned-PDF Hybrid RAG

Minimalist RAG pipeline for scanned PDFs: OCR, text cleaning, semantic chunking, SBERT + ChromaDB + BM25 hybrid retrieval (RRF), grounded answers with page citations, and Naive vs Hybrid evaluation.

## Setup

1. Install Tesseract OCR (`brew install tesseract` on macOS, `sudo apt install tesseract-ocr` on Ubuntu).
2. Install Python dependencies (Python 3.10+):
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

## Usage

```bash
python main.py                  # index, evaluate Naive vs Hybrid, interactive Q&A
python main.py --eval-only      # index, evaluate, save results.csv
python main.py --ask "What is the late fine?"
python main.py --no-rebuild     # reuse existing chroma_db
```

Set `LLM_API_KEY` (and optionally `LLM_MODEL`, `LLM_BASE_URL`) to use an OpenAI-compatible chat model instead of extractive answering.

## Structure

- `rag.py` — extract, clean, semantic chunk, ChromaDB + BM25 index, RRF retrieval, answer/refusal
- `evaluate.py` — Hit@3, MRR, Correctness, Faithfulness, Refusal rate on `golden_test_set.csv`
- `main.py` — CLI entry point
- `make_scanned_pdf.py` — generates `data/library_handbook_scanned.pdf`
- `test_rag.py` — unit self-checks
