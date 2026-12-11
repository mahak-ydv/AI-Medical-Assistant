# AI Medical Assistant

A FastAPI medical question-answering app. It retrieves passages from local medical PDFs, uses Gemini to generate grounded answers, and streams responses to a small browser chat UI.

## Requirements

- Python 3.12
- A Gemini API key
- A Pinecone account and an index named `medical-index`
- Medical PDFs in `data\medical_literature\`

The Pinecone index must use 384 dimensions and cosine similarity to match `sentence-transformers/all-MiniLM-L6-v2`.

## Setup

From the project root, create and activate a virtual environment, then install dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your-gemini-api-key
PINECONE_API_KEY=your-pinecone-api-key
PINECONE_INDEX_NAME=medical-index
```

Keep `.env` private; it is ignored by Git.

Put PDF files in `data\medical_literature\` or one of its subdirectories. The loader searches recursively. Scanned/image-only PDFs may need OCR before ingestion.

## Ingest PDFs

Run this once after configuring Pinecone and adding PDFs. It extracts pages, splits them into 600-character chunks with 100-character overlap, creates embeddings, and upserts the chunks to Pinecone in batches:

```powershell
python scripts\run_ingestion.py
```

The script logs the number of PDFs, pages, chunks, and vectors upserted. Chunk totals depend on the extracted text.

## Run the app

Start the backend in one terminal:

```powershell
python -m uvicorn app.main:app --reload
```

Start the static frontend in a second terminal:

```powershell
python -m http.server 5500 --directory web
```

Open [http://localhost:5500](http://localhost:5500). The API documentation is at [http://localhost:8000/docs](http://localhost:8000/docs).

The chat endpoint is `POST /chat` and streams Server-Sent Events. Conversation memory is temporary: it is held in backend memory and cleared when the backend restarts.

## Tests

```powershell
python -m pytest -q
```