# scripts/run_ingestion.py
import os
import sys
import logging
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.services.ingestion.loader import MedicalDocumentLoader
from app.services.ingestion.chunker import ClinicalChunker
from app.services.ingestion.embedder import PineconeIngestionPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("local.ingest")

def main():
    load_dotenv(PROJECT_ROOT / ".env")
    index_name = os.getenv("PINECONE_INDEX_NAME", "medical-index")
    data_dir = PROJECT_ROOT / "data" / "medical_literature"
    pdf_count = sum(
        1 for path in data_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pdf"
    )
    if pdf_count == 0:
        raise FileNotFoundError(f"No PDF files found under {data_dir}")

    logger.info("Step 1: Loading %d PDFs from %s...", pdf_count, data_dir)
    loader = MedicalDocumentLoader(data_directory=data_dir)
    docs = loader.load_documents()
    if not docs:
        raise RuntimeError("No PDF pages were loaded; ingestion stopped.")
    logger.info(f"Loaded {len(docs)} document pages.")

    logger.info("Step 2: Dynamically chunking documents...")
    chunker = ClinicalChunker(chunk_size=600, chunk_overlap=100)
    chunked_docs = chunker.chunk_documents(docs)
    if not chunked_docs:
        raise RuntimeError("No text chunks were generated; ingestion stopped.")
    logger.info(f"Generated {len(chunked_docs)} semantic clinical chunks.")

    logger.info(f"Step 3: Generating embeddings & upserting to Pinecone index '{index_name}'...")
    pipeline = PineconeIngestionPipeline(index_name=index_name)
    upserted_count = pipeline.upsert_in_batches(chunked_docs, batch_size=50)
    if upserted_count != len(chunked_docs):
        raise RuntimeError(
            f"Only {upserted_count} of {len(chunked_docs)} chunks were upserted."
        )
    logger.info(f"Success! Upserted {upserted_count} chunks into Pinecone.")

if __name__ == "__main__":
    main()