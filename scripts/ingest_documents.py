"""Batch ingestion script for 500+ municipal policy PDFs."""
import asyncio
import os
import sys
from pathlib import Path

from app.models.database import init_db
from app.services.vector_store import get_vector_store_service
from app.config import get_settings

settings = get_settings()


async def ingest_documents():
    """Ingest all PDFs from the documents directory."""
    print("=" * 60)
    print("CIVICASSIST — DOCUMENT INGESTION PIPELINE")
    print("=" * 60)

    # Ensure directories exist
    os.makedirs(settings.documents_path, exist_ok=True)
    os.makedirs(settings.vector_store_path, exist_ok=True)

    # Check for PDFs
    pdf_files = list(Path(settings.documents_path).glob("*.pdf"))

    if not pdf_files:
        print(f"No PDFs found in {settings.documents_path}")
        print("Place PDF files in this directory and run again.")
        return

    print(f"Found {len(pdf_files)} PDF files to process")
    print("-" * 60)

    # Initialize vector store
    vs = get_vector_store_service()
    await vs.load_or_create()

    # Ingest all PDFs
    results = await vs.ingest_all_pdfs()

    # Report results
    successful = sum(1 for r in results if r.get("status") == "success")
    skipped = sum(1 for r in results if r.get("status") == "skipped")
    failed = sum(1 for r in results if r.get("status") == "failed")
    total_chunks = sum(r.get("chunks_created", 0) for r in results if r.get("status") == "success")

    print("-" * 60)
    print("INGESTION SUMMARY")
    print("-" * 60)
    print(f"Successful:  {successful}")
    print(f"Skipped:     {skipped} (already indexed)")
    print(f"Failed:      {failed}")
    print(f"Total chunks created: {total_chunks}")

    if failed > 0:
        print("
Failed files:")
        for r in results:
            if r.get("status") == "failed":
                print(f"  - {r['document_name']}: {r.get('error_message', 'Unknown error')}")

    # Get final stats
    stats = await vs.get_stats()
    print("-" * 60)
    print("VECTOR STORE STATS")
    print("-" * 60)
    print(f"Total vectors: {stats.total_vectors}")
    print(f"Documents indexed: {stats.documents_indexed}")
    print(f"Embedding dimension: {stats.embedding_dimension}")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(ingest_documents())
