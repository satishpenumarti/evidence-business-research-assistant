"""
Create text chunks and semantic embeddings from PDF files.

This file is intentionally separate from the basic keyword-search
ingestion code.

Generated files:
    data/processed/semantic_chunks.json
    data/processed/semantic_embeddings.npy
"""

import json
from pathlib import Path

import fitz
import numpy as np
from sentence_transformers import SentenceTransformer


# Locate the project root regardless of where the script is executed from.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

CHUNKS_OUTPUT_FILE = PROCESSED_DATA_DIR / "semantic_chunks.json"
EMBEDDINGS_OUTPUT_FILE = PROCESSED_DATA_DIR / "semantic_embeddings.npy"

# A small, beginner-friendly embedding model.
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# These settings are separate from the basic retrieval settings.
CHUNK_SIZE = 1_000
CHUNK_OVERLAP = 200


def extract_pages_from_pdf(pdf_path: Path) -> list[dict]:
    """
    Extract text from every page of one PDF.

    Returns:
        A list of dictionaries containing the source filename,
        page number and page text.
    """
    pages = []

    with fitz.open(pdf_path) as document:
        for page_index, page in enumerate(document):
            text = page.get_text("text").strip()

            if not text:
                continue

            pages.append(
                {
                    "source": pdf_path.name,
                    "page_number": page_index + 1,
                    "text": text,
                }
            )

    return pages


def create_overlapping_chunks(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """
    Split text into overlapping character-based chunks.

    Overlap helps preserve information that falls near a chunk boundary.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0:
        raise ValueError("overlap cannot be negative.")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


def build_chunk_records(pdf_paths: list[Path]) -> list[dict]:
    """
    Extract PDF pages and turn them into metadata-rich chunk records.
    """
    chunk_records = []
    global_chunk_id = 1

    for pdf_path in pdf_paths:
        print(f"\nReading: {pdf_path.name}")

        pages = extract_pages_from_pdf(pdf_path)
        file_chunk_number = 1

        for page in pages:
            page_chunks = create_overlapping_chunks(page["text"])

            for page_chunk_number, chunk_text in enumerate(
                page_chunks,
                start=1,
            ):
                chunk_records.append(
                    {
                        "chunk_id": global_chunk_id,
                        "source": page["source"],
                        "page_number": page["page_number"],
                        "file_chunk_number": file_chunk_number,
                        "page_chunk_number": page_chunk_number,
                        "text": chunk_text,
                    }
                )

                global_chunk_id += 1
                file_chunk_number += 1

        print(
            f"Created {file_chunk_number - 1} chunks "
            f"from {pdf_path.name}."
        )

    return chunk_records


def save_chunks(chunk_records: list[dict]) -> None:
    """
    Save chunk text and metadata as JSON.
    """
    with CHUNKS_OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(
            chunk_records,
            file,
            ensure_ascii=False,
            indent=2,
        )


def create_and_save_embeddings(chunk_records: list[dict]) -> np.ndarray:
    """
    Convert all chunks into normalized semantic embeddings.
    """
    print(f"\nLoading embedding model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)
    chunk_texts = [record["text"] for record in chunk_records]

    print(f"Creating embeddings for {len(chunk_texts)} chunks...")

    embeddings = model.encode(
        chunk_texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    np.save(EMBEDDINGS_OUTPUT_FILE, embeddings)

    return embeddings


def main() -> None:
    """
    Run the semantic-ingestion pipeline.
    """
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    pdf_paths = sorted(RAW_DATA_DIR.glob("*.pdf"))

    if not pdf_paths:
        raise FileNotFoundError(
            f"No PDF files were found in: {RAW_DATA_DIR}"
        )

    print("Semantic ingestion started.")
    print(f"PDF files found: {len(pdf_paths)}")

    for pdf_path in pdf_paths:
        print(f"  - {pdf_path.name}")

    chunk_records = build_chunk_records(pdf_paths)

    if not chunk_records:
        raise ValueError(
            "The PDFs were found, but no readable text chunks were created."
        )

    save_chunks(chunk_records)
    embeddings = create_and_save_embeddings(chunk_records)

    print("\nSemantic ingestion completed successfully.")
    print(f"Total chunks: {len(chunk_records)}")
    print(f"Embedding array shape: {embeddings.shape}")
    print(f"Chunks saved to: {CHUNKS_OUTPUT_FILE}")
    print(f"Embeddings saved to: {EMBEDDINGS_OUTPUT_FILE}")


if __name__ == "__main__":
    main()