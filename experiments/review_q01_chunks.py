from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHUNKS_DIR = PROJECT_ROOT / "data" / "chunks"

Q01_CHUNK_IDS = [
    "Microsoft_Annual_Report_2024_page_33_chunk_2",
    "Microsoft_Annual_Report_2025_page_24_chunk_3",
    "Microsoft_Annual_Report_2023_page_28_chunk_3",
    "Microsoft_Annual_Report_2024_page_33_chunk_1",
    "Microsoft_Annual_Report_2025_page_26_chunk_3",
]


def load_all_chunks() -> list[dict]:
    """Load every chunk from all JSON files."""
    all_chunks: list[dict] = []

    for json_file in sorted(CHUNKS_DIR.glob("*.json")):
        with json_file.open("r", encoding="utf-8") as file:
            chunks = json.load(file)

        if not isinstance(chunks, list):
            raise ValueError(
                f"Expected a list in {json_file.name}, "
                f"but found {type(chunks).__name__}."
            )

        all_chunks.extend(chunks)

    if not all_chunks:
        raise ValueError(f"No chunks found in: {CHUNKS_DIR}")

    return all_chunks


def main() -> None:
    """Print the full text of the currently labelled q01 chunks."""
    chunks = load_all_chunks()

    chunk_lookup = {
        chunk["chunk_id"]: chunk
        for chunk in chunks
    }

    print(f"Loaded {len(chunks)} chunks.")
    print("\nReviewing q01 labelled chunks:")

    for position, chunk_id in enumerate(Q01_CHUNK_IDS, start=1):
        print("\n" + "=" * 100)
        print(f"Q01 LABEL {position}")
        print("=" * 100)
        print(f"Chunk ID: {chunk_id}")

        chunk = chunk_lookup.get(chunk_id)

        if chunk is None:
            print("STATUS: NOT FOUND")
            continue

        print("STATUS: FOUND")
        print(f"Document: {chunk['document_name']}")
        print(f"Page: {chunk['page_number']}")
        print(f"Chunk number: {chunk['chunk_number']}")
        print(f"Character count: {chunk['character_count']}")
        print("\nFULL TEXT:\n")
        print(chunk["text"])

    print("\n" + "=" * 100)
    print("Review completed.")
    print("=" * 100)


if __name__ == "__main__":
    main()