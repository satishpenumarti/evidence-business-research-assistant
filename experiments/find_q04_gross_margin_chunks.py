from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHUNKS_DIR = PROJECT_ROOT / "data" / "chunks"

SEARCH_PHRASES = [
    "Gross margin increased",
    "Gross margin percentage increased",
    "Gross margin percentage decreased",
    "Microsoft Cloud gross margin percentage",
    "driven by growth in Azure",
    "driven by growth in Office 365 Commercial",
    "driven by growth in Microsoft 365 Commercial cloud",
    "driven by the impact of scaling our AI infrastructure",
    "offset in part by efficiency gains",
    "sales mix shift",
    "change in accounting estimate",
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
    """Find strong gross-margin evidence for q04."""
    chunks = load_all_chunks()

    print(f"Loaded {len(chunks)} chunks.")

    matched_chunk_ids: set[str] = set()
    total_matches = 0

    for phrase in SEARCH_PHRASES:
        print("\n" + "=" * 100)
        print(f"SEARCH PHRASE: {phrase}")
        print("=" * 100)

        matches = [
            chunk
            for chunk in chunks
            if phrase.lower() in chunk["text"].lower()
        ]

        if not matches:
            print("No matching chunks found.")
            continue

        for chunk in matches:
            chunk_id = chunk["chunk_id"]

            if chunk_id in matched_chunk_ids:
                continue

            matched_chunk_ids.add(chunk_id)
            total_matches += 1

            print(f"\nMATCH {total_matches}")
            print("-" * 100)
            print(f"Chunk ID: {chunk_id}")
            print(f"Document: {chunk['document_name']}")
            print(f"Page: {chunk['page_number']}")
            print(f"Chunk number: {chunk['chunk_number']}")
            print(f"Character count: {chunk['character_count']}")
            print("\nFULL TEXT:\n")
            print(chunk["text"])

    print("\n" + "=" * 100)
    print(f"Unique matching chunks found: {total_matches}")
    print("=" * 100)


if __name__ == "__main__":
    main()