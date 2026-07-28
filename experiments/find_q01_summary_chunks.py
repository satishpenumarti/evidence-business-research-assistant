from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHUNKS_DIR = PROJECT_ROOT / "data" / "chunks"

SEARCH_PHRASES = [
    "Revenue increased $13.6 billion or 7%",
    "Revenue increased $33.2 billion or 16%",
    "Revenue increased $36.6 billion or 15%",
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
    """Find company-level revenue summary chunks for q01."""
    chunks = load_all_chunks()

    print(f"Loaded {len(chunks)} chunks.")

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

        for match_number, chunk in enumerate(matches, start=1):
            total_matches += 1

            print(f"\nMATCH {match_number}")
            print("-" * 100)
            print(f"Chunk ID: {chunk['chunk_id']}")
            print(f"Document: {chunk['document_name']}")
            print(f"Page: {chunk['page_number']}")
            print(f"Chunk number: {chunk['chunk_number']}")
            print(f"Character count: {chunk['character_count']}")
            print("\nFULL TEXT:\n")
            print(chunk["text"])

    print("\n" + "=" * 100)
    print(f"Total matching chunks found: {total_matches}")
    print("=" * 100)


if __name__ == "__main__":
    main()