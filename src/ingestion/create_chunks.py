from __future__ import annotations

import json
from pathlib import Path


CLEAN_DATA_DIR = Path("data/clean")
CHUNK_DATA_DIR = Path("data/chunks")

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200


def split_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping character-based chunks."""
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == text_length:
            break

        start = end - chunk_overlap

    return chunks


def main() -> None:
    CHUNK_DATA_DIR.mkdir(parents=True, exist_ok=True)

    json_files = sorted(CLEAN_DATA_DIR.glob("*.json"))

    if not json_files:
        print(f"No cleaned JSON files found in: {CLEAN_DATA_DIR.resolve()}")
        return

    for input_path in json_files:
        print(f"Chunking: {input_path.name}")

        with input_path.open("r", encoding="utf-8") as input_file:
            pages = json.load(input_file)

        chunks = []

        for page in pages:
            page_text = page.get("text", "")
            page_chunks = split_text(page_text)

            for chunk_index, chunk_text in enumerate(page_chunks, start=1):
                chunk_id = (
                    f"{input_path.stem}"
                    f"_page_{page['page_number']}"
                    f"_chunk_{chunk_index}"
                )

                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "document_name": page["document_name"],
                        "page_number": page["page_number"],
                        "chunk_number": chunk_index,
                        "text": chunk_text,
                        "character_count": len(chunk_text),
                    }
                )

        output_path = CHUNK_DATA_DIR / input_path.name

        with output_path.open("w", encoding="utf-8") as output_file:
            json.dump(
                chunks,
                output_file,
                ensure_ascii=False,
                indent=2,
            )

        print(f"  Total chunks: {len(chunks)}")
        print(f"  Saved to: {output_path}")

    print("\nChunk creation completed.")


if __name__ == "__main__":
    main()