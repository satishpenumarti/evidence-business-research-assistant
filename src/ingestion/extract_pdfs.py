from __future__ import annotations

import json
from pathlib import Path

import fitz  # PyMuPDF


RAW_DATA_DIR = Path("data/raw")
PROCESSED_DATA_DIR = Path("data/processed")


def extract_pdf(pdf_path: Path) -> list[dict]:
    """Extract text and basic metadata from every page in a PDF."""
    pages: list[dict] = []

    with fitz.open(pdf_path) as document:
        for page_index, page in enumerate(document):
            text = page.get_text("text").strip()

            pages.append(
                {
                    "document_name": pdf_path.name,
                    "page_number": page_index + 1,
                    "text": text,
                    "character_count": len(text),
                }
            )

    return pages


def main() -> None:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(RAW_DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in: {RAW_DATA_DIR.resolve()}")
        return

    for pdf_path in pdf_files:
        print(f"Processing: {pdf_path.name}")

        pages = extract_pdf(pdf_path)
        output_path = PROCESSED_DATA_DIR / f"{pdf_path.stem}.json"

        with output_path.open("w", encoding="utf-8") as output_file:
            json.dump(pages, output_file, ensure_ascii=False, indent=2)

        non_empty_pages = sum(bool(page["text"]) for page in pages)

        print(f"  Total pages: {len(pages)}")
        print(f"  Pages with text: {non_empty_pages}")
        print(f"  Saved to: {output_path}")

    print("\nPDF extraction completed.")


if __name__ == "__main__":
    main()