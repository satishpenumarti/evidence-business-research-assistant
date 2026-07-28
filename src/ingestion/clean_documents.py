from __future__ import annotations

import json
import re
from pathlib import Path


PROCESSED_DATA_DIR = Path("data/processed")
CLEAN_DATA_DIR = Path("data/clean")


def clean_text(text: str) -> str:
    """Clean common PDF extraction issues without changing meaning."""
    text = text.replace("\u00a0", " ")

    # Join words broken across lines, such as "Micro-\nsoft".
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    # Replace remaining line breaks and tabs with spaces.
    text = re.sub(r"[\r\n\t]+", " ", text)

    # Collapse repeated spaces.
    text = re.sub(r" {2,}", " ", text)

    return text.strip()


def main() -> None:
    CLEAN_DATA_DIR.mkdir(parents=True, exist_ok=True)

    json_files = sorted(PROCESSED_DATA_DIR.glob("*.json"))

    if not json_files:
        print(f"No JSON files found in: {PROCESSED_DATA_DIR.resolve()}")
        return

    for input_path in json_files:
        print(f"Cleaning: {input_path.name}")

        with input_path.open("r", encoding="utf-8") as input_file:
            pages = json.load(input_file)

        cleaned_pages = []

        for page in pages:
            original_text = page.get("text", "")
            cleaned_text = clean_text(original_text)

            cleaned_pages.append(
                {
                    **page,
                    "text": cleaned_text,
                    "character_count": len(cleaned_text),
                    "original_character_count": len(original_text),
                }
            )

        output_path = CLEAN_DATA_DIR / input_path.name

        with output_path.open("w", encoding="utf-8") as output_file:
            json.dump(
                cleaned_pages,
                output_file,
                ensure_ascii=False,
                indent=2,
            )

        print(f"  Pages cleaned: {len(cleaned_pages)}")
        print(f"  Saved to: {output_path}")

    print("\nDocument cleaning completed.")


if __name__ == "__main__":
    main()