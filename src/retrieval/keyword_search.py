from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHUNK_DATA_DIR = PROJECT_ROOT / "data" / "chunks"
TOP_K = 5


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase word tokens."""
    return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())


def load_chunks(chunks_dir: Path = CHUNK_DATA_DIR) -> list[dict]:
    """Load chunks from all JSON files in the chunks directory."""
    all_chunks: list[dict] = []

    for file_path in sorted(chunks_dir.glob("*.json")):
        with file_path.open("r", encoding="utf-8") as input_file:
            chunks = json.load(input_file)

        if not isinstance(chunks, list):
            raise ValueError(
                f"Expected a list of chunks in {file_path.name}, "
                f"but found {type(chunks).__name__}."
            )

        all_chunks.extend(chunks)

    if not all_chunks:
        raise ValueError(f"No chunks were found in: {chunks_dir}")

    return all_chunks


def score_chunk(query_tokens: list[str], chunk_text: str) -> int:
    """Score a chunk using simple query-term frequency."""
    chunk_counts = Counter(tokenize(chunk_text))

    return sum(chunk_counts[token] for token in query_tokens)


def keyword_search(
    query: str,
    chunks: list[dict],
    top_k: int = TOP_K,
) -> list[dict]:
    """Return the highest-scoring chunks for a query."""
    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    scored_results: list[dict] = []

    for chunk in chunks:
        score = score_chunk(query_tokens, chunk["text"])

        if score > 0:
            result = chunk.copy()
            result["score"] = score
            scored_results.append(result)

    scored_results.sort(
        key=lambda result: result["score"],
        reverse=True,
    )

    return scored_results[:top_k]


def print_results(query: str, results: list[dict]) -> None:
    """Display ranked keyword-search results."""
    print("\n" + "=" * 80)
    print(f"QUERY: {query}")
    print("=" * 80)

    if not results:
        print("\nNo matching chunks found.")
        return

    for rank, result in enumerate(results, start=1):
        preview = result["text"][:500].replace("\n", " ")

        print(f"\nRESULT {rank}")
        print("-" * 80)
        print(f"Score: {result['score']}")
        print(f"Document: {result['document_name']}")
        print(f"Page: {result['page_number']}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Chunk number: {result['chunk_number']}")
        print(f"Preview: {preview}...")


def main() -> None:
    """Run interactive keyword search."""
    query = input("Enter your question: ").strip()

    if not query:
        print("Please enter a question.")
        return

    print(f"Loading chunks from: {CHUNK_DATA_DIR}")
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks.")

    results = keyword_search(
        query=query,
        chunks=chunks,
        top_k=TOP_K,
    )

    print_results(query, results)


if __name__ == "__main__":
    main()