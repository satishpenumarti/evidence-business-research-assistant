import json
from pathlib import Path

from sentence_transformers import SentenceTransformer, util


MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 5

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHUNKS_DIR = PROJECT_ROOT / "data" / "chunks"


def load_chunks(chunks_dir: Path) -> list[dict]:
    """Load every chunk from all JSON files in the chunks directory."""
    all_chunks = []

    for json_file in sorted(chunks_dir.glob("*.json")):
        with json_file.open("r", encoding="utf-8") as file:
            chunks = json.load(file)

        if not isinstance(chunks, list):
            raise ValueError(
                f"Expected a list of chunks in {json_file.name}, "
                f"but found {type(chunks).__name__}."
            )

        all_chunks.extend(chunks)

    if not all_chunks:
        raise ValueError(f"No chunks were found in: {chunks_dir}")

    return all_chunks


def semantic_search(
    query: str,
    chunks: list[dict],
    model: SentenceTransformer,
    top_k: int = TOP_K,
) -> list[dict]:
    """Rank document chunks by semantic similarity to the query."""
    chunk_texts = [chunk["text"] for chunk in chunks]

    chunk_embeddings = model.encode(
        chunk_texts,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    query_embedding = model.encode(
        query,
        convert_to_tensor=True,
        normalize_embeddings=True,
    )

    similarity_scores = util.cos_sim(
        query_embedding,
        chunk_embeddings,
    )[0]

    number_of_results = min(top_k, len(chunks))

    top_results = similarity_scores.topk(
        k=number_of_results,
    )

    results = []

    for score, index in zip(
        top_results.values,
        top_results.indices,
    ):
        chunk = chunks[index.item()].copy()
        chunk["score"] = score.item()
        results.append(chunk)

    return results


def print_results(query: str, results: list[dict]) -> None:
    """Display ranked semantic-search results."""
    print("\n" + "=" * 80)
    print(f"QUERY: {query}")
    print("=" * 80)

    for rank, result in enumerate(results, start=1):
        preview = result["text"][:500].replace("\n", " ")

        print(f"\nRESULT {rank}")
        print("-" * 80)
        print(f"Score:         {result['score']:.4f}")
        print(f"Document:      {result['document_name']}")
        print(f"Page:          {result['page_number']}")
        print(f"Chunk ID:      {result['chunk_id']}")
        print(f"Chunk number:  {result['chunk_number']}")
        print(f"Preview:       {preview}...")


def main() -> None:

    query = input("Enter your question: ").strip()

    if not query:
        print("No question entered.")
        return

    print(f"Loading chunks from: {CHUNKS_DIR}")
    chunks = load_chunks(CHUNKS_DIR)
    print(f"Loaded {len(chunks)} chunks.")

    print(f"\nLoading semantic model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    print("\nCreating embeddings and ranking chunks...")
    results = semantic_search(
        query=query,
        chunks=chunks,
        model=model,
    )

    print_results(query, results)


if __name__ == "__main__":
    main()