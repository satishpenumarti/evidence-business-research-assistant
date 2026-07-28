from __future__ import annotations

import json
import sys
from pathlib import Path

from sentence_transformers import SentenceTransformer, util


# Make imports work when this file is executed directly from PowerShell.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.retrieval.keyword_search import (  # noqa: E402
    keyword_search,
    load_chunks,
)
from src.retrieval.semantic_search import MODEL_NAME  # noqa: E402


TOP_K = 5

EVALUATION_FILE = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "retrieval_queries.json"
)


def load_evaluation_queries(
    evaluation_file: Path = EVALUATION_FILE,
) -> list[dict]:
    """Load and validate the labelled retrieval evaluation questions."""
    if not evaluation_file.exists():
        raise FileNotFoundError(
            f"Evaluation file was not found: {evaluation_file}"
        )

    with evaluation_file.open("r", encoding="utf-8") as file:
        evaluation_queries = json.load(file)

    if not isinstance(evaluation_queries, list):
        raise ValueError(
            "The evaluation file must contain a top-level JSON list."
        )

    if not evaluation_queries:
        raise ValueError("The evaluation file contains no questions.")

    required_fields = {
        "query_id",
        "query",
        "relevant_chunk_ids",
    }

    for index, record in enumerate(evaluation_queries, start=1):
        if not isinstance(record, dict):
            raise ValueError(
                f"Evaluation record {index} must be a JSON object."
            )

        missing_fields = required_fields - record.keys()

        if missing_fields:
            raise ValueError(
                f"Evaluation record {index} is missing fields: "
                f"{sorted(missing_fields)}"
            )

        if not isinstance(record["query_id"], str):
            raise ValueError(
                f"Record {index}: query_id must be a string."
            )

        if not isinstance(record["query"], str):
            raise ValueError(
                f"Record {index}: query must be a string."
            )

        if not isinstance(record["relevant_chunk_ids"], list):
            raise ValueError(
                f"Record {index}: relevant_chunk_ids must be a list."
            )

        if not record["relevant_chunk_ids"]:
            raise ValueError(
                f"Record {index}: relevant_chunk_ids cannot be empty."
            )

    return evaluation_queries


def validate_relevant_chunk_ids(
    evaluation_queries: list[dict],
    chunks: list[dict],
) -> None:
    """Confirm every labelled relevant chunk exists in the corpus."""
    corpus_chunk_ids = {
        chunk["chunk_id"]
        for chunk in chunks
    }

    missing_chunk_ids: list[str] = []

    for record in evaluation_queries:
        for chunk_id in record["relevant_chunk_ids"]:
            if chunk_id not in corpus_chunk_ids:
                missing_chunk_ids.append(chunk_id)

    if missing_chunk_ids:
        unique_missing_ids = sorted(set(missing_chunk_ids))

        formatted_ids = "\n".join(
            f"  - {chunk_id}"
            for chunk_id in unique_missing_ids
        )

        raise ValueError(
            "Some labelled relevant chunk IDs were not found "
            "in data/chunks:\n"
            f"{formatted_ids}"
        )


def create_chunk_embeddings(
    chunks: list[dict],
    model: SentenceTransformer,
):
    """Create normalized embeddings for all chunks once."""
    chunk_texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = model.encode(
        chunk_texts,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    return embeddings


def semantic_search_with_embeddings(
    query: str,
    chunks: list[dict],
    model: SentenceTransformer,
    chunk_embeddings,
    top_k: int = TOP_K,
) -> list[dict]:
    """Rank chunks using precomputed semantic embeddings."""
    query_embedding = model.encode(
        query,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    similarity_scores = util.cos_sim(
        query_embedding,
        chunk_embeddings,
    )[0]

    number_of_results = min(
        top_k,
        len(chunks),
    )

    top_results = similarity_scores.topk(
        k=number_of_results
    )

    results: list[dict] = []

    for score, index in zip(
        top_results.values,
        top_results.indices,
    ):
        chunk = chunks[index.item()].copy()
        chunk["score"] = score.item()
        results.append(chunk)

    return results


def calculate_metrics(
    retrieved_results: list[dict],
    relevant_chunk_ids: list[str],
) -> dict:
    """Calculate Hit Rate, Recall, and MRR for one query."""
    retrieved_chunk_ids = [
        result["chunk_id"]
        for result in retrieved_results
    ]

    relevant_ids = set(relevant_chunk_ids)

    retrieved_relevant_ids = [
        chunk_id
        for chunk_id in retrieved_chunk_ids
        if chunk_id in relevant_ids
    ]

    hit_rate = 1.0 if retrieved_relevant_ids else 0.0

    recall = (
        len(set(retrieved_relevant_ids))
        / len(relevant_ids)
    )

    reciprocal_rank = 0.0

    for rank, chunk_id in enumerate(
        retrieved_chunk_ids,
        start=1,
    ):
        if chunk_id in relevant_ids:
            reciprocal_rank = 1.0 / rank
            break

    return {
        "hit_rate": hit_rate,
        "recall": recall,
        "mrr": reciprocal_rank,
        "retrieved_chunk_ids": retrieved_chunk_ids,
        "matched_chunk_ids": retrieved_relevant_ids,
    }


def print_query_result(
    query_id: str,
    query: str,
    retriever_name: str,
    metrics: dict,
) -> None:
    """Print evaluation results for one query and retriever."""
    print(f"\n{retriever_name}")
    print("-" * 80)
    print(f"Hit Rate@{TOP_K}: {metrics['hit_rate']:.3f}")
    print(f"Recall@{TOP_K}:   {metrics['recall']:.3f}")
    print(f"MRR@{TOP_K}:      {metrics['mrr']:.3f}")

    print("Retrieved chunk IDs:")

    for rank, chunk_id in enumerate(
        metrics["retrieved_chunk_ids"],
        start=1,
    ):
        match_indicator = (
            " <-- relevant"
            if chunk_id in metrics["matched_chunk_ids"]
            else ""
        )

        print(
            f"  {rank}. {chunk_id}"
            f"{match_indicator}"
        )


def calculate_aggregate_metrics(
    query_results: list[dict],
) -> dict:
    """Calculate average metrics across all questions."""
    number_of_queries = len(query_results)

    if number_of_queries == 0:
        raise ValueError(
            "Cannot calculate aggregate metrics "
            "without query results."
        )

    return {
        "hit_rate": sum(
            result["hit_rate"]
            for result in query_results
        )
        / number_of_queries,
        "recall": sum(
            result["recall"]
            for result in query_results
        )
        / number_of_queries,
        "mrr": sum(
            result["mrr"]
            for result in query_results
        )
        / number_of_queries,
    }


def print_aggregate_results(
    keyword_metrics: dict,
    semantic_metrics: dict,
) -> None:
    """Print the final retriever comparison."""
    print("\n" + "=" * 80)
    print("AGGREGATE RETRIEVAL RESULTS")
    print("=" * 80)

    header = (
        f"{'Retriever':<15}"
        f"{f'Hit Rate@{TOP_K}':>15}"
        f"{f'Recall@{TOP_K}':>15}"
        f"{f'MRR@{TOP_K}':>15}"
    )

    print(header)
    print("-" * len(header))

    print(
        f"{'Keyword':<15}"
        f"{keyword_metrics['hit_rate']:>15.3f}"
        f"{keyword_metrics['recall']:>15.3f}"
        f"{keyword_metrics['mrr']:>15.3f}"
    )

    print(
        f"{'Semantic':<15}"
        f"{semantic_metrics['hit_rate']:>15.3f}"
        f"{semantic_metrics['recall']:>15.3f}"
        f"{semantic_metrics['mrr']:>15.3f}"
    )


def main() -> None:
    """Evaluate keyword and semantic retrieval on labelled questions."""
    print("Retrieval evaluation started.")
    print(f"Evaluation file: {EVALUATION_FILE}")

    evaluation_queries = load_evaluation_queries()

    print(
        f"Loaded {len(evaluation_queries)} "
        "evaluation questions."
    )

    print("\nLoading document chunks...")
    chunks = load_chunks()

    print(f"Loaded {len(chunks)} chunks.")

    validate_relevant_chunk_ids(
        evaluation_queries=evaluation_queries,
        chunks=chunks,
    )

    print(
        "All labelled relevant chunk IDs "
        "were found in the corpus."
    )

    print(f"\nLoading semantic model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    print(
        "\nCreating semantic embeddings once "
        "for the entire corpus..."
    )

    chunk_embeddings = create_chunk_embeddings(
        chunks=chunks,
        model=model,
    )

    print(
        "Chunk embedding shape: "
        f"{tuple(chunk_embeddings.shape)}"
    )

    keyword_query_results: list[dict] = []
    semantic_query_results: list[dict] = []

    for record in evaluation_queries:
        query_id = record["query_id"]
        query = record["query"]
        relevant_chunk_ids = record["relevant_chunk_ids"]

        print("\n" + "=" * 80)
        print(f"{query_id}: {query}")
        print("=" * 80)

        keyword_results = keyword_search(
            query=query,
            chunks=chunks,
            top_k=TOP_K,
        )

        semantic_results = semantic_search_with_embeddings(
            query=query,
            chunks=chunks,
            model=model,
            chunk_embeddings=chunk_embeddings,
            top_k=TOP_K,
        )

        keyword_metrics = calculate_metrics(
            retrieved_results=keyword_results,
            relevant_chunk_ids=relevant_chunk_ids,
        )

        semantic_metrics = calculate_metrics(
            retrieved_results=semantic_results,
            relevant_chunk_ids=relevant_chunk_ids,
        )

        keyword_query_results.append(keyword_metrics)
        semantic_query_results.append(semantic_metrics)

        print_query_result(
            query_id=query_id,
            query=query,
            retriever_name="KEYWORD RETRIEVAL",
            metrics=keyword_metrics,
        )

        print_query_result(
            query_id=query_id,
            query=query,
            retriever_name="SEMANTIC RETRIEVAL",
            metrics=semantic_metrics,
        )

    aggregate_keyword_metrics = calculate_aggregate_metrics(
        keyword_query_results
    )

    aggregate_semantic_metrics = calculate_aggregate_metrics(
        semantic_query_results
    )

    print_aggregate_results(
        keyword_metrics=aggregate_keyword_metrics,
        semantic_metrics=aggregate_semantic_metrics,
    )

    print("\nRetrieval evaluation completed successfully.")


if __name__ == "__main__":
    main()