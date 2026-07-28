# Evidence-Based Business Research Assistant

A Python information-retrieval project that compares keyword and semantic search across Microsoft annual reports while preserving document-, page-, and chunk-level source traceability.

## Overview

This project demonstrates how business questions can be matched to relevant evidence from annual reports using two retrieval approaches:

- Keyword retrieval based on lexical token matching
- Semantic retrieval using sentence embeddings

The system processes Microsoft annual reports for fiscal years 2023, 2024, and 2025, splits the extracted text into overlapping chunks, retrieves the top matching evidence, and evaluates retrieval quality using labelled questions.

## Business Problem

Business analysts often need to locate evidence across long annual reports. Traditional keyword search can miss relevant passages when the report uses different wording from the question.

This project compares a simple keyword baseline with semantic search to measure whether embeddings improve evidence retrieval.

## Architecture

```text
Microsoft Annual Reports (PDFs)
              |
              v
       Text Extraction
              |
              v
 Character-Based Chunking
   846 chunks + metadata
              |
        +-----+-----+
        |           |
        v           v
 Keyword        Semantic
 Retrieval      Retrieval
 Token          Sentence Embeddings
 Matching       all-MiniLM-L6-v2
        |           |
        +-----+-----+
              |
              v
    Top-5 Relevant Chunks
              |
              v
    Retrieval Evaluation
 Hit Rate@5, Recall@5, MRR@5
              |
              v
 Evidence with Document,
 Page and Chunk Citations
```

## Dataset

The project uses Microsoft annual reports for fiscal years:

- 2023
- 2024
- 2025

The reports are not included in this repository. Download the PDFs separately and place them in:

```text
data/raw/
```

## Chunking Strategy

The extracted annual-report text is divided into overlapping character-based chunks:

- Chunk size: 1,200 characters
- Overlap: 200 characters
- Total generated chunks: 846

Each chunk preserves metadata including:

- Document name
- Page number
- Chunk number
- Chunk ID
- Text content

## Retrieval Approaches

### Keyword Retrieval

The keyword baseline tokenizes the question and scores chunks using matching words.

This approach is transparent and easy to interpret, but it may miss conceptually relevant evidence that uses different wording.

### Semantic Retrieval

Semantic retrieval uses the Hugging Face sentence-transformer model:

```text
all-MiniLM-L6-v2
```

The model converts questions and chunks into 384-dimensional embeddings and ranks chunks using vector similarity.

## Evaluation

The evaluation dataset contains 10 labelled business questions with relevant chunk IDs.

The project compares both retrievers using:

- Hit Rate@5
- Recall@5
- Mean Reciprocal Rank at 5 (MRR@5)

## Results

| Retriever | Hit Rate@5 | Recall@5 | MRR@5 |
|---|---:|---:|---:|
| Keyword | 0.500 | 0.267 | 0.375 |
| Semantic | 0.600 | 0.300 | 0.408 |

Semantic retrieval performed better than keyword retrieval on all three aggregate metrics.

These results come from a small 10-question evaluation set. Questions q01 through q05 were manually audited, while q06 through q10 were not fully audited.

## Project Structure

```text
evidence-business-research-assistant/
|
|-- data/
|   |-- chunks/
|   |-- clean/
|   |-- evaluation/
|   |-- processed/
|   `-- raw/
|
|-- experiments/
|-- src/
|   |-- evaluation/
|   |-- ingestion/
|   `-- retrieval/
|
|-- tests/
|-- .gitignore
|-- README.md
`-- requirements.txt
```

## Installation

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

## How to Run

Extract text from the annual reports:

```powershell
python .\src\ingestion\extract_pdfs.py
```

Clean the extracted documents:

```powershell
python .\src\ingestion\clean_documents.py
```

Create chunks:

```powershell
python .\src\ingestion\create_chunks.py
```

Run the keyword retriever:

```powershell
python .\src\retrieval\keyword_search.py
```

Run the semantic retriever:

```powershell
python .\src\retrieval\semantic_search.py
```

Run the retrieval evaluation:

```powershell
python .\src\evaluation\evaluate_retrieval.py
```

Validate the labelled evaluation JSON:

```powershell
python -m json.tool .\data\evaluation\retrieval_queries.json
```

## Technologies

- Python
- PyMuPDF
- NumPy
- Hugging Face
- Sentence Transformers
- Semantic Search
- Information Retrieval
- JSON

## Limitations

- The evaluation set contains only 10 questions.
- Only q01 through q05 were manually audited.
- Character-based chunking may create partial or overlapping passages.
- The system retrieves evidence but does not yet generate final natural-language answers.
- This is a portfolio prototype, not a production-ready RAG application.

## Future Improvements

- Sentence-aware or semantic chunking
- Larger and fully audited evaluation dataset
- Hybrid keyword and semantic retrieval
- Reranking
- Answer generation with citations
- Automated tests and continuous integration

## Resume Highlights

- Built an evidence-based business research assistant in Python using keyword search, Hugging Face embeddings, and semantic retrieval across 846 annual-report chunks.
- Created a labelled retrieval evaluation framework using Hit Rate@5, Recall@5, and MRR@5.
- Improved retrieval quality with semantic search while preserving document-, page-, and chunk-level source traceability.
