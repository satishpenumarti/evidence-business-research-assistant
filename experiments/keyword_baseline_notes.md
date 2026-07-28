\# Keyword Retrieval Baseline Notes



\## Purpose



This experiment evaluates the project's initial exact keyword-frequency retrieval baseline.



The baseline was created to verify that the project can successfully:



\- load the processed document chunks;

\- accept a user query;

\- score chunks using query-term frequency;

\- rank the chunks;

\- return the top five results with source metadata.



It is intentionally a simple baseline and is not intended to be the final retrieval approach.



\## Test Corpus



The current corpus contains Microsoft annual reports for:



\- 2023

\- 2024

\- 2025



The reports were extracted at the page level, cleaned, and split into overlapping character-based chunks.



Current chunking configuration:



\- Chunk size: 1,200 characters

\- Chunk overlap: 200 characters



\## Test Query



> What were the main drivers of Microsoft revenue growth?



\## Observed Results



The keyword retriever ran successfully and returned five ranked chunks.



However, several of the highest-ranked results focused on topics such as:



\- revenue recognition;

\- customer agreements;

\- performance obligations;

\- variable consideration;

\- audit and accounting language.



These passages contained words from the query, especially the word "revenue," but they did not answer the analytical question about Microsoft's actual business drivers of revenue growth.



\## Root Cause



The baseline scores chunks by counting exact occurrences of query words.



It does not understand the meaning or context of the query.



As a result, it cannot reliably distinguish between:



\- revenue growth; and

\- revenue recognition.



Additional limitations include:



\- common stopwords are included in scoring;

\- term frequency is not normalized;

\- rare and informative terms are not weighted more heavily;

\- phrase matching is not used;

\- stemming or lemmatization is not used;

\- related words such as "driver," "drivers," and "driven" are treated separately;

\- conceptually related language is not recognized;

\- overlapping chunks may produce near-duplicate results;

\- character-based chunks may split sentences, paragraphs, headings, or tables.



\## Conclusion



The keyword-retrieval script works technically as an end-to-end baseline.



However, retrieval relevance is poor for analytical business questions because exact word matching does not capture semantic meaning.



The next experiment will implement semantic retrieval using embeddings and compare its top-five results with this keyword baseline.



No numerical improvement claim will be made until a labelled evaluation dataset and retrieval metrics are created.

