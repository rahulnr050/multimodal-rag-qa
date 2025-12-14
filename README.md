### Multi-Modal Retrieval-Augmented Generation (RAG) System
## Overview

This project implements a multi-modal Retrieval-Augmented Generation (RAG) pipeline that ingests complex documents and enables context-grounded, citation-aware question answering.

### The system supports:

Text extraction

Table parsing

Image OCR (optional)

Smart chunking

Vector-based retrieval

Hybrid search and reranking (Bonus)

Summarization and evaluation (Bonus)

A CLI-based demo application is provided to safely demonstrate all functionality.

### Objectives

The system was designed to meet the following objectives:

Develop a document ingestion pipeline for text, tables, images (OCR)

Create a chunking and embedding strategy for multi-modal data

Build a vector-based retrieval system

Implement a QA chatbot with citation-backed answers

Provide an evaluation suite to measure retrieval latency and consistency

### Bonus (Excellence Track):

Hybrid retrieval (RRF)

Cross-modal reranking

Document summarization

Evaluation metrics (CLI)

### Project Architecture
multimodal_rag/
│
├── ingest.py              # Multi-modal document ingestion
├── vector_store.py        # Chunking + embeddings + vector DB
├── qa.py                  # QA pipeline with citations
├── main.py                # CLI demo entry point
│
├── hybrid_search.py       # BONUS: Hybrid retrieval (RRF)
├── rerank.py              # BONUS: Cross-modal reranking
├── summarizer.py          # BONUS: Context summarization
├── evaluation.py          # BONUS: Retrieval evaluation (CLI)
│
├── data/pdfs
│   └── qatar_test_document.pdf      # Input documents
│
├── requirements.txt
├── README.md
└── .venv/

### System Flow

Ingestion

Extracts text, tables, and metadata from documents

Images can be OCR-processed when required

Chunking

Semantic chunking using recursive splitting

Metadata preserved (page number, content type)

Embedding & Indexing

Unified vector space using sentence embeddings

FAISS-based vector index

Retrieval

Semantic search

Hybrid retrieval (Reciprocal Rank Fusion) (Bonus)

Cross-modal reranking (Bonus)

Answer Generation

Context-grounded LLM responses

Page-level source citations

Evaluation

Measures retrieval latency and consistency (Bonus)

### Setup Instructions
1️⃣ Create and activate virtual environment

python -m venv .venv
.venv\Scripts\Activate.ps1

2️⃣ Install dependencies
pip install -r requirements.txt

3️⃣ Set environment variable

$env:OPENAI_API_KEY="your_api_key"

▶️ Running the Demo
python main.py

What happens:

Documents are ingested

Vector database is created

Retrieval evaluation runs

Interactive QA loop starts

### Example Interaction

Ask a question (or type 'exit'):
> What is the purpose of this document?

--- Answer ---
The document provides an overview of the IMF Article IV consultation with Qatar...

--- Sources ---
[1] Page 1 | Type: text
[2] Page 72 | Type: text

--- Context Summary ---
This document outlines the IMF’s assessment of Qatar’s economy...

### Evaluation (Bonus)

The system includes a CLI-based evaluation module to benchmark retrieval:

Documents retrieved

Retrieval latency per query

Example output:

Query: Summarize the key topics
Docs Retrieved: 5
Latency (sec): 0.007

### Design Decisions

CLI-first design ensures stability and avoids UI breakage

No aggressive rewriting to preserve factual grounding

Hybrid retrieval + reranking improves precision without fine-tuning

Modular architecture for easy extension

### Known Limitations

OCR quality depends on source document quality

No model fine-tuning (intentionally avoided)

Image embeddings are metadata-based (extensible)


### Conclusion

This project demonstrates a production-ready, extensible multi-modal RAG pipeline with strong emphasis on grounding, transparency, and evaluation.
It fulfills all core requirements and includes safe, well-integrated bonus features.