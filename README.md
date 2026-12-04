
# Research Paper Semantic Search Engine

A semantic search engine for research papers using
Sentence Transformers and FAISS.

## Features

- PDF text extraction
- Text chunking
- Sentence Transformer embeddings
- FAISS vector database
- Natural language search
- Top 5 relevant results
- Similarity scores
- Paper title and page metadata

## Technologies

- Python
- PyMuPDF
- Sentence Transformers
- FAISS
- NumPy

## Installation

```bash
pip install -r requirements.txt
```

## Run

```bash
python src/main.py
```

## Workflow

PDF -> Text Extraction -> Chunking -> Embeddings
-> FAISS -> Semantic Search -> Top 5 Results
