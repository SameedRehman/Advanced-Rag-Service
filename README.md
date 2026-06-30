# Hybrid RAG Service

A FastAPI service for document ingestion and question answering, combining BM25 keyword search with dense semantic search (Pinecone hybrid index), LLM-based reranking, and a DuckDuckGo web search fallback.

## Features

- Document ingestion for PDF, TXT, and CSV files
- Automatic chunking (1500 characters, 50-character overlap) with preserved source/page metadata
- Hybrid retrieval: BM25 sparse vectors + dense embeddings, blended via a tunable `alpha` parameter
- LLM-based reranking of retrieved chunks before answer generation
- Automatic fallback to live web search when no relevant context is found in the index
- Batched embedding calls for fast ingestion of large files
- Strict JSON responses across all endpoints, including errors

## Architecture

```
Client
  │
  ▼
FastAPI app
  ├── POST /ingest  → detect extension → load + clean text → chunk → batch embed → upsert to Pinecone
  └── POST /answer  → embed query → hybrid retrieval → LLM rerank → relevance check
                        ├── if relevant   → build context from Pinecone matches
                        └── if not relevant → fall back to DuckDuckGo search
                      → generate final answer with Groq LLM → return JSON
```

Both endpoints share the same embedding model, BM25 encoder, Pinecone index, and LLM instance, all initialized once at startup.

## Prerequisites

- Python 3.10+
- A [Pinecone](https://www.pinecone.io/) account and API key
- A [Groq](https://groq.com/) account and API key

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install fastapi uvicorn python-dotenv pydantic
pip install langchain-groq langchain-core langchain-text-splitters langchain-huggingface langchain-community
pip install pinecone pinecone-text langchain-pinecone
pip install pypdf duckduckgo-search
```

> If you plan to support `.docx` files, also install `docx2txt` and add `Docx2txtLoader` back into the loader logic.

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
PINECONE_API_KEY=your_pinecone_api_key
GROQ_API_KEY=your_groq_api_key
```

### 5. Run the server

```bash
uvicorn main:app --reload
```

The API will be available at `http://127.0.0.1:8000`, with interactive docs at `http://127.0.0.1:8000/docs`.

## Usage

### Ingest a document

Upload a file via multipart form data (not JSON):

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -F "file=@your_document.pdf"
```

Response:

```json
{
  "status": "ok",
  "source_file": "your_document.pdf",
  "extension": "pdf",
  "chunk_count": 12,
  "chunk_size": 1500,
  "chunk_overlap": 50
}
```

### Ask a question

```bash
curl -X POST http://127.0.0.1:8000/answer \
  -H "Content-Type: application/json" \
  -d '{"query": "What is this document about?", "alpha": 0.5, "top_k": 10, "top_n": 3}'
```

Response:

```json
{
  "status": "ok",
  "question": "What is this document about?",
  "answer": "...",
  "source": "hybrid_vector_store",
  "alpha": 0.5,
  "best_relevance_score": 8,
  "retrieved_chunks": [ ... ]
}
```

If no `query` is provided, `/answer` reuses the most recently ingested document's text as a fallback query.

### Check service health

```bash
curl http://127.0.0.1:8000/health
```

## Request parameters (`/answer`)

| Parameter | Type  | Default | Description |
|---|---|---|---|
| `query` | string | last ingested text | Question to ask |
| `alpha` | float | `0.5` | Blend weight: `1.0` = pure semantic search, `0.0` = pure keyword search |
| `top_k` | int | `10` | Number of candidates retrieved from Pinecone before reranking |
| `top_n` | int | `3` | Number of chunks kept after LLM reranking, used as final context |

## Important notes before production use

- **BM25 fitting**: On first run, BM25 is fit on a small placeholder corpus and saved to `bm25_params.json`. Delete this file and re-run after ingesting your real documents so keyword search is meaningful, or add a dedicated refit step against your full corpus.
- **PDF text cleanup**: Some PDFs (especially those exported from design tools) extract text with a space between every character. A cleanup pass handles this automatically, but documents ingested before this fix should be re-ingested.
- **Garbled or malformed PDFs**: If a PDF fails to load with an error referencing `IndirectObject`, it likely has a malformed `/MediaBox`. Upgrade `pypdf`, or add a fallback loader such as `PyMuPDFLoader` for problem files.
- **Relevance threshold**: `/answer` only trusts vector store results if the LLM reranker scores the best match at or above `RELEVANCE_THRESHOLD` (default `4`/10). Otherwise it falls back to web search. Tune this constant based on your data.
- **Single-user state**: The "last ingested query" fallback is stored as a single in-memory value, not per-session. Fine for local testing; not safe for concurrent multi-user production use without modification.
- **Scanned/image-only PDFs**: Text inside images or illustrations is not extracted. Add OCR (e.g. `pytesseract` or `unstructured`) if your documents require it.

## Project structure

```
.
├── main.py              # FastAPI app, all endpoints and pipeline logic
├── bm25_params.json      # Persisted BM25 vocabulary (generated on first run)
├── uploaded_docs/         # Temporary storage for uploads (cleared after processing)
├── .env                  # API keys (not committed)
└── README.md
```

## License

Add your license of choice here.
