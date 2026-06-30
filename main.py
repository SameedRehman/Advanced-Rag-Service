import os
import json
import logging
from pathlib import Path
from contextlib import asynccontextmanager
from uuid import uuid4
from typing import List, Optional

from fastapi import FastAPI, HTTPException, UploadFile, File, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.tools import DuckDuckGoSearchRun
from pinecone_text.sparse import BM25Encoder

# Document loaders
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    PyMuPDFLoader
)

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag-app")

HYBRID_INDEX_NAME = "learning-384-hybrid"
EMBED_DIM = 384
BM25_PARAMS_PATH = "bm25_params.json"
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 50
UPLOAD_DIR = "uploaded_docs"
RELEVANCE_THRESHOLD = 4  # out of 10 — below this, treat vector-store results as "not found"

# Globals populated at startup
HYBRID_INDEX = None
EMBEDDING_MODEL = None
BM25 = None
LLM: ChatGroq | None = None

LAST_INGESTED_QUERY: Optional[str] = None
ingested_queries: List[dict] = []

os.makedirs(UPLOAD_DIR, exist_ok=True)

# NOTE: only these extensions have actual loaders wired up below.
# .docx was previously listed but had no loader/import — removed
# until Docx2txtLoader is added back in.
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".csv"}


def detect_file_extension(filename: str) -> str:
    """
    Detect and normalize a document's file extension.
    Returns one of: 'pdf', 'txt', 'csv'
    Raises ValueError for unsupported types.
    """
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{ext}'. "
            f"Supported types: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    return ext.lstrip(".")


def clean_pdf_text(text: str) -> str:
    """
    Fixes a common PDF extraction artifact where embedded/custom fonts
    cause every character to be separated by a space (e.g. 'C e r t'
    instead of 'Cert'). Pattern: single space = inside a word,
    double space = between words.
    """
    if "  " in text and text.count(" ") > len(text) * 0.3:
        words = text.split("  ")  # split on double-space = word boundary
        fixed_words = [w.replace(" ", "") for w in words]
        return " ".join(fixed_words)
    return text



def load_document(file_path: str, ext: str):
    """
    Load a document into LangChain Document objects based on its
    detected extension. Falls back to PyMuPDFLoader for PDFs that
    pypdf can't parse (common with illustration-heavy/malformed PDFs).
    """
    try:
        if ext == "pdf":
            loader = PyPDFLoader(file_path)
        elif ext == "txt":
            loader = TextLoader(file_path, encoding="utf-8")
        elif ext == "csv":
            loader = CSVLoader(file_path)
        else:
            raise ValueError(f"No loader configured for extension '{ext}'")

        documents = loader.load()

    except Exception as primary_exc:
        if ext == "pdf":
            logger.warning(
                "PyPDFLoader failed (%s) — retrying with PyMuPDFLoader fallback",
                primary_exc,
            )
            try:
                documents = PyMuPDFLoader(file_path).load()
            except Exception as fallback_exc:
                raise ValueError(
                    f"Both PyPDFLoader and PyMuPDFLoader failed. "
                    f"Primary: {primary_exc} | Fallback: {fallback_exc}"
                )
        else:
            raise ValueError(f"Loader for extension '{ext}' failed: {type(primary_exc).__name__}: {primary_exc}")

    if ext == "pdf":
        for doc in documents:
            doc.page_content = clean_pdf_text(doc.page_content)

    return documents


def chunk_document(documents, source_filename: str):
    """
    Split loaded documents into chunks of chunk_size=1500 with
    chunk_overlap=50, while preserving metadata about where each
    chunk came from (source file, page/chapter, chunk position).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    split_docs = splitter.split_documents(documents)
    total_chunks = len(split_docs)

    chunks = []
    for idx, doc in enumerate(split_docs):
        # PyPDFLoader sets metadata["page"]; other loaders may not.
        page_number = doc.metadata.get("page", None)

        metadata = {
            "source_file": source_filename,
            "page_number": page_number,        # None if not applicable (e.g. txt/csv)
            "chunk_index": idx,
            "total_chunks": total_chunks,
        }
        chunks.append({"text": doc.page_content, "metadata": metadata})

    return chunks


def init_hybrid_search():
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise RuntimeError("PINECONE_API_KEY not set in environment")

    pc = Pinecone(api_key=api_key)

    if HYBRID_INDEX_NAME not in pc.list_indexes().names():
        logger.info("Creating hybrid Pinecone index '%s' (dim=%d, dotproduct)", HYBRID_INDEX_NAME, EMBED_DIM)
        pc.create_index(
            name=HYBRID_INDEX_NAME,
            dimension=EMBED_DIM,
            metric="dotproduct",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )

    hybrid_index = pc.Index(HYBRID_INDEX_NAME)

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    bm25 = BM25Encoder()
    if os.path.exists(BM25_PARAMS_PATH):
        logger.info("Loading existing BM25 params from %s", BM25_PARAMS_PATH)
        bm25.load(BM25_PARAMS_PATH)
    else:
        logger.warning(
            "No BM25 params found at %s — fitting on a placeholder corpus. "
            "Refit on your real corpus before relying on this in production.",
            BM25_PARAMS_PATH,
        )
        bm25.fit(["replace", "this", "with", "your", "real", "document", "corpus"])
        bm25.dump(BM25_PARAMS_PATH)

    return hybrid_index, embedding_model, bm25


def hybrid_scale(dense: list, sparse: dict, alpha: float):
    """Pre-weight dense/sparse vectors so Pinecone's dotproduct query
    produces a blended score. alpha=1.0 -> pure dense, alpha=0.0 -> pure
    sparse, alpha=0.5 -> even 50/50 blend."""
    hs = {
        "indices": sparse["indices"],
        "values": [v * (1 - alpha) for v in sparse["values"]],
    }
    hd = [v * alpha for v in dense]
    return hd, hs


def init_llm():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set in environment")
    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.3,
        max_tokens=300,
        max_retries=2,
    )


def llm_rerank(query: str, candidates: List[dict], top_n: int = 3):
    """
    Ask the LLM to score each retrieved candidate's relevance to the
    query (0-10). Returns (ranked_candidates, best_score) — best_score
    is used by the caller to decide whether the retrieved context is
    actually usable, or whether to fall back to web search.
    """
    if not candidates:
        return [], 0

    numbered = "\n\n".join(
        f"[{i}] {c['text'][:500]}" for i, c in enumerate(candidates)
    )

    rerank_prompt = (
        "You are a relevance ranking assistant. Given a question and a "
        "list of numbered text candidates, score each candidate's "
        "relevance to the question from 0 (irrelevant) to 10 (highly relevant).\n\n"
        f"Question: {query}\n\n"
        f"Candidates:\n{numbered}\n\n"
        "Respond ONLY with a JSON array of objects like "
        '[{"index": 0, "score": 7}, {"index": 1, "score": 2}], '
        "with one entry per candidate, no other text."
    )

    try:
        result = LLM.invoke(rerank_prompt)
        raw = getattr(result, "content", str(result)).strip()
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        scores = json.loads(raw)

        scored = []
        for entry in scores:
            idx = entry.get("index")
            score = entry.get("score", 0)
            if idx is not None and 0 <= idx < len(candidates):
                scored.append((score, candidates[idx]))

        scored.sort(key=lambda x: x[0], reverse=True)
        best_score = scored[0][0] if scored else 0
        ranked = [c for _, c in scored[:top_n]]
        return (ranked if ranked else candidates[:top_n]), best_score

    except Exception:
        logger.exception("LLM reranking failed — falling back to original retrieval order")
        return candidates[:top_n], 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    global HYBRID_INDEX, EMBEDDING_MODEL, BM25, LLM

    try:
        HYBRID_INDEX, EMBEDDING_MODEL, BM25 = init_hybrid_search()
        logger.info("Hybrid search initialized successfully.")
    except Exception:
        logger.exception("Failed to initialize hybrid search at startup.")
        HYBRID_INDEX, EMBEDDING_MODEL, BM25 = None, None, None

    try:
        LLM = init_llm()
        logger.info("LLM initialized successfully.")
    except Exception:
        logger.exception("Failed to initialize LLM at startup.")
        LLM = None

    yield

    HYBRID_INDEX, EMBEDDING_MODEL, BM25, LLM = None, None, None, None


app = FastAPI(title="Advanced Hybrid RAG Service", lifespan=lifespan)


@app.exception_handler(Exception)
async def json_only_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception")
    return JSONResponse(
        status_code=500,
        content={"status": "error", "detail": str(exc)},
    )


@app.exception_handler(HTTPException)
async def json_http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"status": "error", "detail": exc.detail},
    )


class AnswerRequest(BaseModel):
    query: Optional[str] = Field(
        None, description="Question to answer. If omitted, uses the last ingested query."
    )
    alpha: float = Field(0.5, ge=0.0, le=1.0, description="Blend weight: 1.0=pure dense, 0.0=pure BM25")
    top_k: int = Field(10, ge=1, le=50, description="Candidates pulled from Pinecone before reranking")
    top_n: int = Field(3, ge=1, le=20, description="Final number of chunks kept after LLM reranking")


def require_hybrid():
    if HYBRID_INDEX is None or EMBEDDING_MODEL is None or BM25 is None:
        raise HTTPException(
            status_code=503,
            detail="Hybrid search is not available. Check PINECONE_API_KEY and server logs.",
        )


def require_llm():
    if LLM is None:
        raise HTTPException(
            status_code=503,
            detail="LLM is not available. Check GROQ_API_KEY and server logs.",
        )


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    """
    Accepts a document upload (.pdf, .txt, .csv), detects its
    extension, loads it, cleans garbled PDF text if needed, splits it
    into 1500-char chunks (50 overlap), preserves source/page metadata
    per chunk, embeds each chunk (dense + BM25 sparse) in batches, and
    upserts into the hybrid index.
    """
    global LAST_INGESTED_QUERY
    require_hybrid()

    # --- Task 1: detect extension ---
    try:
        ext = detect_file_extension(file.filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # Save upload to disk (loaders need a real file path)
    saved_path = os.path.join(UPLOAD_DIR, f"{uuid4()}_{file.filename}")
    try:
        contents = await file.read()
        with open(saved_path, "wb") as f:
            f.write(contents)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save upload: {exc}")

    # --- Load + Task 2/3: chunk with preserved metadata ---
    try:
        documents = load_document(saved_path, ext)
        chunks = chunk_document(documents, source_filename=file.filename)
    except Exception as exc:
        logger.exception("Failed to load/chunk document")
        raise HTTPException(status_code=500, detail=f"Failed to process document: {exc}")
    finally:
        if os.path.exists(saved_path):
            os.remove(saved_path)

    if not chunks:
        raise HTTPException(status_code=400, detail="No extractable text found in document.")

    # --- Embed all chunks in ONE batched call instead of looping per chunk ---
    texts = [chunk["text"] for chunk in chunks]

    try:
        dense_vecs = EMBEDDING_MODEL.embed_documents(texts)   # batched dense embeddings
        sparse_vecs = BM25.encode_documents(texts)             # batched sparse vectors
    except Exception as exc:
        logger.exception("Embedding failed")
        raise HTTPException(status_code=500, detail=f"Embedding failed: {exc}")

    vectors = []
    for chunk, dense_vec, sparse_vec in zip(chunks, dense_vecs, sparse_vecs):
        record_id = str(uuid4())
        vectors.append({
            "id": record_id,
            "values": dense_vec,
            "sparse_values": sparse_vec,
            "metadata": {**chunk["metadata"], "text": chunk["text"]},
        })

    try:
        for i in range(0, len(vectors), 100):
            HYBRID_INDEX.upsert(vectors=vectors[i:i + 100])
    except Exception as exc:
        logger.exception("Failed to upsert chunks into hybrid index")
        raise HTTPException(status_code=500, detail=f"Failed to store vectors: {exc}")

    ingested_queries.append({"file": file.filename, "chunk_count": len(chunks)})
    LAST_INGESTED_QUERY = chunks[0]["text"][:200]  # rough fallback context for /answer

    return JSONResponse(content={
        "status": "ok",
        "source_file": file.filename,
        "extension": ext,
        "chunk_count": len(chunks),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
    })


@app.post("/answer")
async def answer(req: AnswerRequest = AnswerRequest()):
    """
    Hybrid retrieval (BM25 + dense, blended by alpha) -> LLM reranking
    of top_k candidates down to top_n -> relevance check -> falls back
    to DuckDuckGo web search if nothing relevant was found in the
    vector store -> final answer generation. Always returns strict
    JSON.
    """
    require_hybrid()
    require_llm()

    query_text = req.query or LAST_INGESTED_QUERY
    if not query_text:
        raise HTTPException(
            status_code=400,
            detail="No query provided and nothing has been ingested yet.",
        )

    # --- Hybrid retrieval ---
    try:
        dense_vec = EMBEDDING_MODEL.embed_query(query_text)
        sparse_vec = BM25.encode_queries([query_text])[0]
        scaled_dense, scaled_sparse = hybrid_scale(dense_vec, sparse_vec, req.alpha)

        results = HYBRID_INDEX.query(
            vector=scaled_dense,
            sparse_vector=scaled_sparse,
            top_k=req.top_k,
            include_metadata=True,
        )
    except Exception as exc:
        logger.exception("Hybrid retrieval failed")
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {exc}")

    matches = results.get("matches", [])
    candidates = [
        {
            "text": m["metadata"].get("text", ""),
            "metadata": {k: v for k, v in m["metadata"].items() if k != "text"},
            "score": m.get("score"),
        }
        for m in matches if m.get("metadata")
    ]

    # --- Task 5: LLM reranking (also returns relevance of best match) ---
    reranked, best_score = llm_rerank(query_text, candidates, top_n=req.top_n) if candidates else ([], 0)

    if reranked and best_score >= RELEVANCE_THRESHOLD:
        source = "hybrid_vector_store"
    else:
        # Nothing relevant enough in the index — fall back to web search
        try:
            ddg = DuckDuckGoSearchRun()
            web_result = str(ddg.run(query_text))
            reranked = [{"text": web_result, "metadata": {"source": "web_search"}, "score": None}]
            source = "web_search"
        except Exception:
            logger.exception("Web search fallback failed")
            reranked = []
            source = "none"

    context_blocks = []
    for c in reranked:
        meta = c.get("metadata", {})
        tag = f"(source: {meta.get('source_file', meta.get('source', 'unknown'))}"
        if meta.get("page_number") is not None:
            tag += f", page {meta['page_number']}"
        tag += ")"
        context_blocks.append(f"{c['text']} {tag}")

    context = "\n\n".join(context_blocks)

    prompt = PromptTemplate(
        template=(
            "You are a helpful assistant. Use the following context to answer "
            "the question. If the context is irrelevant or empty, answer from "
            "general knowledge and say so.\n\n"
            "Context:\n{context}\n\nQuestion:\n{question}"
        ),
        input_variables=["context", "question"],
    )
    prompt_text = prompt.format(context=context, question=query_text)

    try:
        result = LLM.invoke(prompt_text)
        answer_text = getattr(result, "content", str(result))
    except Exception as exc:
        logger.exception("LLM generation failed")
        raise HTTPException(status_code=500, detail=f"LLM generation failed: {exc}")

    return JSONResponse(content={
        "status": "ok",
        "question": query_text,
        "answer": answer_text,
        "source": source,
        "alpha": req.alpha,
        "best_relevance_score": best_score,
        "retrieved_chunks": reranked,
    })


@app.get("/health")
async def health():
    return JSONResponse(content={
        "hybrid_index": HYBRID_INDEX is not None,
        "llm": LLM is not None,
        "last_ingested_query": LAST_INGESTED_QUERY,
    })