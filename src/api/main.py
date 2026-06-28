"""
FastAPI Application — Disease RAG System.

Endpoints:
  POST /query          - Ask a disease question (RAG pipeline)
  POST /query/stream   - Streaming answer
  POST /ingest/file    - Upload & ingest a document
  POST /ingest/text    - Ingest raw text
  GET  /diseases       - List indexed sources
  GET  /health         - System health
  DELETE /collection   - Reset the vector store
"""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, UploadFile, File, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from loguru import logger

from src.utils.config_loader import config
from src.api.schemas import (
    QueryRequest, QueryResponse,
    IngestTextRequest, IngestResponse,
    HealthResponse, CollectionStatsResponse,
)

# Shared state
_state: dict = {}
STATIC_DIR = Path(__file__).resolve().parents[2] / "static"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize heavy components once at startup."""
    logger.info("Starting Disease RAG System...")

    from src.ingestion.pipeline import IngestionPipeline
    from src.retrieval.retriever import Retriever
    from src.generation.generator import RAGGenerator

    pipeline = IngestionPipeline()
    retriever = Retriever(pipeline.collection)
    generator = RAGGenerator(retriever)

    _state["pipeline"] = pipeline
    _state["retriever"] = retriever
    _state["generator"] = generator

    logger.success("Disease RAG System ready ✓")
    yield
    logger.info("Shutting down...")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Disease Information RAG System",
    description=(
        "A Retrieval-Augmented Generation API for medical disease information "
        "powered by Ollama (local LLM) and ChromaDB."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.api.get("cors_origins", ["*"]),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
async def ui():
    """Serve the browser chat UI."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI not found")
    return FileResponse(index_path)


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    """System health check — verifies Ollama and ChromaDB connectivity."""
    gen: "RAGGenerator" = _state.get("generator")
    if not gen:
        raise HTTPException(status_code=503, detail="System not initialized")

    gen_health = gen.health()
    pipeline: "IngestionPipeline" = _state["pipeline"]
    stats = pipeline.collection_stats()

    return HealthResponse(
        status="healthy" if gen_health["ollama_reachable"] else "degraded",
        ollama_reachable=gen_health["ollama_reachable"],
        llm_model=gen_health["model"],
        available_models=gen_health["available_models"],
        collection_name=stats["collection_name"],
        total_documents=stats["total_documents"],
    )


@app.post("/query", response_model=QueryResponse, tags=["RAG"])
async def query(request: QueryRequest):
    """
    Ask a disease-related question.
    The system retrieves relevant context from indexed documents
    and generates an answer using Ollama.
    """
    gen: "RAGGenerator" = _state.get("generator")
    if not gen:
        raise HTTPException(status_code=503, detail="System not initialized")

    try:
        response = gen.generate(request.question, top_k=request.top_k)
        return QueryResponse(**response.to_dict())
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query/stream", tags=["RAG"])
async def query_stream(request: QueryRequest):
    """Stream the RAG answer token by token (Server-Sent Events)."""
    gen: "RAGGenerator" = _state.get("generator")
    if not gen:
        raise HTTPException(status_code=503, detail="System not initialized")

    def token_generator():
        try:
            for token in gen.generate_stream(request.question):
                yield token
        except Exception as e:
            logger.error(f"Stream failed: {e}")
            yield f"\n[ERROR: {e}]"

    return StreamingResponse(token_generator(), media_type="text/plain")


@app.post("/ingest/file", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_file(file: UploadFile = File(...)):
    """Upload and ingest a medical document (txt, pdf, md, docx)."""
    pipeline: "IngestionPipeline" = _state.get("pipeline")
    if not pipeline:
        raise HTTPException(status_code=503, detail="System not initialized")

    import tempfile, shutil
    from pathlib import Path

    suffix = Path(file.filename).suffix.lower()
    if suffix not in pipeline.supported_formats:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format '{suffix}'. Allowed: {pipeline.supported_formats}",
        )

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        n = pipeline.ingest_file(tmp_path)
        return IngestResponse(
            status="success",
            chunks_stored=n,
            message=f"Ingested '{file.filename}' → {n} chunks stored",
        )
    except Exception as e:
        logger.error(f"File ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/ingest/text", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_text(request: IngestTextRequest):
    """Ingest raw text directly into the knowledge base."""
    pipeline: "IngestionPipeline" = _state.get("pipeline")
    if not pipeline:
        raise HTTPException(status_code=503, detail="System not initialized")

    try:
        n = pipeline.ingest_text(request.text, metadata=request.metadata)
        return IngestResponse(
            status="success",
            chunks_stored=n,
            message=f"Stored {n} chunks from text input",
        )
    except Exception as e:
        logger.error(f"Text ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/diseases", response_model=CollectionStatsResponse, tags=["System"])
async def get_collection_stats():
    """Return collection statistics and indexed sources."""
    pipeline: "IngestionPipeline" = _state.get("pipeline")
    if not pipeline:
        raise HTTPException(status_code=503, detail="System not initialized")

    stats = pipeline.collection_stats()

    # Peek at metadata to extract unique sources
    try:
        sample = pipeline.collection.get(limit=1000, include=["metadatas"])
        sources = list({m.get("source", "unknown") for m in (sample.get("metadatas") or [])})
    except Exception:
        sources = []

    return CollectionStatsResponse(
        collection_name=stats["collection_name"],
        total_chunks=stats["total_documents"],
        indexed_sources=sorted(sources),
    )


@app.delete("/collection", tags=["System"])
async def reset_collection():
    """⚠️  Delete all indexed documents and reset the collection."""
    pipeline: "IngestionPipeline" = _state.get("pipeline")
    if not pipeline:
        raise HTTPException(status_code=503, detail="System not initialized")

    pipeline.reset_collection()
    # Re-bind retriever's collection reference
    _state["retriever"].collection = pipeline.collection
    return {"status": "success", "message": "Collection reset — all data cleared"}
