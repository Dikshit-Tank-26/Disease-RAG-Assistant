"""
Pydantic schemas for Disease RAG API request/response models.
"""
from typing import Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000, description="Disease-related question")
    top_k: Optional[int] = Field(None, ge=1, le=20, description="Override retrieval top-K")

    model_config = {
        "json_schema_extra": {
            "example": {
                "question": "What are the early symptoms of Type 2 Diabetes?",
                "top_k": 5,
            }
        }
    }


class IngestTextRequest(BaseModel):
    text: str = Field(..., min_length=50, description="Medical text to ingest")
    metadata: Optional[dict] = Field(default=None, description="Optional metadata tags")

    model_config = {
        "json_schema_extra": {
            "example": {
                "text": "Malaria is a life-threatening disease caused by Plasmodium parasites...",
                "metadata": {"source": "WHO Guidelines 2024", "disease": "Malaria"},
            }
        }
    }


# ---------------------------------------------------------------------------
# Response Schemas
# ---------------------------------------------------------------------------

class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[str]
    chunks_used: int
    model: str
    metadata: dict = Field(default_factory=dict)


class IngestResponse(BaseModel):
    status: str
    chunks_stored: int
    message: str


class HealthResponse(BaseModel):
    status: str                     # "healthy" | "degraded"
    ollama_reachable: bool
    llm_model: str
    available_models: list[str]
    collection_name: str
    total_documents: int


class CollectionStatsResponse(BaseModel):
    collection_name: str
    total_chunks: int
    indexed_sources: list[str]
