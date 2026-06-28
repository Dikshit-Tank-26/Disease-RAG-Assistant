# config/settings.py
from pydantic import BaseModel
from pathlib import Path
from typing import Optional
import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent.parent


class OllamaConfig(BaseModel):
    base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    llm_model: str = os.getenv("OLLAMA_LLM_MODEL", "llama3.2")
    embed_model: str = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    temperature: float = 0.1
    top_p: float = 0.9
    num_ctx: int = 4096


class VectorStoreConfig(BaseModel):
    persist_dir: str = str(BASE_DIR / "data" / "vectorstore")
    collection_name: str = "disease_knowledge_base"
    distance_metric: str = "cosine"


class RetrievalConfig(BaseModel):
    top_k: int = 5
    score_threshold: float = 0.3
    rerank: bool = True


class ChunkingConfig(BaseModel):
    chunk_size: int = 800
    chunk_overlap: int = 150
    separators: list = ["\n\n", "\n", ". ", " ", ""]


class RAGConfig(BaseModel):
    ollama: OllamaConfig = OllamaConfig()
    vectorstore: VectorStoreConfig = VectorStoreConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    chunking: ChunkingConfig = ChunkingConfig()
    data_dir: str = str(BASE_DIR / "data" / "raw")
    processed_dir: str = str(BASE_DIR / "data" / "processed")


# Singleton config
settings = RAGConfig()
