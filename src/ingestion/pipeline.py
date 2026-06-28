"""
Document Ingestion Pipeline for Disease RAG System.

Handles loading, cleaning, chunking, and storing medical documents
into ChromaDB with Ollama-generated embeddings.
"""
import csv
import hashlib
import re
from pathlib import Path
from typing import Generator

from loguru import logger

from src.utils.config_loader import config


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

class Document:
    """Represents a processed text chunk ready for embedding."""

    def __init__(self, text: str, metadata: dict):
        self.text = text
        self.metadata = metadata
        self.doc_id = self._generate_id()

    def _generate_id(self) -> str:
        content = "-".join([
            self.metadata.get("source", ""),
            str(self.metadata.get("row_index", "")),
            self.metadata.get("disease", ""),
            self.metadata.get("question", ""),
            self.text[:100],
        ])
        return hashlib.md5(content.encode()).hexdigest()

    def __repr__(self):
        return f"Document(id={self.doc_id[:8]}, chars={len(self.text)}, source={self.metadata.get('source', '?')})"


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

class TextLoader:
    """Load plain text / markdown files."""

    def load(self, path: Path) -> str:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()


class PDFLoader:
    """Load PDF files using PyPDF2."""

    def load(self, path: Path) -> str:
        try:
            import PyPDF2
            text_parts = []
            with open(path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    text_parts.append(page.extract_text() or "")
            return "\n".join(text_parts)
        except ImportError:
            raise ImportError("PyPDF2 required: pip install PyPDF2")


class DocxLoader:
    """Load Word (.docx) files."""

    def load(self, path: Path) -> str:
        try:
            import docx
            doc = docx.Document(path)
            return "\n".join(para.text for para in doc.paragraphs)
        except ImportError:
            raise ImportError("python-docx required: pip install python-docx")


class MedQuadCSVLoader:
    """Load MedQuAD-style CSV rows (question, answer, source, focus_area)."""

    REQUIRED_COLUMNS = {"question", "answer", "source", "focus_area"}

    def load_rows(self, path: Path, limit: int | None = None) -> list[dict]:
        with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or not self.REQUIRED_COLUMNS.issubset(set(reader.fieldnames)):
                raise ValueError(
                    f"CSV must contain columns: {sorted(self.REQUIRED_COLUMNS)}"
                )

            rows = []
            for i, row in enumerate(reader):
                if limit is not None and i >= limit:
                    break
                rows.append({
                    "question": (row.get("question") or "").strip(),
                    "answer": (row.get("answer") or "").strip(),
                    "source": (row.get("source") or "").strip(),
                    "focus_area": (row.get("focus_area") or "").strip(),
                    "row_index": i,
                })
            return rows

    @staticmethod
    def format_row(row: dict) -> str:
        return (
            f"Disease: {row['focus_area']}\n"
            f"Question: {row['question']}\n"
            f"Answer: {row['answer']}"
        )


LOADERS = {
    ".txt":  TextLoader(),
    ".md":   TextLoader(),
    ".pdf":  PDFLoader(),
    ".docx": DocxLoader(),
    ".csv":  MedQuadCSVLoader(),
}


# ---------------------------------------------------------------------------
# Text Cleaner
# ---------------------------------------------------------------------------

class TextCleaner:
    """Clean and normalize raw medical text."""

    def clean(self, text: str) -> str:
        # Collapse excessive whitespace / newlines
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        # Remove form-feed / null chars
        text = re.sub(r"[\x00\x0c]", "", text)
        # Normalize quotes
        text = text.replace("\u2018", "'").replace("\u2019", "'")
        text = text.replace("\u201c", '"').replace("\u201d", '"')
        return text.strip()


# ---------------------------------------------------------------------------
# Chunker
# ---------------------------------------------------------------------------

class RecursiveChunker:
    """
    Split text into overlapping chunks, respecting paragraph boundaries.
    Strategy: paragraph → sentence → character (cascade fallback).
    """

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150, min_length: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_length = min_length

    def chunk(self, text: str) -> list[str]:
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        chunks: list[str] = []
        current = ""

        for para in paragraphs:
            if len(current) + len(para) + 2 <= self.chunk_size:
                current = (current + "\n\n" + para).strip()
            else:
                if current and len(current) >= self.min_length:
                    chunks.append(current)
                # Para itself might exceed chunk_size → split by sentence
                if len(para) > self.chunk_size:
                    for sub in self._split_sentences(para):
                        # Safety: never allow oversized sentence chunks.
                        if len(sub) <= self.chunk_size + 200:
                            chunks.append(sub)
                        else:
                            # Hard split by fixed character windows.
                            start = 0
                            while start < len(sub):
                                end = min(start + self.chunk_size, len(sub))
                                part = sub[start:end].strip()
                                if part:
                                    chunks.append(part)
                                start = end
                    current = ""

                else:
                    # Carry overlap from previous chunk
                    overlap_text = current[-self.chunk_overlap:] if current else ""
                    current = (overlap_text + "\n\n" + para).strip() if overlap_text else para

        if current and len(current) >= self.min_length:
            chunks.append(current)

        logger.debug(f"Produced {len(chunks)} chunks from {len(text)} chars")
        return chunks

    def _split_sentences(self, text: str) -> list[str]:
        """Naive sentence splitter for oversized paragraphs."""
        sentences = re.split(r"(?<=[.!?])\s+", text)
        result, current = [], ""
        for s in sentences:
            if len(current) + len(s) <= self.chunk_size:
                current = (current + " " + s).strip()
            else:
                if current:
                    result.append(current)
                current = s
        if current:
            result.append(current)
        return result


# ---------------------------------------------------------------------------
# Ingestion Pipeline
# ---------------------------------------------------------------------------

class IngestionPipeline:
    """
    Orchestrates: Load → Clean → Chunk → Embed → Store in ChromaDB.
    """

    def __init__(self):
        cfg_i = config.ingestion
        cfg_c = config.chromadb
        cfg_o = config.ollama

        self.cleaner = TextCleaner()
        self.chunker = RecursiveChunker(
            chunk_size=cfg_i.get("chunk_size", 800),
            chunk_overlap=cfg_i.get("chunk_overlap", 150),
            min_length=cfg_i.get("min_chunk_length", 100),
        )
        self.supported_formats: list[str] = cfg_i.get("supported_formats", [".txt", ".md"])
        self.batch_size: int = cfg_i.get("batch_size", 50)
        self._init_chromadb(cfg_c, cfg_o)

    def _init_chromadb(self, cfg_c: dict, cfg_o: dict):
        """Initialize ChromaDB client and collection."""
        import chromadb
        from chromadb.utils import embedding_functions

        persist_dir = cfg_c.get("persist_directory", "./data/embeddings")
        Path(persist_dir).mkdir(parents=True, exist_ok=True)

        self.chroma_client = chromadb.PersistentClient(path=persist_dir)

        # Use Ollama embeddings via chromadb's OllamaEmbeddingFunction
        self.embed_fn = embedding_functions.OllamaEmbeddingFunction(
            url=cfg_o.get("base_url", "http://localhost:11434"),
            model_name=cfg_o.get("embed_model", "nomic-embed-text"),
        )

        self.collection = self.chroma_client.get_or_create_collection(
            name=cfg_c.get("collection_name", "disease_knowledge_base"),
            embedding_function=self.embed_fn,
            metadata={"hnsw:space": cfg_c.get("distance_metric", "cosine")},
        )
        logger.info(f"ChromaDB ready | collection='{self.collection.name}' | docs={self.collection.count()}")

    # ------------------------------------------------------------------ #
    #  Public API
    # ------------------------------------------------------------------ #

    def ingest_directory(self, directory: str | Path) -> int:
        """Ingest all supported documents from a directory."""
        directory = Path(directory)
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        total = 0
        files = [f for f in directory.rglob("*") if f.suffix.lower() in self.supported_formats]
        logger.info(f"Found {len(files)} documents in {directory}")

        for file_path in files:
            try:
                n = self.ingest_file(file_path)
                total += n
            except Exception as e:
                logger.error(f"Failed to ingest {file_path}: {e}")

        logger.info(f"Ingestion complete | {total} chunks stored | collection size={self.collection.count()}")
        return total

    def _upsert_batch(
        self,
        documents: list[str],
        metadatas: list[dict],
        ids: list[str],
    ) -> int:
        """Upsert documents in configurable batch sizes."""
        stored = 0
        for start in range(0, len(documents), self.batch_size):
            end = start + self.batch_size
            batch_docs = documents[start:end]
            batch_meta = metadatas[start:end]
            batch_ids = ids[start:end]
            try:
                self.collection.upsert(
                    documents=batch_docs,
                    metadatas=batch_meta,
                    ids=batch_ids,
                )
                stored += len(batch_docs)
            except Exception as e:
                logger.warning(f"Batch upsert failed ({e}); retrying individually")
                for doc, meta, doc_id in zip(batch_docs, batch_meta, batch_ids):
                    try:
                        self.collection.upsert(
                            documents=[doc],
                            metadatas=[meta],
                            ids=[doc_id],
                        )
                        stored += 1
                    except Exception as doc_error:
                        logger.error(f"Skipped document {doc_id[:8]}: {doc_error}")
        return stored

    def ingest_file(self, file_path: str | Path, limit: int | None = None) -> int:
        """Load, chunk, embed, and store a single file."""
        file_path = Path(file_path)
        suffix = file_path.suffix.lower()

        if suffix not in LOADERS:
            raise ValueError(f"Unsupported format: {suffix}")

        if suffix == ".csv":
            return self.ingest_medquad_csv(file_path, limit=limit)

        logger.info(f"Ingesting: {file_path.name}")
        raw_text = LOADERS[suffix].load(file_path)
        clean_text = self.cleaner.clean(raw_text)
        chunks = self.chunker.chunk(clean_text)

        documents, metadatas, ids = [], [], []
        for i, chunk in enumerate(chunks):
            doc = Document(
                text=chunk,
                metadata={
                    "source": file_path.name,
                    "file_path": str(file_path),
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                    "file_type": suffix,
                },
            )
            documents.append(doc.text)
            metadatas.append(doc.metadata)
            ids.append(doc.doc_id)

        stored = self._upsert_batch(documents, metadatas, ids)
        logger.success(f"Stored {stored} chunks from {file_path.name}")
        return stored

    def ingest_medquad_csv(self, file_path: str | Path, limit: int | None = None) -> int:
        """Ingest MedQuAD CSV rows as disease-linked Q&A documents."""
        file_path = Path(file_path)
        loader: MedQuadCSVLoader = LOADERS[".csv"]

        logger.info(f"Ingesting MedQuAD CSV: {file_path.name}")
        rows = loader.load_rows(file_path, limit=limit)
        if not rows:
            logger.warning(f"No rows found in {file_path.name}")
            return 0

        documents, metadatas, ids = [], [], []
        for row in rows:
            if not row["answer"] or not row["focus_area"]:
                continue

            text = loader.format_row(row)
            clean_text = self.cleaner.clean(text)
            chunks = (
                [clean_text]
                if len(clean_text) <= self.chunker.chunk_size
                else self.chunker.chunk(clean_text)
            )

            for i, chunk in enumerate(chunks):
                doc = Document(
                    text=chunk,
                    metadata={
                        "source": file_path.name,
                        "file_path": str(file_path),
                        "file_type": ".csv",
                        "disease": row["focus_area"],
                        "question": row["question"],
                        "dataset_source": row["source"],
                        "row_index": row["row_index"],
                        "chunk_index": i,
                        "total_chunks": len(chunks),
                    },
                )
                documents.append(doc.text)
                metadatas.append(doc.metadata)
                ids.append(doc.doc_id)

        stored = self._upsert_batch(documents, metadatas, ids)
        logger.success(
            f"Stored {stored} chunks from {len(rows)} MedQuAD rows in {file_path.name}"
        )
        return stored

    def ingest_text(self, text: str, metadata: dict | None = None) -> int:
        """Directly ingest raw text with optional metadata."""
        metadata = metadata or {"source": "manual_input"}
        clean_text = self.cleaner.clean(text)
        chunks = self.chunker.chunk(clean_text)

        documents, metadatas, ids = [], [], []
        for i, chunk in enumerate(chunks):
            doc = Document(text=chunk, metadata={**metadata, "chunk_index": i})
            documents.append(doc.text)
            metadatas.append(doc.metadata)
            ids.append(doc.doc_id)

        stored = self._upsert_batch(documents, metadatas, ids)
        logger.success(f"Stored {stored} chunks from manual input")
        return stored

    def collection_stats(self) -> dict:
        return {
            "collection_name": self.collection.name,
            "total_documents": self.collection.count(),
        }

    def reset_collection(self):
        """Delete and recreate the collection."""
        self.chroma_client.delete_collection(self.collection.name)
        self.collection = self.chroma_client.get_or_create_collection(
            name=config.chromadb.get("collection_name", "disease_knowledge_base"),
            embedding_function=self.embed_fn,
        )
        logger.warning("Collection reset — all data cleared")
