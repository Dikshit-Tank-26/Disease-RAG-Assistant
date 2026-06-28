"""
Retrieval Module for Disease RAG System.

Performs semantic similarity search against ChromaDB
to fetch the most relevant context chunks for a query.
"""
from dataclasses import dataclass
from loguru import logger

from src.utils.config_loader import config


@dataclass
class RetrievedChunk:
    """A retrieved document chunk with its relevance score."""
    text: str
    source: str
    chunk_index: int
    score: float          # 0.0 (irrelevant) → 1.0 (perfect match)
    metadata: dict

    def __repr__(self):
        return f"Chunk(score={self.score:.3f}, source={self.source}, chars={len(self.text)})"


class Retriever:
    """
    Semantic retriever backed by ChromaDB + Ollama embeddings.

    Usage:
        retriever = Retriever(collection)
        chunks = retriever.retrieve("What causes malaria?")
    """

    def __init__(self, collection):
        self.collection = collection
        cfg = config.retrieval
        self.top_k: int = cfg.get("top_k", 5)
        self.score_threshold: float = cfg.get("score_threshold", 0.3)

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """
        Retrieve top-K relevant chunks for a query.

        Args:
            query: Natural language disease query
            top_k: Override default top_k

        Returns:
            List of RetrievedChunk sorted by relevance (descending)
        """
        k = top_k or self.top_k

        if not query.strip():
            logger.warning("Empty query received")
            return []

        logger.debug(f"Retrieving top-{k} chunks for: '{query[:80]}...'")

        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=min(k, self.collection.count() or 1),
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            logger.error(f"ChromaDB query failed: {e}")
            return []

        chunks = self._parse_results(results)
        filtered = [c for c in chunks if c.score >= self.score_threshold]

        logger.info(
            f"Retrieved {len(filtered)}/{len(chunks)} chunks "
            f"(threshold={self.score_threshold}) for query='{query[:50]}'"
        )
        return filtered

    def _parse_results(self, results: dict) -> list[RetrievedChunk]:
        """Convert raw ChromaDB results into RetrievedChunk objects."""
        chunks = []

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for doc, meta, dist in zip(documents, metadatas, distances):
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score [0, 1]
            score = max(0.0, 1.0 - (dist / 2.0))

            chunks.append(RetrievedChunk(
                text=doc,
                source=meta.get("source", "unknown"),
                chunk_index=meta.get("chunk_index", 0),
                score=score,
                metadata=meta,
            ))

        return sorted(chunks, key=lambda c: c.score, reverse=True)

    def format_context(self, chunks: list[RetrievedChunk]) -> str:
        """Format retrieved chunks into a single context string for the LLM."""
        if not chunks:
            return "No relevant information found in the knowledge base."

        parts = []
        for i, chunk in enumerate(chunks, 1):
            parts.append(
                f"[Source {i}: {chunk.source} | Relevance: {chunk.score:.2f}]\n"
                f"{chunk.text}"
            )

        return "\n\n---\n\n".join(parts)
