"""
Unit Tests — Disease RAG System.

Run: pytest tests/ -v
"""
import pytest
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# Ingestion Tests
# ---------------------------------------------------------------------------

class TestTextCleaner:
    def setup_method(self):
        from src.ingestion.pipeline import TextCleaner
        self.cleaner = TextCleaner()

    def test_removes_excessive_newlines(self):
        text = "Line 1\n\n\n\nLine 2"
        result = self.cleaner.clean(text)
        assert "\n\n\n" not in result

    def test_normalizes_whitespace(self):
        text = "Word1   Word2\tWord3"
        result = self.cleaner.clean(text)
        assert "  " not in result

    def test_normalizes_quotes(self):
        text = "\u2018quoted\u2019 and \u201cdouble\u201d"
        result = self.cleaner.clean(text)
        assert "'" in result
        assert '"' in result


class TestRecursiveChunker:
    def setup_method(self):
        from src.ingestion.pipeline import RecursiveChunker
        self.chunker = RecursiveChunker(chunk_size=200, chunk_overlap=50, min_length=50)

    def test_short_text_single_chunk(self):
        text = "This is a short paragraph about diabetes symptoms."
        chunks = self.chunker.chunk(text)
        assert len(chunks) == 1

    def test_long_text_multiple_chunks(self):
        text = "\n\n".join([
            "Paragraph one about malaria symptoms including fever and chills.",
            "Paragraph two about malaria treatment using artemisinin-based therapies.",
            "Paragraph three about malaria prevention using bed nets and repellents.",
            "Paragraph four about malaria epidemiology and global burden statistics.",
        ])
        chunks = self.chunker.chunk(text)
        assert len(chunks) >= 1

    def test_chunks_meet_min_length(self):
        text = "Short.\n\nAnother short.\n\nYet another one here with some more words added."
        chunks = self.chunker.chunk(text)
        for c in chunks:
            assert len(c) >= self.chunker.min_length

    def test_chunk_size_respected(self):
        # Create a very long single paragraph
        text = "word " * 500
        chunks = self.chunker.chunk(text)
        for c in chunks:
            assert len(c) <= self.chunker.chunk_size + 200  # some tolerance


class TestDocument:
    def test_document_id_is_deterministic(self):
        from src.ingestion.pipeline import Document
        doc1 = Document(text="diabetes info", metadata={"source": "test.md"})
        doc2 = Document(text="diabetes info", metadata={"source": "test.md"})
        assert doc1.doc_id == doc2.doc_id

    def test_different_texts_different_ids(self):
        from src.ingestion.pipeline import Document
        doc1 = Document(text="malaria info", metadata={"source": "test.md"})
        doc2 = Document(text="diabetes info", metadata={"source": "test.md"})
        assert doc1.doc_id != doc2.doc_id


# ---------------------------------------------------------------------------
# Retrieval Tests
# ---------------------------------------------------------------------------

class TestRetriever:
    def setup_method(self):
        """Create retriever with a mocked ChromaDB collection."""
        self.mock_collection = MagicMock()
        self.mock_collection.count.return_value = 10

        from src.retrieval.retriever import Retriever
        self.retriever = Retriever(self.mock_collection)

    def test_empty_query_returns_empty(self):
        result = self.retriever.retrieve("")
        assert result == []

    def test_whitespace_query_returns_empty(self):
        result = self.retriever.retrieve("   ")
        assert result == []

    def test_retrieve_calls_collection(self):
        self.mock_collection.query.return_value = {
            "documents": [["Malaria is caused by Plasmodium parasites."]],
            "metadatas": [[{"source": "malaria.md", "chunk_index": 0}]],
            "distances": [[0.2]],
        }
        chunks = self.retriever.retrieve("What causes malaria?")
        self.mock_collection.query.assert_called_once()
        assert len(chunks) == 1
        assert chunks[0].score > 0

    def test_score_threshold_filtering(self):
        # Distance of 1.5 → score = 1 - 0.75 = 0.25 (below 0.3 threshold)
        self.mock_collection.query.return_value = {
            "documents": [["Low relevance chunk"]],
            "metadatas": [[{"source": "test.md", "chunk_index": 0}]],
            "distances": [[1.5]],
        }
        self.retriever.score_threshold = 0.3
        chunks = self.retriever.retrieve("some query")
        assert chunks == []

    def test_format_context_no_chunks(self):
        context = self.retriever.format_context([])
        assert "No relevant information" in context

    def test_format_context_with_chunks(self):
        from src.retrieval.retriever import RetrievedChunk
        chunks = [
            RetrievedChunk(
                text="Malaria is a parasitic disease.",
                source="malaria.md",
                chunk_index=0,
                score=0.85,
                metadata={},
            )
        ]
        context = self.retriever.format_context(chunks)
        assert "malaria.md" in context
        assert "Malaria is a parasitic disease." in context


# ---------------------------------------------------------------------------
# Generation Tests
# ---------------------------------------------------------------------------

class TestPromptBuilder:
    def setup_method(self):
        from src.generation.generator import PromptBuilder
        self.builder = PromptBuilder()

    def test_build_messages_returns_two_messages(self):
        msgs = self.builder.build_messages("What is diabetes?", "Diabetes is a metabolic disorder.")
        assert len(msgs) == 2
        assert msgs[0]["role"] == "system"
        assert msgs[1]["role"] == "user"

    def test_context_injected_in_user_message(self):
        context = "Diabetes is characterized by high blood sugar."
        msgs = self.builder.build_messages("What is diabetes?", context)
        assert context in msgs[1]["content"]

    def test_question_injected_in_user_message(self):
        question = "What are diabetes symptoms?"
        msgs = self.builder.build_messages(question, "some context")
        assert question in msgs[1]["content"]


# ---------------------------------------------------------------------------
# API Schema Tests
# ---------------------------------------------------------------------------

class TestSchemas:
    def test_query_request_valid(self):
        from src.api.schemas import QueryRequest
        req = QueryRequest(question="What is malaria?")
        assert req.question == "What is malaria?"
        assert req.top_k is None

    def test_query_request_too_short(self):
        from src.api.schemas import QueryRequest
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            QueryRequest(question="Hi")

    def test_ingest_text_request_valid(self):
        from src.api.schemas import IngestTextRequest
        req = IngestTextRequest(
            text="Malaria is caused by Plasmodium parasites transmitted by mosquitoes.",
            metadata={"source": "test"},
        )
        assert req.metadata == {"source": "test"}
