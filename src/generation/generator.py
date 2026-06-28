"""
Generation Module — Disease RAG System.

Wraps Ollama LLM calls with prompt templates, retry logic,
and structured response handling for medical Q&A.
"""
from dataclasses import dataclass, field
from typing import Iterator

from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from src.utils.config_loader import config
from src.retrieval.retriever import RetrievedChunk


# ---------------------------------------------------------------------------
# Response Models
# ---------------------------------------------------------------------------

@dataclass
class RAGResponse:
    """Full RAG pipeline response."""
    question: str
    answer: str
    sources: list[str]
    chunks_used: int
    model: str
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "sources": self.sources,
            "chunks_used": self.chunks_used,
            "model": self.model,
            "metadata": self.metadata,
        }


# ---------------------------------------------------------------------------
# Prompt Builder
# ---------------------------------------------------------------------------

class PromptBuilder:
    """Builds structured prompts for disease Q&A."""

    def __init__(self):
        self.system_prompt: str = config.prompts.get("system", "You are a medical information assistant.")
        self.rag_template: str = config.prompts.get("rag_template", "{context}\n\nQuestion: {question}\nAnswer:")

    def build_rag_prompt(self, question: str, context: str) -> str:
        return self.rag_template.format(context=context, question=question)

    def build_messages(self, question: str, context: str) -> list[dict]:
        """Build Ollama chat-format messages."""
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user",   "content": self.build_rag_prompt(question, context)},
        ]


# ---------------------------------------------------------------------------
# Ollama LLM Client
# ---------------------------------------------------------------------------

class OllamaClient:
    """
    Thin wrapper around the Ollama Python SDK for chat completions.
    Supports streaming and non-streaming modes.
    """

    def __init__(self):
        cfg = config.ollama
        self.model: str = cfg.get("llm_model", "llama3.2")
        self.temperature: float = cfg.get("temperature", 0.1)
        self.max_tokens: int = cfg.get("max_tokens", 1024)
        self.base_url: str = cfg.get("base_url", "http://localhost:11434")

        try:
            import ollama
            self._client = ollama.Client(host=self.base_url)
            logger.info(f"Ollama client initialized | model={self.model} | base_url={self.base_url}")
        except ImportError:
            raise ImportError("Ollama SDK required: pip install ollama")

    def health_check(self) -> bool:
        """Check if Ollama server is reachable."""
        try:
            self._client.list()
            return True
        except Exception as e:
            logger.error(f"Ollama health check failed: {e}")
            return False

    def list_models(self) -> list[str]:
        """Return available model names."""
        try:
            resp = self._client.list()
            return [m["name"] for m in resp.get("models", [])]
        except Exception as e:
            logger.error(f"Failed to list models: {e}")
            return []

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def chat(self, messages: list[dict]) -> str:
        """Send chat messages and return the assistant's reply."""
        response = self._client.chat(
            model=self.model,
            messages=messages,
            options={
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        )
        return response["message"]["content"]

    def chat_stream(self, messages: list[dict]) -> Iterator[str]:
        """Stream tokens from Ollama."""
        stream = self._client.chat(
            model=self.model,
            messages=messages,
            stream=True,
            options={
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        )
        for chunk in stream:
            token = chunk.get("message", {}).get("content", "")
            if token:
                yield token


# ---------------------------------------------------------------------------
# RAG Generator (orchestrates Retriever + OllamaClient)
# ---------------------------------------------------------------------------

class RAGGenerator:
    """
    Core RAG pipeline: retrieve context → build prompt → generate answer.

    Usage:
        generator = RAGGenerator(retriever)
        response = generator.generate("What are symptoms of dengue fever?")
    """

    def __init__(self, retriever):
        self.retriever = retriever
        self.llm = OllamaClient()
        self.prompt_builder = PromptBuilder()

    def generate(self, question: str, top_k: int | None = None) -> RAGResponse:
        """
        Full RAG pipeline: retrieve → prompt → generate.

        Args:
            question: User's disease-related question
            top_k: Optional override for number of retrieved chunks

        Returns:
            RAGResponse with answer, sources, and metadata
        """
        logger.info(f"RAG query: '{question}'")

        # 1. Retrieve relevant chunks
        chunks: list[RetrievedChunk] = self.retriever.retrieve(question, top_k=top_k)
        context = self.retriever.format_context(chunks)

        # 2. Build prompt
        messages = self.prompt_builder.build_messages(question, context)

        # 3. Generate answer
        logger.debug(f"Sending prompt to Ollama ({self.llm.model})")
        answer = self.llm.chat(messages)

        # 4. Extract unique sources
        sources = list({c.source for c in chunks})

        response = RAGResponse(
            question=question,
            answer=answer,
            sources=sources,
            chunks_used=len(chunks),
            model=self.llm.model,
            metadata={
                "top_k_retrieved": len(chunks),
                "avg_relevance": round(
                    sum(c.score for c in chunks) / len(chunks), 3
                ) if chunks else 0.0,
            },
        )

        logger.success(f"Answer generated | sources={sources} | chunks={len(chunks)}")
        return response

    def generate_stream(self, question: str) -> Iterator[str]:
        """Stream the answer token by token."""
        chunks = self.retriever.retrieve(question)
        context = self.retriever.format_context(chunks)
        messages = self.prompt_builder.build_messages(question, context)
        yield from self.llm.chat_stream(messages)

    def health(self) -> dict:
        return {
            "ollama_reachable": self.llm.health_check(),
            "model": self.llm.model,
            "available_models": self.llm.list_models(),
        }
