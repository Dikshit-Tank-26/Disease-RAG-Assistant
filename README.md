# 🏥 Disease Information RAG System

A production-grade Retrieval-Augmented Generation (RAG) system for medical disease information, powered by **Ollama** (local LLMs) + **ChromaDB** (vector store) + **FastAPI**.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Disease RAG System                        │
│                                                             │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌────────┐  │
│  │  Data    │   │  Embed   │   │ Retrieve │   │Generate│  │
│  │Ingestion │──▶│ & Index  │──▶│ Context  │──▶│Answer  │  │
│  └──────────┘   └──────────┘   └──────────┘   └────────┘  │
│       │              │               │              │       │
│   Raw Docs      ChromaDB         Top-K Docs     Ollama LLM │
└─────────────────────────────────────────────────────────────┘
```

## Tech Stack

| Component     | Technology          | Purpose                          |
|---------------|---------------------|----------------------------------|
| LLM           | Ollama (llama3/mistral) | Local inference, no API costs |
| Embeddings    | nomic-embed-text    | Semantic vector generation       |
| Vector Store  | ChromaDB            | Fast similarity search           |
| API           | FastAPI             | REST API layer                   |
| Processing    | LangChain           | Document chunking & pipelines    |

## Project Structure

```
disease-rag/
├── src/
│   ├── ingestion/       # Document loading & chunking
│   ├── retrieval/       # Vector search & ranking
│   ├── generation/      # LLM query & prompt templates
│   ├── api/             # FastAPI routes & schemas
│   └── utils/           # Logging, config helpers
├── data/
│   ├── raw/             # Original medical documents
│   ├── processed/       # Cleaned text chunks
│   └── embeddings/      # ChromaDB persistence
├── config/              # YAML configuration files
├── scripts/             # Setup & ingestion scripts
└── tests/               # Unit & integration tests
```

## Quick Start

### 1. Install Ollama & pull models
```bash
# Install Ollama: https://ollama.ai
ollama pull llama3.2
ollama pull nomic-embed-text
```

### 2. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 3. Ingest disease documents
```bash
python scripts/ingest.py --source data/raw/
```

### 4. Start the API server
```bash
uvicorn src.api.main:app --reload --port 8000
```

### 5. Query the system
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are symptoms of Type 2 Diabetes?"}'
```

## API Endpoints

| Method | Endpoint        | Description                    |
|--------|-----------------|--------------------------------|
| POST   | `/query`        | Ask a disease-related question |
| POST   | `/ingest`       | Add new documents              |
| GET    | `/diseases`     | List indexed diseases          |
| GET    | `/health`       | System health check            |
| DELETE | `/collection`   | Reset the vector store         |

## Configuration

Edit `config/config.yaml` to customize:
- LLM model name
- Embedding model
- Chunk size/overlap
- Top-K retrieval count
- Temperature & max tokens
