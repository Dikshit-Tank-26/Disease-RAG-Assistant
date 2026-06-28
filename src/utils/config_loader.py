"""
Configuration loader for Disease RAG System.
Reads from config/config.yaml with environment variable overrides.
"""
import os
from pathlib import Path
from typing import Any
import yaml
from loguru import logger


class Config:
    """Centralized configuration management."""

    def __init__(self, config_path: str = "config/config.yaml"):
        self._config = self._load(config_path)
        self._apply_env_overrides()

    def _load(self, path: str) -> dict:
        config_file = Path(path)
        if not config_file.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with open(config_file, "r") as f:
            data = yaml.safe_load(f)
        logger.info(f"Configuration loaded from {path}")
        return data

    def _apply_env_overrides(self):
        """Allow environment variables to override config values."""
        overrides = {
            "OLLAMA_BASE_URL":   ("ollama", "base_url"),
            "OLLAMA_LLM_MODEL":  ("ollama", "llm_model"),
            "OLLAMA_EMBED_MODEL":("ollama", "embed_model"),
            "CHROMA_PERSIST_DIR":("chromadb", "persist_directory"),
            "API_HOST":          ("api", "host"),
            "API_PORT":          ("api", "port"),
        }
        for env_var, (section, key) in overrides.items():
            value = os.getenv(env_var)
            if value:
                self._config[section][key] = value
                logger.debug(f"Override applied: {env_var} → {section}.{key}")

    def get(self, *keys: str, default: Any = None) -> Any:
        """Retrieve nested config value via dot path."""
        node = self._config
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    @property
    def ollama(self) -> dict:
        return self._config.get("ollama", {})

    @property
    def chromadb(self) -> dict:
        return self._config.get("chromadb", {})

    @property
    def ingestion(self) -> dict:
        return self._config.get("ingestion", {})

    @property
    def retrieval(self) -> dict:
        return self._config.get("retrieval", {})

    @property
    def api(self) -> dict:
        return self._config.get("api", {})

    @property
    def prompts(self) -> dict:
        return self._config.get("prompts", {})


# Singleton instance
config = Config()
