"""Configuration management for the RAG chatbot system."""

import json
import os
from typing import Any, Dict, Optional

# Project root directory
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Default paths
DEFAULT_PATHS = {
    "input_docs_dir": os.path.join(PROJECT_ROOT, "input_docs"),
    "chroma_db_dir": os.path.join(PROJECT_ROOT, "chroma_db"),
    "config_dir": os.path.join(PROJECT_ROOT, "config"),
    "logs_dir": os.path.join(PROJECT_ROOT, "logs"),
}

# Default configuration
DEFAULT_CONFIG = {
    "chunk_size": 512,
    "overlap": 64,
    "top_k": 10,
    "hybrid_weight": 0.5,
    "rerank_top_k": 20,
    "use_local_llm": True,
    "llm_model_name": "Qwen/Qwen2.5-1.5B-Instruct",
    "embedding_model_name": "sentence-transformers/all-MiniLM-L6-v2",
    "reranker_model_name": "cross-encoder/ms-marco-MiniLM-L6-v2",
    "hyde_enabled": False,
    "expansion_enabled": False,
    "max_retrieved_chunks": 20,
    "temperature": 0.7,
    "max_new_tokens": 512,
    "collection_name": "rag_docs",
}


class Config:
    """Manages configuration for the RAG chatbot system."""

    def __init__(self, config_file: Optional[str] = None):
        self._config: Dict[str, Any] = dict(DEFAULT_CONFIG)
        self._config_file = config_file or os.path.join(
            DEFAULT_PATHS["config_dir"], "default_config.json"
        )
        self._load_from_file()

    def _load_from_file(self) -> None:
        """Load configuration from JSON file, merging with defaults."""
        if os.path.exists(self._config_file):
            try:
                with open(self._config_file, "r") as f:
                    file_config = json.load(f)
                self._config.update(file_config)
            except (json.JSONDecodeError, IOError) as e:
                print(f"Warning: Could not load config from {self._config_file}: {e}")

    def save(self, filepath: Optional[str] = None) -> None:
        """Save current configuration to JSON file."""
        save_path = filepath or self._config_file
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(self._config, f, indent=2)

    def get(self, key: str, default: Any = None) -> Any:
        """Get a configuration value."""
        return self._config.get(key, default)

    def set(self, key: str, value: Any) -> None:
        """Set a configuration value."""
        self._config[key] = value

    def update(self, updates: Dict[str, Any]) -> None:
        """Update multiple configuration values at once."""
        self._config.update(updates)

    def to_dict(self) -> Dict[str, Any]:
        """Return full configuration as a dictionary."""
        return dict(self._config)

    def __repr__(self) -> str:
        return f"Config({json.dumps(self._config, indent=2)})"


# Singleton instance
_default_config: Optional[Config] = None


def get_config(config_file: Optional[str] = None) -> Config:
    """Get or create the default configuration singleton."""
    global _default_config
    if _default_config is None or config_file is not None:
        cfg_file = config_file or os.path.join(
            DEFAULT_PATHS["config_dir"], "default_config.json"
        )
        # Ensure default config file exists
        if not os.path.exists(cfg_file):
            os.makedirs(os.path.dirname(cfg_file), exist_ok=True)
            with open(cfg_file, "w") as f:
                json.dump(DEFAULT_CONFIG, f, indent=2)
        _default_config = Config(cfg_file)
    return _default_config


def update_config(updates: Dict[str, Any], save: bool = True) -> Config:
    """Update configuration and optionally save."""
    cfg = get_config()
    cfg.update(updates)
    if save:
        cfg.save()
    return cfg


def reset_config() -> Config:
    """Reset configuration to defaults."""
    global _default_config
    cfg_file = os.path.join(DEFAULT_PATHS["config_dir"], "default_config.json")
    _default_config = None
    cfg = get_config(cfg_file)
    cfg.save()
    return cfg