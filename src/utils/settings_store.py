"""Local persistence for non-secret application settings."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import MutableMapping

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SETTINGS_PATH = PROJECT_ROOT / "src" / "data" / "settings.json"
DEFAULT_EMBEDDING_MODEL = "google/embeddinggemma-2"
LEGACY_DEFAULT_EMBEDDING_MODEL = "nomic-ai/nomic-embed-text-v1.5"

DEFAULT_SETTINGS: dict[str, object] = {
    "embedding_model": DEFAULT_EMBEDDING_MODEL,
    "load_audio_config": False,
    "load_vision_config": False,
    "llm_base_url": "http://localhost:8080/v1",
    "llm_model": "",
    "temperature": 0.0,
    "prefix": "",
    "database": "",
    "vector_backend": "elasticsearch",
    "es_host": "https://localhost:9200",
    "milvus_host": "127.0.0.1",
    "milvus_port": "19530",
    "milvus_uri": "src/data/milvus/vector_store.db",
    "qdrant_host": "127.0.0.1",
    "qdrant_port": "6333",
    "collection_name": "rag_faq",
    "connection_type": "local",
    "local_path_db": "src/data/qdrant/vector_store.db",
    "chunk_strategy": "page",
    "chunk_size": 0,
    "chunk_overlap": 0,
    "top_docs": 3,
}


def load_settings() -> dict[str, object]:
    if not SETTINGS_PATH.exists():
        return {}
    with SETTINGS_PATH.open("r", encoding="utf-8") as settings_file:
        stored = json.load(settings_file)
    if not isinstance(stored, dict):
        raise ValueError("Local settings must contain a JSON object.")
    settings = {key: value for key, value in stored.items() if key in DEFAULT_SETTINGS}
    if settings.get("embedding_model") == LEGACY_DEFAULT_EMBEDDING_MODEL:
        settings["embedding_model"] = DEFAULT_EMBEDDING_MODEL
    return settings


def save_settings(settings: dict[str, object]) -> None:
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    safe_settings = {
        key: value for key, value in settings.items() if key in DEFAULT_SETTINGS
    }
    temp_path = SETTINGS_PATH.with_suffix(".json.tmp")
    with temp_path.open("w", encoding="utf-8") as settings_file:
        json.dump(safe_settings, settings_file, indent=2, ensure_ascii=False)
    os.replace(temp_path, SETTINGS_PATH)


def reset_settings() -> None:
    SETTINGS_PATH.unlink(missing_ok=True)


def initialize_session_state(state: MutableMapping) -> None:
    if state.get("_settings_initialized"):
        return
    stored = load_settings()
    for key, default in DEFAULT_SETTINGS.items():
        state[key] = stored.get(key, default)
    state["_settings_initialized"] = True


def current_settings(state: MutableMapping) -> dict[str, object]:
    return {key: state.get(key, default) for key, default in DEFAULT_SETTINGS.items()}
