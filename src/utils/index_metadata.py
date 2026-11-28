"""Local manifest that binds each active vector index to its embedding model."""

from __future__ import annotations

import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "src" / "data" / "index_metadata.json"


def index_key(settings: dict[str, object]) -> str:
    backend = str(settings.get("vector_backend", ""))
    collection = str(settings.get("collection_name", ""))
    if backend == "elasticsearch":
        connection = str(settings.get("es_host", ""))
    elif backend == "milvus":
        connection = (
            str(settings.get("milvus_uri", ""))
            if settings.get("connection_type") == "local"
            else f"{settings.get('milvus_host', '')}:{settings.get('milvus_port', '')}"
        )
    else:
        connection = (
            str(settings.get("local_path_db", ""))
            if settings.get("connection_type") == "local"
            else f"{settings.get('qdrant_host', '')}:{settings.get('qdrant_port', '')}"
        )
    return f"{backend}|{connection}|{collection}"


def load_manifest() -> dict[str, dict[str, object]]:
    if not MANIFEST_PATH.exists():
        return {}
    with MANIFEST_PATH.open("r", encoding="utf-8") as manifest_file:
        value = json.load(manifest_file)
    if not isinstance(value, dict):
        raise ValueError("Index metadata must contain a JSON object.")
    return value


def get_metadata(settings: dict[str, object]) -> dict[str, object] | None:
    return load_manifest().get(index_key(settings))


def set_metadata(
    settings: dict[str, object], model_name: str, vector_size: int
) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    manifest[index_key(settings)] = {
        "embedding_model": model_name,
        "vector_size": vector_size,
    }
    temp_path = MANIFEST_PATH.with_suffix(".json.tmp")
    with temp_path.open("w", encoding="utf-8") as manifest_file:
        json.dump(manifest, manifest_file, indent=2, ensure_ascii=False)
    os.replace(temp_path, MANIFEST_PATH)


def remove_metadata(settings: dict[str, object]) -> None:
    manifest = load_manifest()
    if manifest.pop(index_key(settings), None) is None:
        return
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp_path = MANIFEST_PATH.with_suffix(".json.tmp")
    with temp_path.open("w", encoding="utf-8") as manifest_file:
        json.dump(manifest, manifest_file, indent=2, ensure_ascii=False)
    os.replace(temp_path, MANIFEST_PATH)


def validate_metadata(
    metadata: dict[str, object] | None, model_name: str, vector_size: int
) -> None:
    if metadata is None:
        raise ValueError("Index metadata is missing. Rebuild the vector index first.")
    if metadata.get("embedding_model") != model_name:
        raise ValueError("Embedding model mismatch. Rebuild the vector index first.")
    if metadata.get("vector_size") != vector_size:
        raise ValueError(
            "Embedding dimension mismatch. Rebuild the vector index first."
        )
