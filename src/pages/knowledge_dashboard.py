from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
from uuid import uuid4

import pandas as pd
import streamlit as st
from langchain_core.documents import Document

from src.utils.embedding import EmbeddingModel, get_embedding_model
from src.utils.elastic import ElasticSearchClient
from src.utils.index_metadata import set_metadata
from src.utils.milvus import MilvusClient
from src.utils.parsing import DocumentParser
from src.utils.qdrant import QdrantClientWrapper
from src.utils.settings_store import (
    current_settings,
    initialize_session_state,
    save_settings,
)

BASE_DIR = Path(__file__).resolve().parents[2]
PDF_DIR = BASE_DIR / "src" / "data" / "pdf"
JSON_DIR = BASE_DIR / "src" / "data" / "json"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(page_title="Knowledge Dashboard", page_icon="📚")
initialize_session_state(st.session_state)
st.session_state.setdefault("pdf_uploader_key", str(uuid4()))
if rebuild_message := st.session_state.pop("_index_rebuild_message", None):
    st.success(rebuild_message)


def read_parsed_document(path: Path) -> tuple[dict, pd.DataFrame]:
    with path.open("r", encoding="utf-8") as document_file:
        data = json.load(document_file)
    pages = data.get("content", [])
    if not pages:
        raise ValueError(f"No parsed pages were found in {path.name}.")
    metadata_keys = ["document_id", "document_name", "parse_time", "total_pages"]
    metadata = {key: data.get(key) for key in metadata_keys}
    frame = pd.DataFrame(pages)
    for key, value in metadata.items():
        frame[key] = value
    return data, frame


def qdrant_client(settings: dict[str, object]) -> QdrantClientWrapper:
    if settings.get("connection_type") == "remote":
        return QdrantClientWrapper(
            url=f"http://{settings['qdrant_host']}:{settings['qdrant_port']}"
        )
    path = Path(str(settings.get("local_path_db")))
    if not path.is_absolute():
        path = BASE_DIR / path
    return QdrantClientWrapper(path=str(path))


def index_document_frame(
    frame: pd.DataFrame,
    settings: dict[str, object],
    embedding_model: EmbeddingModel,
) -> None:
    backend = settings.get("vector_backend")
    if backend == "elasticsearch":
        client = ElasticSearchClient(
            host=str(settings["es_host"]),
            index=str(settings["collection_name"]),
        )
        client.bulk_index(frame, refresh=True)
        return

    if backend == "qdrant":
        client = qdrant_client(settings)
        client.create_collection(
            collection_name=str(settings["collection_name"]),
            vector_size=embedding_model.embedding_size,
        )
        client.add_document(str(settings["collection_name"]), frame)
        return

    if backend == "milvus":
        documents = [
            Document(
                page_content=row["text"],
                metadata={
                    "document_id": row["document_id"],
                    "document_name": row["document_name"],
                    "total_pages": int(row["total_pages"]),
                    "page_number": int(row["page_number"]),
                    "embedding_model": row["embedding_model"],
                    "vector_size": int(row["vector_size"]),
                },
            )
            for _, row in frame.iterrows()
        ]
        MilvusClient(
            collection_name=str(settings["collection_name"]),
            documents=documents,
            vectors=frame["embedding"].tolist(),
            embedding=embedding_model,
            connection_mode=str(settings["connection_type"]),
            uri=str(settings["milvus_uri"]),
            host=str(settings["milvus_host"]),
            port=str(settings["milvus_port"]),
            drop_old=False,
        )
        return

    raise ValueError(f"Unsupported vector backend: {backend}")


st.title("Knowledge Dashboard")
uploaded_documents = st.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True,
    key=st.session_state.pdf_uploader_key,
    help="Upload one or more PDF documents for parsing.",
)

if uploaded_documents:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    for uploaded in uploaded_documents:
        with (PDF_DIR / Path(uploaded.name).name).open("wb") as target:
            target.write(uploaded.getbuffer())
    st.session_state.pdf_uploader_key = str(uuid4())
    st.rerun()

pdf_files = sorted(PDF_DIR.glob("*.pdf")) if PDF_DIR.exists() else []
selected_pdf = st.selectbox(
    "Select a document to process",
    ["All documents"] + [path.name for path in pdf_files],
)
parse_button = st.button("Process PDFs", disabled=not pdf_files)

if parse_button:
    targets = pdf_files if selected_pdf == "All documents" else [PDF_DIR / selected_pdf]
    JSON_DIR.mkdir(parents=True, exist_ok=True)
    progress = st.progress(0, text="Parsing documents...")
    errors = []
    for position, pdf_path in enumerate(targets, start=1):
        try:
            parser = DocumentParser(
                pdf_path=pdf_path,
                chunk_strategy=st.session_state.chunk_strategy,
                embedding_model=st.session_state.embedding_model,
            )
            parsed = parser.parse_pdf()
            parser.to_json(parsed)
        except Exception as exc:
            logger.exception("Failed to parse %s", pdf_path.name)
            errors.append(f"{pdf_path.name}: {exc}")
        progress.progress(position / len(targets), text=f"Processed {pdf_path.name}")
    if errors:
        st.error("Some documents could not be parsed: " + "; ".join(errors))
    else:
        st.success(f"Parsed {len(targets)} PDF document(s).")

st.subheader("Parsed documents")
json_files = sorted(JSON_DIR.glob("*.json")) if JSON_DIR.exists() else []
if not json_files:
    st.info("Process a PDF before building the vector index.")
else:
    selected_json = st.selectbox(
        "Preview parsed document", [path.name for path in json_files]
    )
    try:
        _, preview = read_parsed_document(JSON_DIR / selected_json)
        st.dataframe(preview)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        st.error(f"Could not load parsed document: {exc}")

    st.info(
        "Rebuild creates a new index from every parsed JSON file. The current index "
        "remains active unless the rebuild succeeds."
    )
    rebuild = st.button("Rebuild Vector Index", type="primary")
    if rebuild:
        settings = current_settings(st.session_state)
        old_collection = str(settings["collection_name"])
        suffix = uuid4().hex[:8]
        safe_collection = re.sub(r"[^a-zA-Z0-9_]+", "_", old_collection).strip("_")
        safe_collection = (safe_collection or "rag_faq").lower()
        staging_name = f"{safe_collection[:190]}_rebuild_{suffix}"
        staging_settings = {**settings, "collection_name": staging_name}
        model_name = str(settings["embedding_model"]).strip()
        if not model_name:
            st.error("Set a Hugging Face embedding model in Settings first.")
            st.stop()

        try:
            embedding_model = get_embedding_model(
                model_name,
                str(settings.get("prefix") or ""),
            )
            vector_size = embedding_model.embedding_size
            if not vector_size:
                raise ValueError(
                    "The selected embedding model returned no vector size."
                )

            progress = st.progress(0, text="Building a temporary vector index...")
            for position, json_path in enumerate(json_files, start=1):
                data, frame = read_parsed_document(json_path)
                vectors = embedding_model.embed(
                    frame["text"].fillna("").astype(str).tolist(),
                    prefix=str(settings.get("prefix") or ""),
                    type="document",
                )
                frame["embedding"] = vectors
                frame["embedding_model"] = model_name
                frame["vector_size"] = int(vector_size)
                index_document_frame(frame, staging_settings, embedding_model)

                data["embedding_model"] = model_name
                data["vector_size"] = int(vector_size)
                for page, vector in zip(data.get("content", []), vectors):
                    page["embedding"] = vector
                temp_path = json_path.with_suffix(".json.tmp")
                with temp_path.open("w", encoding="utf-8") as document_file:
                    json.dump(data, document_file, indent=2, ensure_ascii=False)
                os.replace(temp_path, json_path)
                progress.progress(
                    position / len(json_files), text=f"Indexed {json_path.name}"
                )

            set_metadata(staging_settings, model_name, int(vector_size))
            active_settings = {**settings, "collection_name": staging_name}
            save_settings(active_settings)
            st.session_state.collection_name = staging_name
            st.session_state["_index_rebuild_message"] = (
                f"Indexed {len(json_files)} document(s). New active collection: "
                f"{staging_name}. The previous index was preserved."
            )
            st.rerun()
        except Exception as exc:
            logger.exception("Vector index rebuild failed")
            st.error(f"Index rebuild failed. The previous index remains active: {exc}")
