from __future__ import annotations

import logging
from pathlib import Path

import streamlit as st
from langchain_core.prompts import PromptTemplate

from src.utils.embedding import EmbeddingModel, get_embedding_model
from src.utils.elastic import ElasticSearchClient
from src.utils.index_metadata import get_metadata, validate_metadata
from src.utils.llm import stream_chat
from src.utils.milvus import MilvusClient
from src.utils.qdrant import QdrantClientWrapper
from src.utils.settings_store import current_settings, initialize_session_state

logger = logging.getLogger(__name__)

st.set_page_config(page_title="Chat with Knowledge Base", page_icon="💬")
initialize_session_state(st.session_state)
st.title("Chat with Knowledge Base")


def render_retrieved_contexts(contexts: list[str]) -> None:
    with st.expander(f"Retrieved contexts ({len(contexts)})"):
        if not contexts:
            st.info("No documents were retrieved for this question.")
            return

        for index, context in enumerate(contexts, start=1):
            st.markdown(f"**Context {index}**")
            st.text(context)


for message in st.session_state.get("message_history", []):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and "retrieved_contexts" in message:
            render_retrieved_contexts(message["retrieved_contexts"])


def retrieve_context(
    settings: dict[str, object],
    query_vector: list[float],
    embedding_model: EmbeddingModel,
) -> list[str]:
    backend = settings.get("vector_backend")
    top_k = int(settings.get("top_docs") or 3)
    collection = str(settings.get("collection_name", ""))

    if backend == "elasticsearch":
        client = ElasticSearchClient(host=str(settings["es_host"]), index=collection)
        response = client.search(query_embedding=query_vector, size=top_k)
        hits = response.get("hits", {}).get("hits", [])
        return [
            str(
                hit.get("_source", {}).get(
                    "text", hit.get("_source", {}).get("Content", "")
                )
            )
            for hit in hits
        ]

    if backend == "qdrant":
        if settings.get("connection_type") == "remote":
            client = QdrantClientWrapper(
                url=f"http://{settings['qdrant_host']}:{settings['qdrant_port']}"
            )
        else:
            path = Path(str(settings["local_path_db"]))
            if not path.is_absolute():
                path = Path(__file__).resolve().parents[2] / path
            client = QdrantClientWrapper(path=str(path))
        points = client.search(collection, query_vector, top_k)
        return [str(point.payload.get("text", "")) for point in points]

    if backend == "milvus":
        client = MilvusClient(
            collection_name=collection,
            embedding=embedding_model,
            connection_mode=str(settings["connection_type"]),
            uri=str(settings["milvus_uri"]),
            host=str(settings["milvus_host"]),
            port=str(settings["milvus_port"]),
        )
        documents = client.search_by_vector(query_vector, top_k)
        return [doc.page_content for doc in documents]

    raise ValueError(f"Unsupported vector backend: {backend}")


def format_prompt(context: list[str], question: str) -> str:
    template = """Jawab dalam Bahasa Indonesia berdasarkan konteks yang diberikan.
Jika konteks mengandung tabel, pahami isinya sebelum menjawab.
Jika jawaban tidak ada, jawab: "Saya tidak memiliki informasi terkait."

Konteks:
{context}

Pertanyaan:
{question}"""
    prompt = PromptTemplate.from_template(template)
    return prompt.format(context="\n\n".join(context), question=question)


question = st.chat_input("Ask a question about the knowledge base")
if question:
    settings = current_settings(st.session_state)
    if not str(settings.get("llm_model", "")).strip():
        st.error("Set the LLM model name in Settings first.")
        st.stop()

    user_message = {"role": "user", "content": question}
    st.session_state.setdefault("message_history", []).append(user_message)
    with st.chat_message("user"):
        st.markdown(question)

    try:
        embedding_model = get_embedding_model(
            str(settings["embedding_model"]),
            str(settings.get("prefix") or ""),
            load_audio_config=bool(settings.get("load_audio_config", False)),
            load_vision_config=bool(settings.get("load_vision_config", False)),
        )
        vector_size = embedding_model.embedding_size
        if vector_size is None:
            raise ValueError("The selected embedding model returned no vector size.")
        validate_metadata(
            get_metadata(settings), str(settings["embedding_model"]), int(vector_size)
        )
        query_vector = embedding_model.embed(
            question,
            prefix=str(settings.get("prefix") or ""),
            type="query",
        )[0]
        contexts = retrieve_context(settings, query_vector, embedding_model)
        prompt = format_prompt(contexts, question)

        with st.chat_message("assistant"):
            with st.spinner("Generating response..."):
                response_area = st.empty()
                response_text = ""
                stream = stream_chat(
                    str(settings["llm_base_url"]),
                    str(settings["llm_model"]),
                    prompt,
                    float(settings["temperature"]),
                )
                for chunk in stream:
                    if not chunk.choices:
                        continue
                    response_text += chunk.choices[0].delta.content or ""
                    response_area.markdown(response_text)
            render_retrieved_contexts(contexts)
        st.session_state.message_history.append(
            {
                "role": "assistant",
                "content": response_text,
                "retrieved_contexts": contexts,
            }
        )
    except Exception as exc:
        logger.exception("Chat request failed")
        st.error(f"Could not answer this question: {exc}")
