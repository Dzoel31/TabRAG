import logging
from typing import Optional, Dict
from contextlib import suppress
import threading
from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)
from pandas import DataFrame, isna

from uuid import NAMESPACE_URL, uuid5

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Serialize access to embedded storage in-process
_lock = threading.Lock()


def _point_id(
    document_id: str, page_number: object, chunk_number: object = None
) -> str:
    identity = f"{document_id}:{page_number}"
    if chunk_number is not None and not isna(chunk_number):
        identity += f":{chunk_number}"
    return str(uuid5(NAMESPACE_URL, identity))


class QdrantClientWrapper:
    """Qdrant backend vector store

    Args:
        url (str): The URL of the Qdrant instance. local, memory or <cloud>
    """

    def __init__(
        self,
        url: Optional[str] | None = None,
        path: Optional[str] | None = None,
        location: Optional[str] | None = None,
    ):
        self.url = url
        self.path = path
        self.location = location

    def _make_client(self) -> QdrantClient:
        if self.url:
            return QdrantClient(url=self.url)
        if self.path:
            return QdrantClient(path=self.path)
        if self.location:
            return QdrantClient(location=self.location)
        raise ValueError("One of 'url', 'path', or 'location' must be provided.")

    def create_collection(self, collection_name: str, vector_size: int):
        with _lock:
            client = self._make_client()
            try:
                if client.collection_exists(collection_name):
                    info = client.get_collection(collection_name)
                    existing_size = info.config.params.vectors.size
                    if existing_size != vector_size:
                        raise ValueError(
                            f"Collection vector size is {existing_size}; "
                            f"requested {vector_size}. "
                            "Rebuild into a new collection."
                        )
                    return
                client.create_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(
                        size=vector_size, distance=Distance.COSINE
                    ),
                )
                logger.info(f"Collection created: {collection_name}")
            finally:
                with suppress(Exception):
                    client.close()

    def delete_collection(self, collection_name: str):
        with _lock:
            client = self._make_client()
            try:
                if client.collection_exists(collection_name):
                    client.delete_collection(collection_name=collection_name)
            finally:
                with suppress(Exception):
                    client.close()

    def list_documents(self, collection_name: str) -> list[dict[str, str]]:
        documents: dict[str, str] = {}
        next_page = None
        with _lock:
            client = self._make_client()
            try:
                if not client.collection_exists(collection_name):
                    return []
                while True:
                    points, next_page = client.scroll(
                        collection_name=collection_name,
                        limit=256,
                        offset=next_page,
                        with_payload=["document_id", "document_name"],
                        with_vectors=False,
                    )
                    for point in points:
                        payload = point.payload or {}
                        document_id = payload.get("document_id")
                        if document_id:
                            documents[str(document_id)] = str(
                                payload.get("document_name") or document_id
                            )
                    if next_page is None:
                        break
            finally:
                with suppress(Exception):
                    client.close()

        return [
            {"document_id": document_id, "document_name": document_name}
            for document_id, document_name in sorted(
                documents.items(), key=lambda item: item[1].casefold()
            )
        ]

    def delete_document(self, collection_name: str, document_id: str) -> None:
        with _lock:
            client = self._make_client()
            try:
                if client.collection_exists(collection_name):
                    client.delete(
                        collection_name=collection_name,
                        points_selector=Filter(
                            must=[
                                FieldCondition(
                                    key="document_id",
                                    match=MatchValue(value=document_id),
                                )
                            ]
                        ),
                        wait=True,
                    )
            finally:
                with suppress(Exception):
                    client.close()

    def add_document(self, collection_name: str, document: Dict | DataFrame):
        docs = []
        if isinstance(document, DataFrame):
            for _, row in document.iterrows():
                payload = {
                    "text": row["text"],
                    "document_id": row["document_id"],
                    "document_name": row["document_name"],
                    "total_pages": row["total_pages"],
                    "page_number": row["page_number"],
                }
                if "embedding_model" in row:
                    payload["embedding_model"] = row["embedding_model"]
                    payload["vector_size"] = int(row["vector_size"])
                if "chunk_number" in row:
                    payload["chunk_number"] = row["chunk_number"]
                docs.append(
                    PointStruct(
                        id=_point_id(
                            str(row["document_id"]),
                            row["page_number"],
                            row.get("chunk_number"),
                        ),
                        vector=row["embedding"],
                        payload=payload,
                    )
                )
        else:
            chunk_number = document.get("chunk_number")
            payload = {
                "text": document["text"],
                "document_id": document["document_id"],
                "document_name": document["document_name"],
                "total_pages": document["total_pages"],
                "page_number": document["page_number"],
            }
            if chunk_number is not None and not isna(chunk_number):
                payload["chunk_number"] = chunk_number
            docs.append(
                PointStruct(
                    id=_point_id(
                        str(document["document_id"]),
                        document["page_number"],
                        chunk_number,
                    ),
                    vector=document["embedding"],
                    payload=payload,
                )
            )

        with _lock:
            client = self._make_client()
            try:
                client.upload_points(collection_name=collection_name, points=docs)
                logger.info(f"Document added to Qdrant: {len(docs)} points")
            finally:
                with suppress(Exception):
                    client.close()

    def search(self, collection_name: str, query: list[float], top_k: int = 3):
        with _lock:
            client = self._make_client()
            try:
                # results = client.search(
                #     collection_name=collection_name, query_vector=query, limit=top_k
                # )
                print(f"top_k: {top_k}")
                results = client.query_points(
                    collection_name=collection_name, query=query, limit=top_k
                ).points
                logger.info(f"Search completed: retrieved {len(results)} results")
                return results
            finally:
                with suppress(Exception):
                    client.close()
