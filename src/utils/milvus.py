from langchain_milvus import Milvus
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from pathlib import Path
import logging
from uuid import NAMESPACE_URL, uuid4, uuid5

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def milvus_document_id(document: Document, position: int) -> str:
    metadata = document.metadata or {}
    document_id = metadata.get("document_id")
    page_number = metadata.get("page_number")
    chunk_number = metadata.get("chunk_number")
    if document_id is None or page_number is None:
        return str(uuid4())

    chunk_key = position if chunk_number is None else chunk_number
    return str(uuid5(NAMESPACE_URL, f"{document_id}:{page_number}:{chunk_key}"))


class MilvusClient:
    """Milvus backend vector store

    Args:
        collection_name (str): The name of the collection.
        documents (list): A list of documents to be stored.
        embedding: The embedding model to use for document vectors.
        connection_mode (str): "local" to use a file URI, "remote" for host/port.
        uri (str): Local file path/URI for Milvus Lite style persistence.
        host (str): Milvus server host (for remote mode).
        port (str | int): Milvus server port (for remote mode).
        drop_old (bool): Whether to drop and recreate the collection.
    """

    def __init__(
        self,
        collection_name: str = "rag_faq",
        documents: list[Document] | None = None,
        vectors: list[list[float]] | None = None,
        embedding: Embeddings | None = None,
        connection_mode: str = "local",
        uri: str | None = "src/data/milvus/vector_store.db",
        host: str = "127.0.0.1",
        port: str | int = "19530",
        drop_old: bool = False,
    ):
        self.collection_name = collection_name
        self.connection_mode = connection_mode
        self.uri = Path(uri) if uri else None
        self.host = host
        self.port = str(port)
        self.documents = documents or []
        self.vectors = vectors or []
        self.ids = [
            milvus_document_id(document, position)
            for position, document in enumerate(self.documents)
        ]

        if embedding is None and (self.documents or self.vectors):
            raise ValueError("An Embeddings instance must be provided for MilvusClient")

        # Ensure local directory exists if using file-based store
        connection_args: dict
        if self.connection_mode == "local":
            if self.uri is None:
                raise ValueError("uri must be provided for local Milvus connection")
            self.uri.parent.mkdir(parents=True, exist_ok=True)
            connection_args = {"uri": str(self.uri)}
        else:
            connection_args = {"host": self.host, "port": self.port}

        try:
            common = {
                "embedding_function": embedding,
                "collection_name": collection_name,
                "connection_args": connection_args,
                "index_params": {"metric_type": "COSINE", "index_type": "FLAT"},
            }
            if self.documents and self.vectors:
                self.client = Milvus(**common)
                self.client.add_embeddings(
                    texts=[document.page_content for document in self.documents],
                    embeddings=self.vectors,
                    metadatas=[document.metadata for document in self.documents],
                    ids=self.ids,
                )
            elif self.documents:
                self.client = Milvus.from_documents(
                    documents=self.documents,
                    embedding=embedding,
                    collection_name=collection_name,
                    connection_args=connection_args,
                    index_params=common["index_params"],
                    ids=self.ids,
                    drop_old=drop_old,
                )
            else:
                self.client = Milvus(**common)
        except Exception as e:
            logger.error(f"Error initializing Milvus client: {e}")
            raise

    def retriever(self, top_k: int):
        return self.client.as_retriever(search_kwargs={"k": top_k})

    def search_by_vector(self, query_vector: list[float], top_k: int):
        return self.client.similarity_search_by_vector(query_vector, k=top_k)

    def list_documents(self) -> list[dict[str, str]]:
        documents: dict[str, str] = {}
        iterator = self.client.client.query_iterator(
            collection_name=self.collection_name,
            batch_size=1000,
            filter="",
            output_fields=["document_id", "document_name"],
        )
        try:
            while rows := iterator.next():
                for row in rows:
                    document_id = row.get("document_id")
                    if document_id:
                        documents[str(document_id)] = str(
                            row.get("document_name") or document_id
                        )
        finally:
            iterator.close()
        return [
            {"document_id": document_id, "document_name": document_name}
            for document_id, document_name in sorted(
                documents.items(), key=lambda item: item[1].casefold()
            )
        ]

    def delete_document(self, document_id: str) -> None:
        escaped_id = document_id.replace("\\", "\\\\").replace('"', '\\"')
        deleted = self.client.delete(expr=f'document_id == "{escaped_id}"')
        if not deleted:
            raise RuntimeError(f"Milvus did not delete document {document_id}.")
