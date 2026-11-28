from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from src.utils import elastic, milvus, qdrant


def test_elasticsearch_create_index_preserves_existing_index():
    class Indices:
        def __init__(self):
            self.deleted = False

        def exists(self, index):
            return True

        def delete(self, index):
            self.deleted = True

    client = elastic.ElasticSearchClient.__new__(elastic.ElasticSearchClient)
    client.client = SimpleNamespace(indices=Indices())
    client.index = "existing"
    client.verbose = False

    client.create_index()

    assert not client.client.indices.deleted


def test_qdrant_create_collection_preserves_matching_collection(monkeypatch):
    class Client:
        def __init__(self):
            self.deleted = False

        def collection_exists(self, _name):
            return True

        def get_collection(self, _name):
            vectors = SimpleNamespace(size=384)
            params = SimpleNamespace(vectors=vectors)
            return SimpleNamespace(config=SimpleNamespace(params=params))

        def delete_collection(self, **_kwargs):
            self.deleted = True

        def close(self):
            pass

    client = Client()
    wrapper = qdrant.QdrantClientWrapper(path="unused")
    monkeypatch.setattr(wrapper, "_make_client", lambda: client)

    wrapper.create_collection("existing", 384)

    assert not client.deleted


def test_qdrant_rejects_dimension_mismatch_without_deleting(monkeypatch):
    class Client:
        deleted = False

        def collection_exists(self, _name):
            return True

        def get_collection(self, _name):
            vectors = SimpleNamespace(size=384)
            params = SimpleNamespace(vectors=vectors)
            return SimpleNamespace(config=SimpleNamespace(params=params))

        def delete_collection(self, **_kwargs):
            self.deleted = True

        def close(self):
            pass

    client = Client()
    wrapper = qdrant.QdrantClientWrapper(path="unused")
    monkeypatch.setattr(wrapper, "_make_client", lambda: client)

    with pytest.raises(ValueError, match="vector size"):
        wrapper.create_collection("existing", 768)
    assert not client.deleted


def test_milvus_insert_defaults_to_preserving_existing_collection(
    tmp_path, monkeypatch
):
    captured = {}

    def fake_from_documents(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(
        milvus.Milvus,
        "from_documents",
        staticmethod(fake_from_documents),
    )
    wrapper = milvus.MilvusClient(
        collection_name="existing",
        documents=[Document(page_content="text")],
        embedding=object(),
        uri=str(tmp_path / "milvus.db"),
    )

    assert wrapper.client is not None
    assert captured["drop_old"] is False


def test_milvus_uses_precomputed_vectors_for_indexing(tmp_path, monkeypatch):
    captured = {}

    class FakeMilvus:
        def __init__(self, **kwargs):
            captured["init"] = kwargs

        def add_embeddings(self, **kwargs):
            captured["insert"] = kwargs

    monkeypatch.setattr(milvus, "Milvus", FakeMilvus)
    wrapper = milvus.MilvusClient(
        collection_name="staging",
        documents=[Document(page_content="text", metadata={"page_number": 1})],
        vectors=[[0.1, 0.2]],
        embedding=object(),
        uri=str(tmp_path / "milvus.db"),
    )

    assert wrapper.client is not None
    assert captured["insert"]["embeddings"] == [[0.1, 0.2]]
    assert captured["insert"]["texts"] == ["text"]
