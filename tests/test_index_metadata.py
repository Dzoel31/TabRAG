import pytest

from src.utils import index_metadata


def test_manifest_is_keyed_by_selected_store_and_model(tmp_path, monkeypatch):
    monkeypatch.setattr(index_metadata, "MANIFEST_PATH", tmp_path / "index.json")
    settings = {
        "vector_backend": "qdrant",
        "connection_type": "local",
        "local_path_db": "vectors.db",
        "collection_name": "rag-test",
    }

    index_metadata.set_metadata(settings, "sentence-transformers/test", 384)

    assert index_metadata.get_metadata(settings) == {
        "embedding_model": "sentence-transformers/test",
        "vector_size": 384,
    }
    index_metadata.validate_metadata(
        index_metadata.get_metadata(settings), "sentence-transformers/test", 384
    )


@pytest.mark.parametrize(
    ("metadata", "model", "size", "message"),
    [
        (None, "model", 384, "metadata is missing"),
        ({"embedding_model": "old", "vector_size": 384}, "new", 384, "model mismatch"),
        (
            {"embedding_model": "model", "vector_size": 768},
            "model",
            384,
            "dimension mismatch",
        ),
    ],
)
def test_validate_metadata_rejects_missing_or_incompatible_index(
    metadata, model, size, message
):
    with pytest.raises(ValueError, match=message):
        index_metadata.validate_metadata(metadata, model, size)
