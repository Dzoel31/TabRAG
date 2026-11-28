from src.utils import embedding


class FakeSentenceTransformer:
    def __init__(self, *_args, **_kwargs):
        self.inputs = []

    def encode(self, texts, **_kwargs):
        self.inputs.append(texts)

        class TensorLike:
            def tolist(self):
                return [[0.1, 0.2] for _ in texts]

        return TensorLike()

    def get_sentence_embedding_dimension(self):
        return 2


def test_embedding_model_uses_document_and_query_prefixes(monkeypatch):
    monkeypatch.setattr(embedding, "load_sentence_transformer", FakeSentenceTransformer)
    model = embedding.EmbeddingModel(
        model_name="hf/test", prefix="passage,query", device="cpu"
    )

    model.embed_documents(["one document"])
    model.embed_query("one question")

    assert model.model.inputs == [["passage: one document"], ["query: one question"]]
    assert model.embedding_size == 2
