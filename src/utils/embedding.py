from langchain_core.embeddings import Embeddings
from typing import Any, List, Optional
import logging
import streamlit as st

from src.utils.settings_store import DEFAULT_EMBEDDING_MODEL

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_sentence_transformer(model_name: str, **kwargs):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, **kwargs)


def default_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class EmbeddingModel(Embeddings):
    def __init__(
        self,
        model_name: Optional[str] = None,
        prompt: Optional[dict] = None,
        device: Optional[str] = None,
        default_prompt: str = "retrieval",
        prefix: Optional[str] = None,
        load_audio_config: bool = False,
        load_vision_config: bool = False,
    ):
        """
        Initializes a SentenceTransformers embedding model.

        Args:
            model_name (str): The name of the SentenceTransformer model to use.
        """
        self.model_name = model_name if model_name else DEFAULT_EMBEDDING_MODEL
        self.prompt = {
            "classification": "Classify the following text: ",
            "retrieval": "Retrieve semantically similar text: ",
            "clustering": "Identify topics or themes based on the text: ",
        }
        self.device = device or default_device()
        self.default_prompt = default_prompt
        self.prefix = prefix
        self.load_audio_config = load_audio_config
        self.load_vision_config = load_vision_config
        logger.info(
            (
                f"Initializing SentenceTransformer with model '{self.model_name}' "
                f"on device '{self.device}'"
            )
        )
        model_kwargs = {
            "device": self.device,
            "trust_remote_code": True,
        }
        if self.model_name == DEFAULT_EMBEDDING_MODEL:
            config_kwargs = {}
            if not load_audio_config:
                config_kwargs["audio_config"] = None
            if not load_vision_config:
                config_kwargs["vision_config"] = None
            model_kwargs["config_kwargs"] = config_kwargs
        else:
            model_kwargs["prompts"] = self.prompt
            model_kwargs["default_prompt_name"] = self.default_prompt
        self.model = load_sentence_transformer(self.model_name, **model_kwargs)

    def embed(
        self,
        texts: str | List[str],
        prefix: Optional[str] = None,
        type: Optional[str] = None,
    ) -> List[Any]:
        """
        Generates embeddings for a list of texts.

        Args:
            texts (List[str]): A list of strings to embed.
            prefix (str, optional): A prefix to prepend to each text before embedding.
        Returns:
            List[List[float]]: A list of embeddings, where each embedding is a list of
                floats.
        """
        if isinstance(texts, str):
            texts = [texts]
        logger.info(f"Generating embeddings for {len(texts)} texts")
        prefixes = prefix.split(",") if prefix else []

        if prefixes:
            if type == "document":
                texts = [f"{prefixes[0]}: {text}" for text in texts]
            elif type == "query" and len(prefixes) > 1:
                texts = [f"{prefixes[1]}: {text}" for text in texts]

        encode_kwargs = {"convert_to_tensor": False, "show_progress_bar": True}
        if not prefixes and self.model_name == DEFAULT_EMBEDDING_MODEL:
            if type == "query":
                embeddings = self.model.encode_query(texts, **encode_kwargs)
            elif type == "document":
                embeddings = self.model.encode_document(texts, **encode_kwargs)
            else:
                embeddings = self.model.encode(texts, **encode_kwargs)
        else:
            embeddings = self.model.encode(texts, **encode_kwargs)
        return embeddings.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed(texts, prefix=self.prefix, type="document")

    def embed_query(self, text: str) -> list[float]:
        return self.embed(text, prefix=self.prefix, type="query")[0]

    @property
    def embedding_size(self) -> int | None:
        """
        Returns the size of the embedding vector.

        Returns:
            int: The size of the embedding vector.
        """
        return self.model.get_sentence_embedding_dimension()


@st.cache_resource
def get_embedding_model(
    model_name: str,
    prefix: str = "",
    load_audio_config: bool = False,
    load_vision_config: bool = False,
) -> EmbeddingModel:
    return EmbeddingModel(
        model_name=model_name,
        prefix=prefix,
        load_audio_config=load_audio_config,
        load_vision_config=load_vision_config,
    )


def main():
    # Example usage
    texts = ["Hello, world!", "This is a test sentence."]
    embedding_model = EmbeddingModel()
    embeddings = embedding_model.embed(texts)

    for text, embedding in zip(texts, embeddings):
        print(f"Text: {text}\nEmbedding: {embedding[:5]}\n")

    print(f"Embedding size: {embedding_model.embedding_size}")


if __name__ == "__main__":
    main()
