"""Client helpers for OpenAI-compatible chat completion endpoints."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from openai import OpenAI


def resolve_api_key(secrets=None) -> str:
    load_dotenv(override=False)
    environment_key = os.environ.get("TABRAG_API_KEY")
    if environment_key:
        return environment_key
    if secrets is None:
        try:
            import streamlit as st

            secrets = st.secrets
        except ImportError:
            secrets = {}
    try:
        return secrets["TABRAG_API_KEY"] or "not-needed"
    except KeyError:
        return "not-needed"
    except Exception as exc:
        from streamlit.errors import StreamlitSecretNotFoundError

        if isinstance(exc, StreamlitSecretNotFoundError):
            return "not-needed"
        raise


def create_chat_client(base_url: str, api_key: str | None = None) -> OpenAI:
    base_url = base_url.strip().rstrip("/")
    if not base_url.startswith(("http://", "https://")):
        raise ValueError("Endpoint URL must start with http:// or https://.")
    return OpenAI(base_url=base_url, api_key=api_key or resolve_api_key())


def check_connection(base_url: str, model: str, temperature: float = 0.0) -> str:
    if not model.strip():
        raise ValueError("Enter the model name served by the endpoint.")
    response = create_chat_client(base_url).chat.completions.create(
        model=model.strip(),
        messages=[{"role": "user", "content": "Reply with exactly: OK"}],
        temperature=temperature,
    )
    return response.choices[0].message.content or ""


def stream_chat(
    base_url: str,
    model: str,
    prompt: str,
    temperature: float = 0.0,
):
    if not model.strip():
        raise ValueError("Enter the model name served by the endpoint.")
    return create_chat_client(base_url).chat.completions.create(
        model=model.strip(),
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        stream=True,
    )
