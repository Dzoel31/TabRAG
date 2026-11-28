import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

import src.utils.llm as llm
from src.utils.llm import (
    check_connection,
    create_chat_client,
    resolve_api_key,
    stream_chat,
)


class OpenAICompatibleHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        request = json.loads(self.rfile.read(length))
        self.server.last_request = request
        if request.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            chunk = {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": request["model"],
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "streamed"},
                        "finish_reason": None,
                    }
                ],
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            return
        response = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1,
            "model": request["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "OK"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        payload = json.dumps(response).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args):
        pass


@pytest.fixture
def endpoint():
    server = ThreadingHTTPServer(("127.0.0.1", 0), OpenAICompatibleHandler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", server
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_openai_sdk_client_uses_configured_endpoint_and_model(endpoint):
    base_url, server = endpoint

    result = check_connection(base_url, "llama.cpp-model", 0.2)

    assert result == "OK"
    assert server.last_request["model"] == "llama.cpp-model"
    assert server.last_request["temperature"] == 0.2


def test_client_rejects_invalid_url_and_missing_model(endpoint):
    with pytest.raises(ValueError, match="Endpoint URL"):
        create_chat_client("localhost:8080/v1")
    with pytest.raises(ValueError, match="model name"):
        check_connection(endpoint[0], "  ")


def test_openai_compatible_stream_returns_incremental_chunks(endpoint):
    base_url, _ = endpoint

    chunks = list(stream_chat(base_url, "llama.cpp-model", "hello"))

    assert chunks[0].choices[0].delta.content == "streamed"


def test_api_key_is_optional_and_environment_key_takes_precedence(monkeypatch):
    monkeypatch.setattr(llm, "load_dotenv", lambda override=False: None)
    monkeypatch.delenv("TABRAG_API_KEY", raising=False)
    assert resolve_api_key(secrets={}) == "not-needed"
    monkeypatch.setenv("TABRAG_API_KEY", "environment-secret")
    assert resolve_api_key(secrets={"TABRAG_API_KEY": "streamlit-secret"}) == (
        "environment-secret"
    )
