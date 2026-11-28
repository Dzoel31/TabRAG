import json

from src.utils import settings_store


def test_settings_round_trip_excludes_secrets_and_reset_removes_file(
    tmp_path, monkeypatch
):
    path = tmp_path / "settings.json"
    monkeypatch.setattr(settings_store, "SETTINGS_PATH", path)

    settings_store.save_settings(
        {
            "llm_model": "test-model",
            "llm_base_url": "http://localhost:8080/v1",
            "TABRAG_API_KEY": "secret",
        }
    )

    assert settings_store.load_settings() == {
        "llm_model": "test-model",
        "llm_base_url": "http://localhost:8080/v1",
    }
    assert "TABRAG_API_KEY" not in json.loads(path.read_text(encoding="utf-8"))

    settings_store.reset_settings()
    assert not path.exists()


def test_session_state_loads_defaults_and_saved_values(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    monkeypatch.setattr(settings_store, "SETTINGS_PATH", path)
    settings_store.save_settings({"llm_model": "local-model"})
    state = {}

    settings_store.initialize_session_state(state)

    assert state["llm_model"] == "local-model"
    assert (
        state["embedding_model"] == settings_store.DEFAULT_SETTINGS["embedding_model"]
    )
    assert state["_settings_initialized"] is True
