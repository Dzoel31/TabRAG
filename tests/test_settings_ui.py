from streamlit.testing.v1 import AppTest

from src.utils import settings_store


def test_settings_page_saves_and_resets_local_configuration(tmp_path, monkeypatch):
    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(settings_store, "SETTINGS_PATH", settings_path)

    app = AppTest.from_file("../src/pages/settings.py", default_timeout=15).run()
    assert not app.exception
    assert any(
        widget.label == "OpenAI-compatible Base URL" for widget in app.text_input
    )

    app.text_input[2].set_value("test-model").run()
    app.button[1].click().run()
    assert not app.exception
    assert settings_store.load_settings()["llm_model"] == "test-model"

    app.button[2].click().run()
    assert not app.exception
    assert not settings_path.exists()
