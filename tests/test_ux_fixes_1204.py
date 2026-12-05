"""UX 修正（ローカル台本作成の案内・尺欄・モデル一覧）のテスト。"""

from __future__ import annotations

import pytest
from conftest import FakeProviders
from fastapi.testclient import TestClient
from test_setup_checks import make_ctx

from doc2video import app as app_module
from doc2video import paths
from doc2video import setup_checks as sc
from doc2video.ai import local_llm
from doc2video.config import Settings
from doc2video.errors import AIError


def _missing_llama(monkeypatch):
    import builtins

    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "llama_cpp":
            raise ImportError("no llama")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)


class TestInstallHelp:
    def test_dev_message_has_command(self, monkeypatch):
        monkeypatch.setattr(paths, "is_frozen", lambda: False)
        _missing_llama(monkeypatch)
        with pytest.raises(AIError) as e:
            local_llm._import_llama()
        assert "pip install" in str(e.value)

    def test_frozen_message_has_no_command(self, monkeypatch):
        monkeypatch.setattr(paths, "is_frozen", lambda: True)
        _missing_llama(monkeypatch)
        with pytest.raises(AIError) as e:
            local_llm._import_llama()
        msg = str(e.value)
        assert "pip" not in msg and "入れ直す" in msg and "Google" in msg

    def test_available_does_not_import(self, monkeypatch):
        monkeypatch.setattr(local_llm.importlib.util, "find_spec", lambda n: None)
        assert local_llm.llama_cpp_available() is False
        monkeypatch.setattr(local_llm.importlib.util, "find_spec", lambda n: object())
        assert local_llm.llama_cpp_available() is True

    def test_available_survives_find_spec_error(self, monkeypatch):
        def boom(n):
            raise ValueError("bad")

        monkeypatch.setattr(local_llm.importlib.util, "find_spec", boom)
        assert local_llm.llama_cpp_available() is False


class TestHealth:
    @pytest.mark.parametrize("flag", [True, False])
    def test_health_reports_availability(self, tmp_path, monkeypatch, flag):
        monkeypatch.setattr(app_module, "llama_cpp_available", lambda: flag)
        app = app_module.create_app(
            settings=Settings(data_dir=tmp_path / "projects"), providers=FakeProviders(), run_sync=True
        )
        body = TestClient(app).get("/api/health").json()
        assert body["local_llm_available"] is flag
        assert body["local_llm_help"]


class TestSetupCheck:
    def test_ng_when_missing(self, tmp_path):
        ctx = make_ctx(tmp_path, script_backend="local", tts_backend="local")
        ctx.llama_available = lambda: False
        r = sc.run_checks(ctx, only="llama_cpp")[0]
        assert r["status"] == "ng" and r["required"] and r["fix"]

    def test_ok_when_present(self, tmp_path):
        ctx = make_ctx(tmp_path, script_backend="local", tts_backend="local")
        assert sc.run_checks(ctx, only="llama_cpp")[0]["status"] == "ok"

    def test_skip_when_not_local(self, tmp_path):
        ctx = make_ctx(tmp_path)
        assert sc.run_checks(ctx, only="llama_cpp")[0]["status"] == "skip"


class TestStaticMarkup:
    def _html(self, name):
        from pathlib import Path

        return (Path(app_module.__file__).parent / "static" / name).read_text(encoding="utf-8")

    @pytest.mark.parametrize("name", ["index.html", "setup.html"])
    def test_model_row_markup(self, name):
        html = self._html(name)
        assert '"model-row"' in html and ".model-row" in html and "white-space: nowrap" in html

    def test_minutes_column_fixed(self):
        html = self._html("index.html")
        assert 'class="minutes-col"' in html and "flex: 0 0 220px" in html and 'id="minutes-note"' in html
        assert 'id="local-llm-banner"' in html
