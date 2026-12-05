"""セットアップウィザードの API（/api/setup/*・/setup）のテスト。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import FakeProviders
from fastapi.testclient import TestClient

from doc2video import setup_checks as sc
from doc2video import tools
from doc2video.app import create_app
from doc2video.config import Settings


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "tool_version", lambda exe: "ffmpeg version test")
    settings = Settings(data_dir=tmp_path / "projects")
    app = create_app(settings=settings, providers=FakeProviders(), run_sync=True)
    store = app.state.settings_store

    def factory() -> sc.SetupContext:
        return sc.SetupContext(
            settings=store.load(),
            data_root=tmp_path,
            env={"APPDATA": str(tmp_path / "appdata"), "LOCALAPPDATA": str(tmp_path / "la")},
            which=lambda name: None,
            total_memory=lambda: 16 * 1024**3,
            available_memory=lambda: 64 * 1024**3,
            google_test=lambda backend: None,
            voicevox_alive=lambda: False,
            voicevox_test=lambda: 2,
            llm_load_test=lambda: "m.gguf",
        )

    app.state.setup_context_factory = factory
    with TestClient(app) as client:
        yield client, app, tmp_path
    tools.configure("")


def test_setup_page(api):
    client, _, _ = api
    r = client.get("/setup")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "セットアップ" in r.text


def test_health_identifies_app(api):
    client, _, _ = api
    assert client.get("/api/health").json()["app"] == "doc2Video"


def test_status_initial(api):
    client, _, _ = api
    body = client.get("/api/setup/status").json()
    assert body["setup_completed"] is False
    assert body["setup_completed_at"] is None
    assert body["frozen"] is False
    assert "version" in body and "data_dir" in body


def test_status_frozen(api, monkeypatch):
    import sys

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    client, _, _ = api
    assert client.get("/api/setup/status").json()["frozen"] is True


def test_checks_list_and_only(api):
    client, _, _ = api
    body = client.get("/api/setup/checks").json()
    ids = [c["id"] for c in body["checks"]]
    assert "ffmpeg" in ids and "vertex" in ids
    assert isinstance(body["can_complete"], bool)
    only = client.get("/api/setup/checks", params={"only": "font"}).json()
    assert [c["id"] for c in only["checks"]] == ["font"]
    assert client.get("/api/setup/checks", params={"only": "nope"}).status_code == 400


def test_save_paths(api):
    client, app, tmp_path = api
    ff = tmp_path / "ffbin"
    _touch(ff / "ffmpeg.exe")
    _touch(ff / "ffprobe.exe")
    models = tmp_path / "models"
    models.mkdir()
    exe = _touch(tmp_path / "voicevox" / "run.exe")
    r = client.put(
        "/api/setup/paths",
        json={"ffmpeg_dir": str(ff), "local_model_dirs": [str(models)], "voicevox_exe": str(exe)},
    )
    assert r.status_code == 200, r.text
    saved = app.state.settings_store.load()
    assert Path(saved.ffmpeg_dir) == ff.resolve()
    assert saved.local_model_dirs == [str(models)]
    assert Path(saved.voicevox_exe) == exe
    # 保存した ffmpeg のフォルダーがすぐ検索に使われる
    assert Path(tools.find_tool("ffmpeg", env={}, which=lambda n: None)) == ff.resolve() / "ffmpeg.exe"
    # 再チェックで ffmpeg が OK になる
    [check] = client.get("/api/setup/checks", params={"only": "ffmpeg"}).json()["checks"]
    assert check["status"] == "ok"


@pytest.mark.parametrize(
    "payload",
    [
        {"ffmpeg_dir": "Z:/no/such/folder"},
        {"local_model_dirs": ["Z:/no/such/models"]},
        {"voicevox_exe": "Z:/no/such/run.exe"},
        {"unknown": "x"},
    ],
)
def test_save_paths_invalid(api, payload):
    client, _, _ = api
    r = client.put("/api/setup/paths", json=payload)
    assert r.status_code == 400
    assert r.json()["detail"]


def test_save_paths_not_exe(api):
    client, _, tmp_path = api
    txt = _touch(tmp_path / "run.txt")
    assert client.put("/api/setup/paths", json={"voicevox_exe": str(txt)}).status_code == 400


def test_save_paths_ffprobe_missing(api):
    client, _, tmp_path = api
    _touch(tmp_path / "half" / "ffmpeg.exe")
    r = client.put("/api/setup/paths", json={"ffmpeg_dir": str(tmp_path / "half")})
    assert r.status_code == 400
    assert "ffprobe" in r.json()["detail"]


def test_complete(api):
    client, _, tmp_path = api
    body = client.post("/api/setup/complete").json()
    assert body["setup_completed"] is True
    assert body["setup_completed_at"]
    data = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    assert data["setup_completed"] is True
    assert client.get("/api/setup/status").json()["setup_completed"] is True


def test_settings_put_cannot_set_completed(api):
    client, _, _ = api
    assert client.put("/api/settings", json={"setup_completed": True}).status_code == 400
    assert client.get("/api/setup/status").json()["setup_completed"] is False


def test_settings_put_ffmpeg_dir_is_validated(api):
    client, _, tmp_path = api
    assert client.put("/api/settings", json={"ffmpeg_dir": str(tmp_path / "nope")}).status_code == 400


class TestDesktopShowApi:
    """二重起動のとき、2つ目の起動が先のウィンドウを前面に出すための API。"""

    def _client(self, tmp_path, host="127.0.0.1"):
        app = create_app(settings=Settings(data_dir=tmp_path / "projects"), providers=FakeProviders(), run_sync=True)
        return app, TestClient(app, client=(host, 50000))

    def test_without_window_not_shown(self, tmp_path):
        _, client = self._client(tmp_path)
        res = client.post("/api/_desktop/show", json={})
        assert res.status_code == 200 and res.json() == {"shown": False}

    def test_with_window_calls_callback(self, tmp_path):
        app, client = self._client(tmp_path)
        calls = []
        app.state.desktop_show = lambda: calls.append(1) or True
        assert client.post("/api/_desktop/show", json={}).json() == {"shown": True}
        assert calls == [1]

    def test_callback_error_is_not_shown(self, tmp_path):
        app, client = self._client(tmp_path)

        def boom():
            raise RuntimeError("x")

        app.state.desktop_show = boom
        assert client.post("/api/_desktop/show", json={}).json() == {"shown": False}

    def test_other_host_forbidden(self, tmp_path):
        _, client = self._client(tmp_path, host="192.168.0.5")
        assert client.post("/api/_desktop/show", json={}).status_code == 403

    def test_requires_json(self, tmp_path):
        _, client = self._client(tmp_path)
        assert client.post("/api/_desktop/show", content=b"x", headers={"content-type": "text/plain"}).status_code == 415
