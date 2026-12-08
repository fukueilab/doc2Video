"""標準 BGM（assets/bgm/Fukuei_BGM01.mp3）の同梱と、登録がないときの代わりとしての利用。"""

from pathlib import Path

import pytest
from conftest import FakeClient
from fastapi.testclient import TestClient
from test_settings_bgm_cover import _create, _handler, make_tone

from doc2video import paths, settings_store
from doc2video.app import create_app
from doc2video.config import Settings
from doc2video.errors import AIError
from doc2video.media import probe_audio
from doc2video.pipeline import bgm_path_for
from doc2video.settings_store import AppSettings, SettingsStore, public_settings

ROOT = Path(__file__).resolve().parents[1]
BUNDLED = ROOT / "assets" / "bgm" / "Fukuei_BGM01.mp3"


@pytest.fixture
def api(tmp_path):
    fake = FakeClient(_handler, tts_seconds=0.4)
    settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data" / "projects")
    return TestClient(create_app(settings=settings, client_factory=lambda: fake, run_sync=True))


def test_bundled_file_exists_and_is_audio():
    assert BUNDLED.is_file()
    assert probe_audio(BUNDLED) > 60


def test_bundled_assets_dir_dev_and_frozen(monkeypatch):
    assert paths.bundled_assets_dir() == ROOT / "assets"
    monkeypatch.setattr("sys._MEIPASS", str(ROOT / "x"), raising=False)
    assert paths.bundled_assets_dir() == ROOT / "x" / "assets"


def test_default_and_effective_bgm_path(tmp_path):
    assert settings_store.default_bgm_path() == BUNDLED
    store = SettingsStore(tmp_path)
    assert settings_store.effective_bgm_path(store, AppSettings()) == BUNDLED
    registered = tmp_path / "assets" / "bgm_a.wav"
    registered.parent.mkdir(parents=True)
    make_tone(registered, 1.0)
    s = AppSettings(bgm_file="assets/bgm_a.wav")
    assert settings_store.effective_bgm_path(store, s) == registered.resolve()


def test_bgm_file_stays_empty_and_not_in_public_flags(tmp_path):
    s = AppSettings()
    assert s.bgm_file is None
    assert public_settings(s)["bgm_default"] is True


def test_pipeline_falls_back_to_default(api, tmp_path):
    client = api
    pid = _create(client).json()["id"]
    store = client.app.state.store
    project = store.load(pid)
    project.input.bgm = True
    project.input.bgm_file = None
    cfg = client.app.state.settings
    assert bgm_path_for(store, project, cfg) == BUNDLED


def test_pipeline_prefers_project_then_registered(api, tmp_path):
    client = api
    pid = _create(client).json()["id"]
    store = client.app.state.store
    cfg = client.app.state.settings
    tone = make_tone(tmp_path / "d.wav", 1.0)
    client.post("/api/settings/bgm", files={"file": ("d.wav", tone.read_bytes(), "audio/wav")})
    project = store.load(pid)
    project.input.bgm = True
    got = bgm_path_for(store, project, cfg)
    assert got != BUNDLED and got.suffix == ".wav"
    own = store.dir(pid) / "bgm.wav"
    own.write_bytes(tone.read_bytes())
    project.input.bgm_file = "bgm.wav"
    assert bgm_path_for(store, project, cfg) == own


def test_missing_default_raises_existing_error(api, monkeypatch):
    client = api
    pid = _create(client).json()["id"]
    monkeypatch.setattr(settings_store, "default_bgm_path", lambda: None)
    store = client.app.state.store
    project = store.load(pid)
    project.input.bgm = True
    with pytest.raises(AIError, match="BGM のファイルが見つかりません"):
        bgm_path_for(store, project, client.app.state.settings)


def test_settings_api_serves_default_and_delete_returns_to_default(api, tmp_path):
    client = api
    r = client.get("/api/settings/bgm")
    assert r.status_code == 200 and r.headers["content-type"].startswith("audio/")
    assert client.get("/api/settings").json()["bgm_file"] is None
    tone = make_tone(tmp_path / "d.wav", 1.0)
    client.post("/api/settings/bgm", files={"file": ("d.wav", tone.read_bytes(), "audio/wav")})
    assert client.get("/api/settings/bgm").headers["content-type"].startswith("audio/")
    assert client.delete("/api/settings/bgm").json()["bgm_file"] is None
    assert client.get("/api/settings/bgm").status_code == 200


def test_backup_does_not_include_default(api):
    client = api
    r = client.get("/api/settings/backup")
    assert r.status_code == 200
    assert b"Fukuei_BGM01" not in r.content


def test_spec_datas_includes_bgm():
    spec = (ROOT / "packaging" / "doc2video.spec").read_text(encoding="utf-8")
    assert "Fukuei_BGM01.mp3" in spec and '"assets/bgm"' in spec


def test_cc0_notice_in_public_docs():
    for rel in ("README.md", "README.ja.md", "LICENSE", "THIRD_PARTY_NOTICES.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "Fukuei_BGM01" in text and "CC0" in text, rel
