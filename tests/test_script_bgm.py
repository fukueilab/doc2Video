"""原稿確認画面での BGM の変更（動画ごとの BGM・入れる／入れない）と検索バーの固定の回帰テスト。"""

from pathlib import Path

import pytest
from conftest import FakeClient
from fastapi.testclient import TestClient
from test_settings_bgm_cover import _create, _handler, make_tone

from doc2video.app import create_app
from doc2video.config import Settings
from doc2video.pipeline import bgm_path_for


@pytest.fixture
def api(tmp_path):
    fake = FakeClient(_handler, tts_seconds=0.4)
    settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data" / "projects")
    client = TestClient(create_app(settings=settings, client_factory=lambda: fake, run_sync=True))
    return client, fake


def _scenes_payload(client, pid, **extra):
    p = client.get(f"/api/projects/{pid}").json()
    payload = {"scenes": [{"index": s["index"], "narration": s["narration"]} for s in p["scenes"]]}
    payload.update(extra)
    return payload


def _upload(client, pid, path: Path, name: str | None = None, mime="audio/wav"):
    return client.post(
        f"/api/projects/{pid}/bgm", files={"file": (name or path.name, path.read_bytes(), mime)}
    )


def _register_default(client, tmp_path):
    tone = make_tone(tmp_path / "default.wav", 1.0)
    r = client.post("/api/settings/bgm", files={"file": ("default.wav", tone.read_bytes(), "audio/wav")})
    assert r.status_code == 200


def test_upload_sets_project_bgm_and_preview(api, tmp_path):
    client, _ = api
    pid = _create(client).json()["id"]
    tone = make_tone(tmp_path / "a.wav", 1.0)
    r = _upload(client, pid, tone)
    assert r.status_code == 200, r.text
    assert r.json()["input"]["bgm_file"] == "bgm.wav"
    assert (client.app.state.store.dir(pid) / "bgm.wav").is_file()
    assert client.get(f"/api/projects/{pid}/bgm").status_code == 200


def test_upload_replaces_file_with_other_suffix(api, tmp_path):
    client, _ = api
    pid = _create(client).json()["id"]
    _upload(client, pid, make_tone(tmp_path / "a.wav", 1.0))
    mp3 = make_tone(tmp_path / "b.mp3", 1.0, 880)
    r = _upload(client, pid, mp3, mime="audio/mpeg")
    assert r.status_code == 200, r.text
    pdir = client.app.state.store.dir(pid)
    assert r.json()["input"]["bgm_file"] == "bgm.mp3"
    assert (pdir / "bgm.mp3").is_file() and not (pdir / "bgm.wav").exists()


def test_delete_returns_to_settings_bgm(api, tmp_path):
    client, _ = api
    pid = _create(client).json()["id"]
    _upload(client, pid, make_tone(tmp_path / "a.wav", 1.0))
    r = client.delete(f"/api/projects/{pid}/bgm")
    assert r.status_code == 200
    assert r.json()["input"]["bgm_file"] is None
    assert not (client.app.state.store.dir(pid) / "bgm.wav").exists()
    assert client.get(f"/api/projects/{pid}/bgm").status_code == 404
    # 何も無いときの削除も失敗しない
    assert client.delete(f"/api/projects/{pid}/bgm").status_code == 200


def test_invalid_uploads_keep_existing(api, tmp_path):
    client, _ = api
    pid = _create(client).json()["id"]
    _upload(client, pid, make_tone(tmp_path / "a.wav", 1.0))
    before = (client.app.state.store.dir(pid) / "bgm.wav").read_bytes()
    bad = [
        ("broken.mp3", b"not audio"),  # 音声として読めない
        ("x.txt", b"hello"),  # 拡張子違い
        ("empty.wav", b""),  # 空
    ]
    for name, data in bad:
        r = client.post(f"/api/projects/{pid}/bgm", files={"file": (name, data, "audio/mpeg")})
        assert r.status_code == 400, name
    assert (client.app.state.store.dir(pid) / "bgm.wav").read_bytes() == before
    assert client.get(f"/api/projects/{pid}").json()["input"]["bgm_file"] == "bgm.wav"


def test_too_large_upload_400(api, monkeypatch):
    client, _ = api
    import doc2video.app as app_module

    monkeypatch.setattr(app_module, "MAX_AUDIO_BYTES", 100)
    pid = _create(client).json()["id"]
    r = client.post(f"/api/projects/{pid}/bgm", files={"file": ("big.wav", b"0" * 101, "audio/wav")})
    assert r.status_code == 400
    assert "30MB" in r.json()["detail"]


def test_save_bgm_flag_on_and_off(api, tmp_path):
    client, _ = api
    _register_default(client, tmp_path)
    pid = _create(client).json()["id"]
    r = client.put(f"/api/projects/{pid}/scenes", json=_scenes_payload(client, pid, bgm=True))
    assert r.status_code == 200, r.text
    assert r.json()["input"]["bgm"] is True
    r = client.put(f"/api/projects/{pid}/scenes", json=_scenes_payload(client, pid, bgm=False))
    assert r.json()["input"]["bgm"] is False
    # bgm を送らない（古い画面）ときは今の値を保つ
    client.put(f"/api/projects/{pid}/scenes", json=_scenes_payload(client, pid, bgm=True))
    r = client.put(f"/api/projects/{pid}/scenes", json=_scenes_payload(client, pid))
    assert r.json()["input"]["bgm"] is True


def test_save_bgm_on_without_any_file_400(api, monkeypatch):
    monkeypatch.setattr("doc2video.settings_store.default_bgm_path", lambda: None)  # 標準の BGM も無い場合
    client, _ = api
    pid = _create(client).json()["id"]
    r = client.put(f"/api/projects/{pid}/scenes", json=_scenes_payload(client, pid, bgm=True))
    assert r.status_code == 400
    assert "BGM が登録されていません" in r.json()["detail"]
    assert client.get(f"/api/projects/{pid}").json()["input"]["bgm"] is False


def test_save_bgm_on_with_project_file_only(api, tmp_path):
    client, _ = api
    pid = _create(client).json()["id"]
    _upload(client, pid, make_tone(tmp_path / "a.wav", 1.0))
    r = client.put(f"/api/projects/{pid}/scenes", json=_scenes_payload(client, pid, bgm=True))
    assert r.status_code == 200, r.text


def test_changing_bgm_keeps_finished_video(api, tmp_path):
    client, _ = api
    _register_default(client, tmp_path)
    pid = _create(client).json()["id"]
    assert client.post(f"/api/projects/{pid}/render").status_code == 200
    done = client.get(f"/api/projects/{pid}").json()
    assert done["status"] == "done" and done["output_file"]
    _upload(client, pid, make_tone(tmp_path / "a.wav", 1.0))
    r = client.put(f"/api/projects/{pid}/scenes", json=_scenes_payload(client, pid, bgm=True))
    assert r.status_code == 200
    after = client.get(f"/api/projects/{pid}").json()
    assert after["status"] == "done" and after["output_file"] == done["output_file"]
    assert after["input"]["bgm"] is True


def test_bgm_path_for_follows_flag_and_file(api, tmp_path):
    client, _ = api
    _register_default(client, tmp_path)
    store = client.app.state.store
    settings = client.app.state.settings
    pid = _create(client).json()["id"]
    project = store.load(pid)
    assert bgm_path_for(store, project, settings) is None  # 入れない
    client.put(f"/api/projects/{pid}/scenes", json=_scenes_payload(client, pid, bgm=True))
    project = store.load(pid)
    default_path = bgm_path_for(store, project, settings)
    assert default_path is not None and "assets" in default_path.parts  # 設定の BGM
    _upload(client, pid, make_tone(tmp_path / "a.wav", 1.0))
    project = store.load(pid)
    assert bgm_path_for(store, project, settings) == store.dir(pid) / "bgm.wav"  # この動画だけ
    client.delete(f"/api/projects/{pid}/bgm")
    assert bgm_path_for(store, store.load(pid), settings) == default_path  # 設定に戻る
    client.put(f"/api/projects/{pid}/scenes", json=_scenes_payload(client, pid, bgm=False))
    assert bgm_path_for(store, store.load(pid), settings) is None


def test_create_rejects_bad_extension_and_oversize(api, tmp_path, monkeypatch):
    client, _ = api
    r = _create(client, bgm="true", files={"bgm_file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 400
    import doc2video.app as app_module

    monkeypatch.setattr(app_module, "MAX_AUDIO_BYTES", 100)
    r = _create(client, bgm="true", files={"bgm_file": ("big.wav", b"0" * 101, "audio/wav")})
    assert r.status_code == 400 and "30MB" in r.json()["detail"]


def test_html_has_bgm_panel_and_sticky_find_bar():
    html = (Path(__file__).parent.parent / "doc2video" / "static" / "index.html").read_text(encoding="utf-8")
    for needle in ("script-bgm-check", "script-bgm-file", "script-bgm-reset", "script-bgm-player"):
        assert f'id="{needle}"' in html
    assert "position: sticky" in html and "--find-bar-h" in html and "ResizeObserver" in html


def test_save_keeps_rejecting_when_bgm_on_but_no_source(api, monkeypatch, tmp_path):
    monkeypatch.setattr("doc2video.settings_store.default_bgm_path", lambda: None)  # 標準の BGM も無い場合
    """動画のファイルだけで「入れる」にして保存→設定に戻す→再保存、をすり抜けさせない。"""
    client, _ = api
    pid = _create(client).json()["id"]
    _upload(client, pid, make_tone(tmp_path / "a.wav", 1.0))
    assert (
        client.put(f"/api/projects/{pid}/scenes", json=_scenes_payload(client, pid, bgm=True)).status_code
        == 200
    )
    client.delete(f"/api/projects/{pid}/bgm")
    # bgm を送らなくても、今が「入れる」で使える BGM が無ければ断る
    assert client.put(f"/api/projects/{pid}/scenes", json=_scenes_payload(client, pid)).status_code == 400
    # 「入れない」にすれば保存できる
    assert (
        client.put(f"/api/projects/{pid}/scenes", json=_scenes_payload(client, pid, bgm=False)).status_code
        == 200
    )


def test_bgm_changes_rejected_while_running(api, tmp_path):
    client, _ = api
    pid = _create(client).json()["id"]
    store = client.app.state.store
    project = store.load(pid)
    project.status = "rendering"
    store.save(project)
    tone = make_tone(tmp_path / "a.wav", 1.0)
    assert _upload(client, pid, tone).status_code == 409
    assert client.delete(f"/api/projects/{pid}/bgm").status_code == 409
    assert client.put(f"/api/projects/{pid}/scenes", json=_scenes_payload(client, pid)).status_code == 409


def test_old_file_removal_failure_does_not_break_replace(api, tmp_path, monkeypatch):
    client, _ = api
    pid = _create(client).json()["id"]
    _upload(client, pid, make_tone(tmp_path / "a.wav", 1.0))
    real_unlink = Path.unlink

    def locked(self, *a, **k):
        if self.name == "bgm.wav":
            raise PermissionError("in use")
        return real_unlink(self, *a, **k)

    monkeypatch.setattr(Path, "unlink", locked)
    r = _upload(client, pid, make_tone(tmp_path / "b.mp3", 1.0), mime="audio/mpeg")
    assert r.status_code == 200
    assert r.json()["input"]["bgm_file"] == "bgm.mp3"
    assert client.delete(f"/api/projects/{pid}/bgm").status_code == 200
