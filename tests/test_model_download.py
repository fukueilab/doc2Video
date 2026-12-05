"""GGUF 形式 AI モデルのダウンロード支援のテスト。"""

import hashlib
import io
import json
import threading
import urllib.error

import pytest

from doc2video.ai.local_llm import DEFAULT_MODEL_FILE, LIGHT_MODEL_FILE, resolve_model
from doc2video.errors import ConflictError, InputError
from doc2video.model_download import (
    DISK_MARGIN_BYTES,
    MODEL_CATALOG,
    ModelDownloader,
    fetch_model_info,
    find_entry,
)

E4B = find_entry("e4b")
E2B = find_entry("e2b")
BODY = b"GGUF" + bytes(range(256)) * 40


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def make_opener(body: bytes = BODY, sha: str | None = None, size: int | None = None, calls: list | None = None):
    """Hugging Face の代わり。api/models/... は情報の JSON、resolve/... はファイルの中身を返す。"""

    def opener(url: str):
        if calls is not None:
            calls.append(url)
        if "/api/models/" in url:
            entry = E4B if "E4B" in url else E2B
            data = [
                {"path": "README.md", "size": 10},
                {
                    "path": entry.filename,
                    "size": 134,
                    "lfs": {"oid": sha or hashlib.sha256(body).hexdigest(), "size": size or len(body)},
                },
            ]
            return FakeResponse(json.dumps(data).encode())
        assert "/resolve/main/" in url
        return FakeResponse(body)

    return opener


def downloader(tmp_path, **kw):
    kw.setdefault("free_bytes", lambda path: 10**12)
    return ModelDownloader(sync=True, **kw)


class TestCatalog:
    def test_two_models_e4b_first(self):
        assert [e.key for e in MODEL_CATALOG] == ["e4b", "e2b"]
        assert E4B.filename == DEFAULT_MODEL_FILE
        assert E2B.filename == LIGHT_MODEL_FILE

    def test_urls_are_huggingface_https(self):
        for e in MODEL_CATALOG:
            assert e.url.startswith("https://huggingface.co/unsloth/")
            assert e.url.endswith(f"/resolve/main/{e.filename}")

    def test_unknown_key(self):
        with pytest.raises(InputError):
            find_entry("other")


class TestFetchInfo:
    def test_reads_size_and_sha(self):
        info = fetch_model_info(E4B, make_opener())
        assert info.size == len(BODY)
        assert info.sha256 == hashlib.sha256(BODY).hexdigest()

    def test_missing_file(self):
        def opener(url):
            return FakeResponse(b"[]")

        with pytest.raises(RuntimeError, match="見つかりません"):
            fetch_model_info(E4B, opener)

    def test_rejects_non_huggingface_url(self):
        from doc2video.model_download import _urlopen

        with pytest.raises(InputError):
            _urlopen("https://example.com/x.gguf")
        with pytest.raises(InputError):
            _urlopen("http://huggingface.co/x.gguf")


class TestDownload:
    def test_success_places_verified_file(self, tmp_path):
        d = downloader(tmp_path, opener=make_opener())
        state = d.start(E4B, tmp_path / "models")
        assert state["state"] == "done", state
        dest = tmp_path / "models" / E4B.filename
        assert dest.read_bytes() == BODY
        assert not (tmp_path / "models" / f"{E4B.filename}.part").exists()
        assert d.snapshot()["done_bytes"] == len(BODY) == d.snapshot()["total_bytes"]
        assert d.snapshot()["path"] == str(dest)

    def test_hash_mismatch_fails_and_leaves_nothing(self, tmp_path):
        d = downloader(tmp_path, opener=make_opener(sha="0" * 64))
        state = d.start(E4B, tmp_path / "models")
        assert state["state"] == "failed"
        assert "SHA-256" in state["message"]
        assert list((tmp_path / "models").iterdir()) == []

    def test_size_mismatch_fails(self, tmp_path):
        d = downloader(tmp_path, opener=make_opener(size=len(BODY) + 5))
        state = d.start(E4B, tmp_path / "models")
        assert state["state"] == "failed"
        assert "大きさ" in state["message"]
        assert list((tmp_path / "models").iterdir()) == []

    def test_existing_same_size_file_is_not_downloaded(self, tmp_path):
        models = tmp_path / "models"
        models.mkdir()
        (models / E4B.filename).write_bytes(BODY)
        calls: list = []
        d = downloader(tmp_path, opener=make_opener(calls=calls))
        state = d.start(E4B, models)
        assert state["state"] == "done"
        assert "すでに" in state["message"]
        assert not any("/resolve/" in u for u in calls)

    def test_not_enough_disk(self, tmp_path):
        d = downloader(tmp_path, opener=make_opener(), free_bytes=lambda p: len(BODY) + DISK_MARGIN_BYTES - 1)
        state = d.start(E4B, tmp_path / "models")
        assert state["state"] == "failed"
        assert "空き容量" in state["message"]
        assert not (tmp_path / "models" / f"{E4B.filename}.part").exists()

    def test_network_error_is_reported(self, tmp_path):
        def opener(url):
            raise urllib.error.URLError("名前解決に失敗")

        state = downloader(tmp_path, opener=opener).start(E4B, tmp_path / "models")
        assert state["state"] == "failed"
        assert "接続できませんでした" in state["message"]

    def test_http_error_is_reported(self, tmp_path):
        def opener(url):
            raise urllib.error.HTTPError(url, 503, "unavailable", {}, None)

        state = downloader(tmp_path, opener=opener).start(E4B, tmp_path / "models")
        assert state["state"] == "failed"
        assert "503" in state["message"]

    def test_cancel_removes_part_file(self, tmp_path):
        models = tmp_path / "models"
        big = b"x" * (3 * 1024 * 1024)
        started, release = threading.Event(), threading.Event()
        base = make_opener(body=big)

        def opener(url):
            res = base(url)
            if "/resolve/" not in url:
                return res
            original = res.read
            count = {"n": 0}

            def slow_read(n=-1):
                count["n"] += 1
                if count["n"] == 2:  # 1 つ目のかたまりを書いた後で止める
                    started.set()
                    assert release.wait(10)
                return original(n)

            res.read = slow_read
            return res

        d = ModelDownloader(opener=opener, free_bytes=lambda p: 10**12)
        d.start(E4B, models)
        assert started.wait(10)
        assert d.snapshot()["state"] == "downloading"
        assert d.snapshot()["done_bytes"] > 0
        d.cancel()
        release.set()
        for _ in range(100):
            if not d.running():
                break
            threading.Event().wait(0.05)
        assert d.snapshot()["state"] == "cancelled"
        assert list(models.iterdir()) == []

    def test_more_data_than_published_stops_early(self, tmp_path):
        d = downloader(tmp_path, opener=make_opener(body=BODY + b"extra", size=len(BODY)))
        state = d.start(E4B, tmp_path / "models")
        assert state["state"] == "failed"
        assert "大きく" in state["message"]
        assert list((tmp_path / "models").iterdir()) == []

    def test_stale_part_of_other_model_is_removed(self, tmp_path):
        models = tmp_path / "models"
        models.mkdir()
        (models / f"{E4B.filename}.part").write_bytes(b"old")
        d = downloader(tmp_path, opener=make_opener())
        assert d.start(E2B, models)["state"] == "done"
        assert sorted(p.name for p in models.iterdir()) == [E2B.filename]

    def test_finished_state_is_published_after_part_is_removed(self, tmp_path):
        models = tmp_path / "models"
        seen: list[list[str]] = []
        d = ModelDownloader(opener=make_opener(sha="2" * 64), free_bytes=lambda p: 10**12, sync=True)
        original = d._set

        def spy(**values):
            if values.get("state") in ("failed", "cancelled", "done"):
                seen.append([p.name for p in models.iterdir()])
            original(**values)

        d._set = spy
        d.start(E4B, models)
        assert seen == [[]]

    def test_cancel_during_preparing_is_honoured(self, tmp_path):
        d = ModelDownloader(free_bytes=lambda p: 10**12, sync=True)
        base = make_opener()

        def opener(url):
            d._cancel.set()  # 問い合わせの最中に中止を頼まれた
            return base(url)

        d._opener = opener
        state = d.start(E4B, tmp_path / "models")
        assert state["state"] == "cancelled"
        assert not (tmp_path / "models").exists() or list((tmp_path / "models").iterdir()) == []

    def test_second_start_while_running_conflicts(self, tmp_path):
        started, release = threading.Event(), threading.Event()
        base = make_opener()

        def opener(url):
            if "/api/models/" in url:
                started.set()
                assert release.wait(10)
            return base(url)

        d = ModelDownloader(opener=opener, free_bytes=lambda p: 10**12)
        d.start(E4B, tmp_path / "models")
        assert started.wait(10)
        with pytest.raises(ConflictError):
            d.start(E2B, tmp_path / "models")
        release.set()
        for _ in range(100):
            if not d.running():
                break
            threading.Event().wait(0.05)
        assert d.snapshot()["state"] == "done"

    def test_can_start_again_after_failure(self, tmp_path):
        d = downloader(tmp_path, opener=make_opener(sha="1" * 64))
        assert d.start(E4B, tmp_path / "models")["state"] == "failed"
        d._opener = make_opener()
        assert d.start(E4B, tmp_path / "models")["state"] == "done"


class TestResolveModel:
    def _touch(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"GGUF")

    def test_prefers_e4b_then_e2b_then_first(self, tmp_path):
        self._touch(tmp_path / "aaa.gguf")
        assert resolve_model([tmp_path], "").name == "aaa.gguf"
        self._touch(tmp_path / LIGHT_MODEL_FILE)
        assert resolve_model([tmp_path], "").name == LIGHT_MODEL_FILE
        self._touch(tmp_path / DEFAULT_MODEL_FILE)
        assert resolve_model([tmp_path], "").name == DEFAULT_MODEL_FILE
        assert resolve_model([tmp_path], str(tmp_path / "aaa.gguf")).name == "aaa.gguf"


# ---- API ----

from conftest import FakeClient  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from doc2video import winapi  # noqa: E402
from doc2video.app import create_app  # noqa: E402
from doc2video.config import Settings  # noqa: E402
from doc2video.settings_store import RESETTABLE_KEYS, AppSettings, public_settings  # noqa: E402

JSON = {"Content-Type": "application/json"}


@pytest.fixture
def api(tmp_path, monkeypatch):
    models = tmp_path / "models"
    dl = ModelDownloader(opener=make_opener(), free_bytes=lambda p: 10**12, sync=True)
    settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data")
    client = TestClient(
        create_app(settings=settings, client_factory=lambda: FakeClient(), run_sync=True, model_downloader=dl)
    )
    r = client.put("/api/settings", json={"local_model_dirs": [str(models)]})
    assert r.status_code == 200, r.text
    monkeypatch.setattr(winapi, "available_memory_bytes", lambda: 32 * 1024**3)
    return client, models, monkeypatch


class TestModelDownloadApi:
    def test_list_recommends_e4b_with_enough_memory(self, api):
        client, models, _ = api
        body = client.get("/api/ai/model-downloads").json()
        assert body["recommended"] == "e4b"
        assert [m["key"] for m in body["models"]] == ["e4b", "e2b"]
        assert body["models"][0]["recommended"] is True and body["models"][1]["recommended"] is False
        assert body["dest_dir"] == str(models.resolve())
        assert body["status"]["state"] == "idle"
        assert body["memory_note"] is None
        assert all(m["present"] is False for m in body["models"])

    def test_list_recommends_e2b_with_low_memory(self, api):
        client, _, monkeypatch = api
        monkeypatch.setattr(winapi, "available_memory_bytes", lambda: 3 * 1024**3)
        body = client.get("/api/ai/model-downloads").json()
        assert body["recommended"] == "e2b"
        assert body["memory_note"]

    def test_unknown_memory_recommends_e4b(self, api):
        client, _, monkeypatch = api
        monkeypatch.setattr(winapi, "available_memory_bytes", lambda: None)
        assert client.get("/api/ai/model-downloads").json()["recommended"] == "e4b"

    def test_start_downloads_and_lists_present(self, api):
        client, models, _ = api
        r = client.post("/api/ai/model-downloads", json={"key": "e2b"})
        assert r.status_code == 200, r.text
        assert r.json()["state"] == "done"
        assert (models / E2B.filename).read_bytes() == BODY
        assert client.get("/api/ai/model-downloads/status").json()["state"] == "done"
        listed = client.get("/api/ai/model-downloads").json()["models"]
        assert [m["present"] for m in listed] == [False, True]
        # ダウンロードしたモデルは、モデルの一覧にも出て、E4B が無ければ E2B が選ばれる
        local = client.get("/api/ai/local-models").json()
        assert local["selected"] == str((models / E2B.filename).resolve())

    def test_unknown_key_is_400(self, api):
        client, _, _ = api
        assert client.post("/api/ai/model-downloads", json={"key": "nope"}).status_code == 400

    def test_requires_json(self, api):
        client, _, _ = api
        assert client.post("/api/ai/model-downloads", content=b"key=e4b").status_code in (415, 422)
        assert client.post("/api/ai/model-downloads/cancel", content=b"x").status_code == 415

    def test_failure_is_reported(self, api, tmp_path):
        client, models, _ = api
        dl = ModelDownloader(opener=make_opener(sha="0" * 64), free_bytes=lambda p: 10**12, sync=True)
        settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data2")
        c2 = TestClient(create_app(settings=settings, client_factory=lambda: FakeClient(), run_sync=True, model_downloader=dl))
        c2.put("/api/settings", json={"local_model_dirs": [str(models)]})
        r = c2.post("/api/ai/model-downloads", json={"key": "e4b"})
        assert r.json()["state"] == "failed"
        assert not any(models.glob("*.gguf*"))

    def test_cancel_when_idle_is_harmless(self, api):
        client, _, _ = api
        r = client.post("/api/ai/model-downloads/cancel", headers=JSON, content=b"{}")
        assert r.status_code == 200
        assert r.json()["state"] == "idle"

    def test_empty_model_dirs_uses_default_and_registers_it(self, tmp_path, monkeypatch):
        default = tmp_path / "default-models"
        monkeypatch.setattr("doc2video.app.paths.models_dir", lambda *a, **k: default)
        dl = ModelDownloader(opener=make_opener(), free_bytes=lambda p: 10**12, sync=True)
        settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data")
        client = TestClient(create_app(settings=settings, client_factory=lambda: FakeClient(), run_sync=True, model_downloader=dl))
        client.put("/api/settings", json={"local_model_dirs": []})
        assert client.get("/api/ai/model-downloads").json()["dest_dir"] == str(default)
        assert client.post("/api/ai/model-downloads", json={"key": "e4b"}).json()["state"] == "done"
        assert (default / E4B.filename).is_file()
        assert client.get("/api/settings").json()["local_model_dirs"] == [str(default)]


class TestSettingsDefaults:
    def test_defaults_match_app_defaults_and_hide_secrets(self):
        d = public_settings(AppSettings(aistudio_api_key="secret", gcp_project="proj", ffmpeg_dir="C:/x"))["defaults"]
        assert set(d) == set(RESETTABLE_KEYS)
        base = AppSettings()
        for key in RESETTABLE_KEYS:
            assert d[key] == getattr(base, key)
        for secret in ("aistudio_api_key", "gcp_project", "ffmpeg_dir", "voicevox_exe", "local_model_file", "projects_dir"):
            assert secret not in d

    def test_defaults_served_by_api(self, api):
        client, _, _ = api
        client.put("/api/settings", json={"subtitle_font_size": 80, "bgm_volume": 40})
        st = client.get("/api/settings").json()
        assert st["subtitle_font_size"] == 80
        assert st["defaults"]["subtitle_font_size"] == AppSettings().subtitle_font_size
        assert st["defaults"]["bgm_volume"] == AppSettings().bgm_volume
