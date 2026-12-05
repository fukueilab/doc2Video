"""使い勝手の改善のテスト。

OS の呼び出し（ミューテックス・空きメモリ・ファイル選択ダイアログ・エクスプローラー）はすべて差し替える。
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import FakeClient
from fastapi.testclient import TestClient

from doc2video import desktop, winapi
from doc2video import setup_checks as sc
from doc2video.ai.local_llm import (
    CONTEXT_BYTES_PER_TOKEN,
    DEFAULT_N_CTX,
    memory_warning,
    required_memory_bytes,
)
from doc2video.ai.script import generate_cover, generate_scenes
from doc2video.app import create_app
from doc2video.config import Settings
from doc2video.formatting import format_elapsed, format_estimate
from doc2video.pipeline import estimate_duration_sec, length_warning
from doc2video.project import Project, ProjectInput, Scene, Timings, Voice
from doc2video.render.card import find_font, fit_cover_lines, normalize_cover_text
from doc2video.settings_store import AppSettings

GB = 1024**3


def _script_handler(prompt, n):
    if "表紙" in prompt:
        return {
            "title": "表紙の\nタイトル",
            "subtitle": "サブ\nタイトル",
            "intro": "この動画ではご紹介します。",
        }
    return [
        {"title": "はじめに", "bullets": ["目的"], "narration": "これは最初のシーンです。二文目があります。"},
        {"title": "まとめ", "bullets": ["結論"], "narration": "最後のシーンです。"},
    ]


@pytest.fixture
def env(tmp_path):
    fake = FakeClient(_script_handler, tts_seconds=0.4)
    settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data")
    app = create_app(settings=settings, client_factory=lambda: fake, run_sync=True)
    with TestClient(app) as client:
        yield client, fake, app


def _create(client, minutes="1", cover="false", text="AI についての資料本文です。" * 5):
    r = client.post(
        "/api/projects",
        data={
            "kind": "text",
            "text": text,
            "target_minutes": minutes,
            "voice": "Kore",
            "speed": "normal",
            "cover": cover,
        },
    )
    assert r.status_code == 200, r.text
    return r.json()["id"]


# ---- 1. 二重起動の防止・スプラッシュ ----


class FakeKernel32:
    def __init__(self, handle=123, last_error=0, raise_exc=False):
        self.handle, self.last_error, self.raise_exc = handle, last_error, raise_exc
        self.names: list[str] = []

    def CreateMutexW(self, attrs, owner, name):  # noqa: N802 - Win32 API の名前
        if self.raise_exc:
            raise OSError("fail")
        self.names.append(name)
        return self.handle

    def GetLastError(self):  # noqa: N802
        return self.last_error


class TestMutex:
    def test_first_instance_owns(self):
        k = FakeKernel32(handle=5, last_error=0)
        handle, first = winapi.acquire_mutex("Local\\test", kernel32=k)
        assert handle == 5 and first is True
        assert k.names == ["Local\\test"]

    def test_second_instance_detected(self):
        _, first = winapi.acquire_mutex(
            "x", kernel32=FakeKernel32(handle=6, last_error=winapi.ERROR_ALREADY_EXISTS)
        )
        assert first is False

    @pytest.mark.parametrize("k", [FakeKernel32(handle=0), FakeKernel32(raise_exc=True)])
    def test_unknown_lets_start(self, k):
        assert winapi.acquire_mutex("x", kernel32=k) == (None, True)

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows のミューテックス")
    def test_real_mutex_across_processes(self):
        # 実際の Windows のミューテックスで、別のプロセスからは「2つ目」と判定されること
        name = f"Local\\doc2Video.test.{uuid.uuid4().hex}"
        handle, first = winapi.acquire_mutex(name)
        assert handle and first is True
        code = f"from doc2video import winapi; print(winapi.acquire_mutex({name!r})[1])"
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
        assert out.strip() == "False"

    def test_mutex_name_constant(self):
        assert isinstance(desktop.MUTEX_NAME, str) and desktop.MUTEX_NAME
        assert desktop.WAIT_EXISTING_SEC == 60
        assert "起動に時間がかかっています" in desktop.STARTING_SLOW


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, sec):
        self.now += sec


class TestSecondary:
    def test_waits_until_ready(self):
        clock = FakeClock()
        answers = iter([None, None, 8003])
        port = desktop.wait_for_existing(lambda: next(answers), 60, sleep=clock.sleep, clock=clock)
        assert port == 8003
        assert clock.now > 0

    def test_timeout(self):
        clock = FakeClock()
        calls = []
        port = desktop.wait_for_existing(lambda: calls.append(1), 60, sleep=clock.sleep, clock=clock)
        assert port is None
        assert clock.now >= 60
        assert calls

    def test_run_secondary_opens_existing(self):
        clock = FakeClock()
        opened, notes = [], []
        code = desktop.run_secondary(
            lambda: 8001, opened.append, notes.append, sleep=clock.sleep, clock=clock
        )
        assert code == 0
        assert opened == ["http://127.0.0.1:8001/"]
        assert notes == []

    def test_run_secondary_slow(self):
        clock = FakeClock()
        opened, notes = [], []
        code = desktop.run_secondary(
            lambda: None, opened.append, notes.append, sleep=clock.sleep, clock=clock
        )
        assert code == 1
        assert opened == []
        assert notes == [desktop.STARTING_SLOW]


class TestSplash:
    def test_update_and_close(self):
        mod = SimpleNamespace(texts=[], closed=0)
        mod.update_text = mod.texts.append
        mod.close = lambda: setattr(mod, "closed", mod.closed + 1)
        assert desktop.splash_update("サーバーを起動しています…", mod) is True
        assert desktop.splash_close(mod) is True
        assert mod.texts == ["サーバーを起動しています…"] and mod.closed == 1

    def test_without_pyi_splash(self):
        # 開発時は pyi_splash が無いので、何もせず False
        assert desktop.splash_update("x") is False
        assert desktop.splash_close() is False

    def test_errors_are_ignored(self):
        def boom(*_):
            raise RuntimeError("closed")

        mod = SimpleNamespace(update_text=boom, close=boom)
        assert desktop.splash_update("x", mod) is False
        assert desktop.splash_close(mod) is False


# ---- 2. 「Gemma 4」の表記 ----


def test_no_gemma4_in_user_texts():
    root = Path(__file__).resolve().parents[1] / "doc2video"
    targets = [
        root / "static" / "index.html",
        root / "static" / "setup.html",
        root / "setup_checks.py",
        root / "ai" / "local_llm.py",
        root / "ai" / "providers.py",
    ]
    for path in targets:
        assert "Gemma 4" not in path.read_text(encoding="utf-8"), path
    assert "Gemma 4" not in sc.LINKS["gemma_gguf"]["label"]


def test_download_guidance_text():
    html = (Path(__file__).resolve().parents[1] / "doc2video" / "static" / "setup.html").read_text(
        encoding="utf-8"
    )
    # 6-2（2026-12-03）: 標準は E4B、メモリが少ない PC には E2B を案内し、ダウンロードの操作を置く
    assert "gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf" in html
    assert "gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf" in html
    assert 'id="model-dl"' in html


# ---- 5. メモリの判定 ----


class TestMemory:
    def test_required(self):
        assert required_memory_bytes(10 * GB) == int(10 * GB * 1.2) + DEFAULT_N_CTX * CONTEXT_BYTES_PER_TOKEN
        assert required_memory_bytes(0, n_ctx=100) == 100 * CONTEXT_BYTES_PER_TOKEN

    def test_warning_when_short(self):
        msg = memory_warning(3 * GB, 2 * GB)
        assert msg is not None
        assert "このPCでは重い可能性があります" in msg
        assert "空き 2.0 GB" in msg
        assert f"約 {required_memory_bytes(3 * GB) / GB:.1f} GB" in msg

    def test_no_warning(self):
        assert memory_warning(1 * GB, 16 * GB) is None
        assert memory_warning(100 * GB, None) is None  # 空きメモリが取れない → 判定しない

    def test_available_memory_failure_is_none(self):
        class K:
            def GlobalMemoryStatusEx(self, p):  # noqa: N802
                return 0

        assert winapi.available_memory_bytes(kernel32=K()) is None

    def test_setup_check_memory_warns(self, tmp_path):
        model = tmp_path / "models" / "m.gguf"
        model.parent.mkdir(parents=True)
        model.write_bytes(b"0" * 1024)
        ctx = sc.SetupContext(
            settings=AppSettings(script_backend="local", local_model_dirs=[str(model.parent)]),
            data_root=tmp_path,
            total_memory=lambda: 16 * GB,
            available_memory=lambda: 1024,
        )
        r = sc.check_memory(ctx)
        assert r["status"] == "warn"
        assert "このPCでは重い可能性があります" in r["message"]

    def test_setup_check_memory_unknown_available(self, tmp_path):
        model = tmp_path / "models" / "m.gguf"
        model.parent.mkdir(parents=True)
        model.write_bytes(b"0")
        ctx = sc.SetupContext(
            settings=AppSettings(script_backend="local", local_model_dirs=[str(model.parent)]),
            data_root=tmp_path,
            total_memory=lambda: 16 * GB,
            available_memory=lambda: None,
        )
        assert sc.check_memory(ctx)["status"] == "ok"

    def test_memory_check_api(self, env, tmp_path, monkeypatch):
        client, _, _ = env
        model = tmp_path / "m.gguf"
        model.write_bytes(b"0" * 2048)
        monkeypatch.setattr(winapi, "available_memory_bytes", lambda kernel32=None: 1024)
        body = client.get("/api/ai/memory-check", params={"path": str(model)}).json()
        assert body["required_bytes"] == required_memory_bytes(2048)
        assert body["available_bytes"] == 1024
        assert "このPCでは重い可能性があります" in body["warning"]
        monkeypatch.setattr(winapi, "available_memory_bytes", lambda kernel32=None: 64 * GB)
        assert client.get("/api/ai/memory-check", params={"path": str(model)}).json()["warning"] is None
        assert (
            client.get("/api/ai/memory-check", params={"path": str(tmp_path / "none.gguf")}).status_code
            == 404
        )


# ---- 4. モデルのファイルを選ぶ ----


class TestModelFile:
    def test_open_file_dialog_api(self, env, monkeypatch):
        client, _, _ = env
        seen = {}

        def fake(title, filters, initial_dir=None):
            seen["filters"] = filters
            return "C:\\models\\a.gguf"

        monkeypatch.setattr(winapi, "open_file_dialog", fake)
        r = client.post("/api/dialog/open-file", json={"kind": "gguf"})
        assert r.status_code == 200
        assert r.json() == {"path": "C:\\models\\a.gguf"}
        assert any("*.gguf" in pattern for _, pattern in seen["filters"])

    def test_open_file_dialog_cancel(self, env, monkeypatch):
        client, _, _ = env
        monkeypatch.setattr(winapi, "open_file_dialog", lambda *a, **k: None)
        assert client.post("/api/dialog/open-file", json={}).json() == {"path": None}

    def test_open_file_dialog_unavailable(self, env, monkeypatch):
        client, _, _ = env

        def fail(*a, **k):
            raise OSError("no comdlg32")

        monkeypatch.setattr(winapi, "open_file_dialog", fail)
        assert client.post("/api/dialog/open-file", json={}).status_code == 501

    def test_open_file_dialog_twice_is_409(self, env, monkeypatch):
        client, _, _ = env
        opened, release = threading.Event(), threading.Event()

        def slow(*a, **k):
            opened.set()
            release.wait(5)
            return None

        monkeypatch.setattr(winapi, "open_file_dialog", slow)
        results = []
        t = threading.Thread(
            target=lambda: results.append(client.post("/api/dialog/open-file", json={}).status_code)
        )
        t.start()
        assert opened.wait(5)
        try:
            assert client.post("/api/dialog/open-file", json={}).status_code == 409
        finally:
            release.set()
            t.join(5)
        assert results == [200]

    def test_choose_file_adds_folder(self, env, tmp_path):
        client, _, _ = env
        model = tmp_path / "elsewhere" / "deep" / "my.gguf"
        model.parent.mkdir(parents=True)
        model.write_bytes(b"0")
        st = client.put("/api/settings", json={"local_model_file": str(model)}).json()
        assert st["local_model_file"] == str(model)
        assert str(model.parent) in st["local_model_dirs"]
        # 2回目は増やさない
        st2 = client.put("/api/settings", json={"local_model_file": str(model)}).json()
        assert st2["local_model_dirs"].count(str(model.parent)) == 1

    def test_choose_file_under_registered_folder(self, env, tmp_path):
        client, _, _ = env
        root = tmp_path / "models"
        model = root / "sub" / "x.gguf"
        model.parent.mkdir(parents=True)
        model.write_bytes(b"0")
        client.put("/api/settings", json={"local_model_dirs": [str(root)]})
        st = client.put("/api/settings", json={"local_model_file": str(model)}).json()
        assert st["local_model_dirs"] == [str(root)]

    @pytest.mark.parametrize("name", ["missing.gguf", "model.bin"])
    def test_choose_bad_file(self, env, tmp_path, name):
        client, _, _ = env
        if name.endswith(".bin"):
            (tmp_path / name).write_bytes(b"0")
        r = client.put("/api/settings", json={"local_model_file": str(tmp_path / name)})
        assert r.status_code == 400

    def test_setup_paths_accepts_model_file(self, env, tmp_path):
        client, _, _ = env
        model = tmp_path / "w" / "y.gguf"
        model.parent.mkdir(parents=True)
        model.write_bytes(b"0")
        r = client.put("/api/setup/paths", json={"local_model_file": str(model)})
        assert r.status_code == 200, r.text
        assert r.json()["local_model_file"] == str(model)
        assert str(model.parent) in r.json()["local_model_dirs"]


# ---- 6. BGM ----


@pytest.mark.parametrize(
    "suffix,mime",
    [
        (".mp3", "audio/mpeg"),
        (".wav", "audio/wav"),
        (".m4a", "audio/mp4"),
        (".aac", "audio/aac"),
        (".ogg", "audio/ogg"),
    ],
)
def test_bgm_content_type(env, suffix, mime):
    client, _, app = env
    store = app.state.settings_store
    store.set_asset("bgm", suffix, b"0" * 500)
    r = client.get("/api/settings/bgm")
    assert r.status_code == 200
    assert r.headers["content-type"].split(";")[0] == mime
    r = client.get("/api/settings/bgm", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206
    assert len(r.content) == 100


# ---- 7. 保存フォルダーを開く ----


def test_open_folder(env, monkeypatch):
    client, _, app = env
    pid = _create(client)
    opened = []
    monkeypatch.setattr(winapi, "open_folder", opened.append)
    r = client.post(f"/api/projects/{pid}/open-folder", json={})
    assert r.status_code == 200
    assert opened == [app.state.store.dir(pid)]
    assert r.json()["path"] == str(app.state.store.dir(pid))
    assert client.post("/api/projects/nothere1/open-folder", json={}).status_code == 404


def test_os_window_apis_require_json(env, monkeypatch):
    # ほかのサイトのページから（プリフライトの要らない）単純な POST でダイアログ・エクスプローラーを開かせない
    client, _, _ = env
    pid = _create(client)
    calls = []
    monkeypatch.setattr(winapi, "open_folder", calls.append)
    monkeypatch.setattr(winapi, "open_file_dialog", lambda *a, **k: calls.append("dialog"))
    assert client.post(f"/api/projects/{pid}/open-folder").status_code == 415
    assert (
        client.post("/api/dialog/open-file", content=b"", headers={"Content-Type": "text/plain"}).status_code
        == 415
    )
    assert calls == []


# ---- 10. かかった時間 ----


class TestTimings:
    def test_recorded(self, env):
        client, _, _ = env
        before = time.time()
        pid = _create(client)
        p = client.get(f"/api/projects/{pid}").json()
        t = p["timings"]
        assert before <= t["script_started_at"] <= t["script_finished_at"]
        assert t["render_started_at"] is None
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        t = client.get(f"/api/projects/{pid}").json()["timings"]
        assert t["script_finished_at"] <= t["render_started_at"] <= t["render_finished_at"]
        row = next(r for r in client.get("/api/projects").json() if r["id"] == pid)
        assert row["script_seconds"] is not None and row["script_seconds"] >= 0
        assert row["render_seconds"] is not None and row["render_seconds"] >= 0

    def test_rescript_clears_render_times(self, env):
        client, _, _ = env
        pid = _create(client)
        client.post(f"/api/projects/{pid}/render")
        client.post(f"/api/projects/{pid}/script", json={})
        t = client.get(f"/api/projects/{pid}").json()["timings"]
        assert t["render_started_at"] is None and t["render_finished_at"] is None
        assert t["script_finished_at"] is not None

    def test_editing_after_done_clears_render_times(self, env):
        # 原稿を直すと動画は使えなくなるので、一覧に古い動画生成の時間を出さない
        client, _, _ = env
        pid = _create(client)
        client.post(f"/api/projects/{pid}/render")
        p = client.get(f"/api/projects/{pid}").json()
        scenes = [{"index": s["index"], "narration": s["narration"] + "追記。"} for s in p["scenes"]]
        assert client.put(f"/api/projects/{pid}/scenes", json={"scenes": scenes}).status_code == 200
        row = next(r for r in client.get("/api/projects").json() if r["id"] == pid)
        assert row["status"] == "script_ready"
        assert row["render_seconds"] is None and row["script_seconds"] is not None

    def test_seconds_properties(self):
        t = Timings(script_started_at=10.0, script_finished_at=93.0)
        assert t.script_seconds == 83.0
        assert t.render_seconds is None

    def test_old_project_without_timings(self):
        data = {
            "id": "abc",
            "title": "t",
            "created_at": "2026-01-01T00:00:00+00:00",
            "input": {"kind": "text", "target_minutes": 3},
            "voice": {"name": "Kore"},
        }
        p = Project.model_validate_json(json.dumps(data))
        assert p.timings.script_seconds is None
        assert p.input.target_minutes == 3

    @pytest.mark.parametrize(
        "sec,label", [(83, "1分23秒"), (45, "45秒"), (3723, "1時間2分3秒"), (0, "0秒"), (59.6, "1分0秒")]
    )
    def test_format_elapsed(self, sec, label):
        assert format_elapsed(sec) == label


# ---- 11. 長さの調整をしない ----


class FakeScriptProvider:
    backend = "vertex"
    model = "m"
    supports_pdf = True

    def __init__(self, handler):
        self.handler = handler
        self.prompts: list[str] = []

    def generate_json(self, prompt, schema, *, system=None, pdf=None, strict=False):
        self.prompts.append(prompt)
        return json.dumps(self.handler(prompt), ensure_ascii=False)


class TestNoFit:
    def test_short_text_is_returned_as_is(self):
        p = FakeScriptProvider(lambda prompt: [{"title": "見出し", "bullets": [], "narration": "短い。"}])
        drafts = generate_scenes(p, kind="text", text="本文", target_minutes=5)
        assert [d.narration for d in drafts] == ["短い。"]
        assert len(p.prompts) == 1

    def test_long_pdf_is_not_trimmed(self):
        long = "長い文です。" * 200
        p = FakeScriptProvider(lambda prompt: [{"page": 1, "narration": long}])
        drafts = generate_scenes(p, kind="pdf", pdf_bytes=b"%PDF", page_count=1, target_minutes=1)
        assert drafts[0].narration == long
        assert len(p.prompts) == 1

    def test_local_long_is_not_trimmed(self):
        long = "長い文です。" * 200
        p = FakeScriptProvider(lambda prompt: [{"title": "a", "bullets": [], "narration": long}])
        p.backend = "local"
        p.supports_pdf = False
        drafts = generate_scenes(p, kind="text", text="本文", target_minutes=1)
        assert drafts[0].narration == long
        assert len(p.prompts) == 1

    def test_length_warning_kept(self):
        project = _project(target=3, narrations=["短い。"])
        assert "30% 以上" in (length_warning(project) or "")


# ---- 12. おまかせ ----


def _project(target, narrations, **scene_kw):
    return Project(
        id="p1",
        title="t",
        created_at="2026-01-01T00:00:00+00:00",
        input=ProjectInput(kind="text", target_minutes=target),
        voice=Voice(name="Kore"),
        scenes=[Scene(index=i, narration=n, **scene_kw) for i, n in enumerate(narrations)],
    )


class TestAuto:
    def test_default_is_auto(self):
        assert ProjectInput(kind="text").target_minutes is None

    def test_prompt(self):
        p = FakeScriptProvider(lambda prompt: [{"title": "a", "bullets": [], "narration": "原稿。"}])
        generate_scenes(p, kind="text", text="本文", target_minutes=None)
        assert "資料の内容を過不足なく説明するのに必要な長さで（最大 60 分" in p.prompts[0]

    def test_prompt_pdf(self):
        p = FakeScriptProvider(lambda prompt: [{"page": 1, "narration": "原稿。"}])
        generate_scenes(p, kind="pdf", pdf_bytes=b"%PDF", page_count=1, target_minutes=None)
        assert "資料の内容を過不足なく説明するのに必要な長さで（最大 60 分" in p.prompts[0]

    def test_warning_over_60min(self):
        # おまかせの上限は 60 分
        assert length_warning(_project(None, ["あ" * 3001])) is None
        msg = length_warning(_project(None, ["あ" * 18001]))
        assert msg and "60 分" in msg

    def test_api_create_auto(self, env):
        client, _, _ = env
        pid = _create(client, minutes="auto")
        p = client.get(f"/api/projects/{pid}").json()
        assert p["input"]["target_minutes"] is None
        assert p["estimate_sec"] > 0
        assert p["estimate_label"].startswith("約 ")
        row = next(r for r in client.get("/api/projects").json() if r["id"] == pid)
        assert row["length_label"] == "おまかせ"
        assert row["length_is_target"] is True
        assert row["target_minutes"] is None

    def test_api_rescript_auto(self, env):
        client, _, _ = env
        pid = _create(client, minutes="2")
        assert client.post(f"/api/projects/{pid}/script", json={"target_minutes": "auto"}).status_code == 200
        assert client.get(f"/api/projects/{pid}").json()["input"]["target_minutes"] is None
        assert client.post(f"/api/projects/{pid}/script", json={"target_minutes": 4}).status_code == 200
        assert client.get(f"/api/projects/{pid}").json()["input"]["target_minutes"] == 4
        assert client.post(f"/api/projects/{pid}/script", json={}).status_code == 200
        assert client.get(f"/api/projects/{pid}").json()["input"]["target_minutes"] == 4
        for bad in ["x", 3.5, True, 0, 11]:
            r = client.post(f"/api/projects/{pid}/script", json={"target_minutes": bad})
            assert r.status_code == 400, bad
            assert "目標の尺" in r.json()["detail"]

    def test_old_project_without_target_is_auto(self):
        data = {
            "id": "abc",
            "title": "t",
            "created_at": "2026-01-01T00:00:00+00:00",
            "input": {"kind": "text"},
            "voice": {"name": "Kore"},
        }
        assert Project.model_validate_json(json.dumps(data)).input.target_minutes is None


class TestEstimate:
    def test_chars_and_silence(self):
        scenes = [
            # 原稿のあるシーンは、ナレーションの前後の間（既定 0.5 秒＋0.5 秒）も含める（0.1.0-alpha.20〜）
            Scene(index=0, narration="あ" * 300),  # 60 秒＋1 秒
            Scene(index=1, narration="", silent_sec=4.0),
            Scene(index=2, source="video", narration="", media_duration_sec=7.5),
            Scene(index=3, source="video", narration="あ" * 30, media_duration_sec=20.0),  # 7 秒 < 20 秒
            Scene(index=4, source="video", narration="あ" * 150, media_duration_sec=2.0),  # 31 秒 > 2 秒
        ]
        assert estimate_duration_sec(scenes) == pytest.approx(61 + 4 + 7.5 + 20 + 31)

    @pytest.mark.parametrize("sec,label", [(90, "約 1 分 30 秒"), (45, "約 45 秒"), (120, "約 2 分 0 秒")])
    def test_format_estimate(self, sec, label):
        assert format_estimate(sec) == label


# ---- 13. 表紙の改行 ----


class TestCoverNewlines:
    @pytest.mark.parametrize(
        "text,expected",
        [
            ("一行目\n二行目", "一行目\n二行目"),
            ("  a \r\n\r\n b\rc ", "a\nb\nc"),
            ("a\nb\nc\nd\ne", "a\nb\nc d e"),
            ("", ""),
        ],
    )
    def test_normalize(self, text, expected):
        assert normalize_cover_text(text) == expected

    def test_fit_keeps_user_lines(self):
        font = find_font()
        lines, size = fit_cover_lines("一行目\n二行目", font, 112, 1680)
        assert lines == ["一行目", "二行目"]
        assert size == 112

    def test_fit_shrinks_long_line(self):
        font = find_font()
        lines, size = fit_cover_lines("あ" * 18 + "\n短い", font, 112, 1680)
        assert size < 112
        assert lines[-1] == "短い"
        assert len(lines) <= 3

    def test_ai_cover_newlines_become_spaces(self):
        p = FakeScriptProvider(_script_handler)
        draft = generate_cover(p, text="資料")
        assert "\n" not in draft.title and "\n" not in draft.subtitle

    def test_user_newlines_saved(self, env):
        client, _, _ = env
        pid = _create(client, cover="true")
        p = client.get(f"/api/projects/{pid}").json()
        scenes = []
        for s in p["scenes"]:
            edit = {"index": s["index"], "narration": s["narration"], "subtitle": s["subtitle"]}
            if s["source"] == "cover":
                edit["card"] = {"title": "一行目\r\n二行目", "bullets": ["サブ1\nサブ2"]}
            scenes.append(edit)
        r = client.put(f"/api/projects/{pid}/scenes", json={"scenes": scenes})
        assert r.status_code == 200, r.text
        cover = next(s for s in r.json()["scenes"] if s["source"] == "cover")
        assert cover["card"]["title"] == "一行目\n二行目"
        assert cover["card"]["bullets"] == ["サブ1\nサブ2"]
        assert "estimate_sec" in r.json()
