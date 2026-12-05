import threading
from datetime import UTC, datetime
from pathlib import Path

import pytest
from conftest import FakeClient
from fastapi.testclient import TestClient

from doc2video.app import create_app
from doc2video.config import Settings
from doc2video.errors import ConflictError
from doc2video.jobs import JobRunner
from doc2video.project import Project, ProjectInput, ProjectStore, Voice, tts_cache_key


def _project(pid: str = "p1", status: str = "created") -> Project:
    return Project(
        id=pid,
        title="テスト",
        created_at=datetime.now(UTC).isoformat(),
        status=status,
        error=None,
        progress=None,
        input=ProjectInput(kind="text", script_mode=None, target_minutes=3, source_file=None),
        voice=Voice(name="Kore", speed="normal"),
        scenes=[],
        output_file=None,
        warning=None,
    )


class TestStore:
    def test_round_trip(self, tmp_path):
        store = ProjectStore(tmp_path)
        p = store.create(_project())
        loaded = store.load(p.id)
        assert loaded == p
        assert [x.id for x in store.list()] == [p.id]
        assert (store.dir(p.id) / "project.json").exists()

    def test_missing(self, tmp_path):
        with pytest.raises(KeyError):
            ProjectStore(tmp_path).load("nope")

    def test_recover_interrupted(self, tmp_path):
        store = ProjectStore(tmp_path)
        store.create(_project("a", "rendering"))
        store.create(_project("b", "scripting"))
        store.create(_project("c", "done"))
        assert store.recover_interrupted() == 2
        assert store.load("a").status == "failed"
        assert "中断" in store.load("a").error
        assert store.load("b").status == "failed"
        assert store.load("c").status == "done"

    def test_cache_key_changes(self):
        base = tts_cache_key("文", "Kore", "normal", "m")
        assert base == tts_cache_key("文", "Kore", "normal", "m")
        assert (
            len(
                {
                    base,
                    tts_cache_key("文2", "Kore", "normal", "m"),
                    tts_cache_key("文", "Puck", "normal", "m"),
                    tts_cache_key("文", "Kore", "fast", "m"),
                    tts_cache_key("文", "Kore", "normal", "m2"),
                }
            )
            == 5
        )


class TestJobRunner:
    def test_conflict_while_running(self):
        runner = JobRunner()
        release = threading.Event()
        started = threading.Event()

        def work():
            started.set()
            release.wait(5)

        runner.start("p1", work)
        started.wait(5)
        assert runner.busy()
        with pytest.raises(ConflictError):
            runner.start("p2", lambda: None)
        release.set()
        runner.join(5)
        assert not runner.busy()


def _script_handler(prompt, n):
    return [
        {
            "title": "はじめに",
            "bullets": ["目的", "背景"],
            "narration": "これは最初のシーンです。二文目があります。",
        },
        {"title": "まとめ", "bullets": ["結論"], "narration": "最後のシーンです。"},
    ]


@pytest.fixture
def env(tmp_path):
    fake = FakeClient(_script_handler, tts_seconds=0.4)
    settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data")
    app = create_app(settings=settings, client_factory=lambda: fake, run_sync=True)
    return TestClient(app), fake, app


def _create_text(client, text="AI についての資料本文です。" * 5):
    r = client.post(
        "/api/projects",
        data={"kind": "text", "text": text, "target_minutes": "1", "voice": "Kore", "speed": "normal"},
    )
    assert r.status_code == 200, r.text
    return r.json()["id"]


class TestApiFlow:
    def test_health(self, env):
        client, _, _ = env
        body = client.get("/api/health").json()
        assert body["backend"] == "vertex"
        assert body["ffmpeg"] is True
        assert body["font"] is True
        # 起動ショートカットが古いサーバーを見分けるための情報
        assert isinstance(body["started_at"], float) and body["started_at"] > 0
        assert body["version"]

    def test_index_not_cached(self, env):
        # 更新後に古い画面がブラウザのキャッシュから出ないこと
        client, _, _ = env
        r = client.get("/")
        assert r.status_code == 200
        assert r.headers["cache-control"] == "no-cache"
        assert 'id="settings-tabs"' in r.text

    def test_voices(self, env):
        client, _, _ = env
        voices = client.get("/api/voices").json()
        assert 4 <= len(voices) <= 6

    def test_voice_sample(self, env):
        client, fake, _ = env
        r = client.get("/api/voices/Kore/sample")
        assert r.status_code == 200
        assert r.content[:4] == b"RIFF"
        n = len(fake.tts_texts)
        client.get("/api/voices/Kore/sample")
        assert len(fake.tts_texts) == n  # キャッシュ
        assert client.get("/api/voices/Nobody/sample").status_code == 404

    def test_full_flow(self, env):
        client, fake, _ = env
        pid = _create_text(client)
        p = client.get(f"/api/projects/{pid}").json()
        assert p["status"] == "script_ready"
        assert len(p["scenes"]) == 2
        assert client.get(f"/api/projects/{pid}/scenes/0/image").status_code == 200

        scenes = [
            {
                "index": 0,
                "narration": "書き換えた最初のシーンです。",
                "card": {"title": "新見出し", "bullets": ["x"]},
            },
            {"index": 1, "narration": "最後のシーンです。", "card": {"title": "まとめ", "bullets": []}},
        ]
        r = client.put(f"/api/projects/{pid}/scenes", json={"scenes": scenes})
        assert r.status_code == 200, r.text

        r = client.post(f"/api/projects/{pid}/render")
        assert r.status_code == 200, r.text
        p = client.get(f"/api/projects/{pid}").json()
        assert p["status"] == "done", p["error"]
        assert "書き換えた最初のシーンです。" in fake.tts_texts[-2] or any(
            "書き換えた最初のシーンです。" in t for t in fake.tts_texts
        )
        video = client.get(f"/api/projects/{pid}/video")
        assert video.status_code == 200
        assert video.content[4:8] == b"ftyp"
        assert any(x["id"] == pid for x in client.get("/api/projects").json())

    def test_rerender_only_changed_sentence(self, env):
        client, fake, _ = env
        pid = _create_text(client)
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        assert client.get(f"/api/projects/{pid}").json()["status"] == "done"
        first = len(fake.tts_texts)
        assert first == 3
        p = client.get(f"/api/projects/{pid}").json()
        scenes = [{"index": s["index"], "narration": s["narration"], "card": s["card"]} for s in p["scenes"]]
        scenes[0]["narration"] = "これは最初のシーンです。二文目を直しました。"
        assert client.put(f"/api/projects/{pid}/scenes", json={"scenes": scenes}).status_code == 200
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        assert client.get(f"/api/projects/{pid}").json()["status"] == "done"
        assert fake.tts_texts[first:] and len(fake.tts_texts) - first == 1
        assert "二文目を直しました。" in fake.tts_texts[-1]

    def test_empty_scene_ok_all_empty_400(self, env):
        client, _, _ = env
        pid = _create_text(client)
        p = client.get(f"/api/projects/{pid}").json()
        scenes = [{"index": s["index"], "narration": "", "card": s["card"]} for s in p["scenes"]]
        assert client.put(f"/api/projects/{pid}/scenes", json={"scenes": scenes}).status_code == 200
        r = client.post(f"/api/projects/{pid}/render")
        assert r.status_code == 400
        assert "原稿" in r.json()["detail"]

        scenes[1]["narration"] = "これだけ読みます。"
        assert client.put(f"/api/projects/{pid}/scenes", json={"scenes": scenes}).status_code == 200
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        p = client.get(f"/api/projects/{pid}").json()
        assert p["status"] == "done"
        assert p["scenes"][0]["duration_sec"] == pytest.approx(3.0)

    def test_tts_failure_reports_scene_and_sentence(self, env):
        client, fake, _ = env
        pid = _create_text(client)
        fake.tts_fail = True
        client.post(f"/api/projects/{pid}/render")
        p = client.get(f"/api/projects/{pid}").json()
        assert p["status"] == "failed"
        assert "シーン1" in p["error"] and "1文目" in p["error"]

    def test_verbatim_script(self, env):
        client, fake, _ = env
        fake.text_handler = lambda prompt, n: [{"title": "A", "bullets": []}, {"title": "B", "bullets": []}]
        r = client.post(
            "/api/projects",
            data={
                "kind": "script",
                "script_mode": "verbatim",
                "text": "台本の一つ目。\n\n台本の二つ目！",
                "target_minutes": "1",
                "voice": "Puck",
                "speed": "slow",
            },
        )
        assert r.status_code == 200, r.text
        p = client.get(f"/api/projects/{r.json()['id']}").json()
        assert [s["narration"] for s in p["scenes"]] == ["台本の一つ目。", "台本の二つ目！"]

    def test_pdf_flow(self, env, pdf_factory):
        client, fake, _ = env
        fake.text_handler = lambda prompt, n: [
            {"page": i + 1, "narration": f"{i + 1}ページ目の説明です。"} for i in range(3)
        ]
        r = client.post(
            "/api/projects",
            data={"kind": "pdf", "target_minutes": "1", "voice": "Kore", "speed": "normal"},
            files={"file": ("doc.pdf", pdf_factory(3), "application/pdf")},
        )
        assert r.status_code == 200, r.text
        pid = r.json()["id"]
        p = client.get(f"/api/projects/{pid}").json()
        assert p["status"] == "script_ready"
        assert len(p["scenes"]) == 3
        assert client.get(f"/api/projects/{pid}/scenes/2/image").status_code == 200

    def test_pdf_mismatch_fails(self, env, pdf_factory):
        client, fake, _ = env
        fake.text_handler = lambda prompt, n: [{"page": 1, "narration": "a"}]
        r = client.post(
            "/api/projects",
            data={"kind": "pdf", "target_minutes": "1", "voice": "Kore", "speed": "normal"},
            files={"file": ("doc.pdf", pdf_factory(3), "application/pdf")},
        )
        p = client.get(f"/api/projects/{r.json()['id']}").json()
        assert p["status"] == "failed"
        assert fake.text_calls == 2

    def test_retry_script_after_failure(self, env):
        client, fake, _ = env
        fake.text_handler = lambda prompt, n: RuntimeError("一時的な失敗")
        pid = _create_text(client)
        assert client.get(f"/api/projects/{pid}").json()["status"] == "failed"
        fake.text_handler = _script_handler
        assert client.post(f"/api/projects/{pid}/script").status_code == 200
        assert client.get(f"/api/projects/{pid}").json()["status"] == "script_ready"


class TestApiErrors:
    @pytest.mark.parametrize(
        "data",
        [
            {"kind": "text", "text": ""},
            {"kind": "text", "text": "   "},
            {"kind": "text", "text": "あ" * 20001},
            {"kind": "script", "text": "台本", "script_mode": "bogus"},
            {"kind": "unknown", "text": "x"},
            {"kind": "text", "text": "x", "target_minutes": "11"},
            {"kind": "text", "text": "x", "voice": "Nobody"},
        ],
    )
    def test_bad_input_400(self, env, data):
        client, _, _ = env
        form = {"target_minutes": "3", "voice": "Kore", "speed": "normal", **data}
        r = client.post("/api/projects", data=form)
        assert r.status_code == 400
        assert r.json()["detail"]

    def test_not_pdf_400(self, env):
        client, _, _ = env
        r = client.post(
            "/api/projects",
            data={"kind": "pdf", "target_minutes": "3", "voice": "Kore", "speed": "normal"},
            files={"file": ("x.pdf", b"not a pdf", "application/pdf")},
        )
        assert r.status_code == 400

    def test_encrypted_pdf_400(self, env, pdf_factory):
        client, _, _ = env
        r = client.post(
            "/api/projects",
            data={"kind": "pdf", "target_minutes": "3", "voice": "Kore", "speed": "normal"},
            files={"file": ("x.pdf", pdf_factory(1, password="pw"), "application/pdf")},
        )
        assert r.status_code == 400
        assert "パスワード" in r.json()["detail"]

    def test_unknown_project_404(self, env):
        client, _, _ = env
        assert client.get("/api/projects/nope").status_code == 404

    def test_conflict_while_job_running(self, env):
        client, _, app = env
        pid = _create_text(client)
        runner: JobRunner = app.state.jobs
        runner.sync = False
        release = threading.Event()
        runner.start("other", lambda: release.wait(5))
        try:
            assert client.post(f"/api/projects/{pid}/render").status_code == 409
            assert client.post(f"/api/projects/{pid}/script").status_code == 409
        finally:
            release.set()
            runner.join(5)

    def test_save_scenes_while_rendering_409(self, env):
        client, _, app = env
        pid = _create_text(client)
        store: ProjectStore = app.state.store
        p = store.load(pid)
        p.status = "rendering"
        store.save(p)
        r = client.put(f"/api/projects/{pid}/scenes", json={"scenes": []})
        assert r.status_code == 409

    def test_video_not_ready_404(self, env):
        client, _, _ = env
        pid = _create_text(client)
        assert client.get(f"/api/projects/{pid}/video").status_code == 404


def test_startup_recovers_rendering(tmp_path: Path):
    store = ProjectStore(tmp_path / "data")
    store.create(_project("stuck", "rendering"))
    settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data")
    app = create_app(settings=settings, client_factory=lambda: FakeClient(), run_sync=True)
    with TestClient(app) as client:
        p = client.get("/api/projects/stuck").json()
    assert p["status"] == "failed"
    assert "中断" in p["error"]


def test_client_creation_error_marks_failed(tmp_path: Path):
    from doc2video.errors import AIError

    def broken_factory():
        raise AIError("GEMINI_API_KEY が設定されていません")

    settings = Settings(ai_backend="aistudio", data_dir=tmp_path / "data")
    client = TestClient(create_app(settings=settings, client_factory=broken_factory, run_sync=True))
    pid = _create_text(client)
    p = client.get(f"/api/projects/{pid}").json()
    assert p["status"] == "failed"
    assert "GEMINI_API_KEY" in p["error"]
    # シーンのない失敗プロジェクトは、原稿保存で script_ready にならない
    assert client.put(f"/api/projects/{pid}/scenes", json={"scenes": []}).status_code == 200
    assert client.get(f"/api/projects/{pid}").json()["status"] == "failed"
