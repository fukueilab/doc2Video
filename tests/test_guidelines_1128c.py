"""機能の追加 第3弾: 中止（3-4）・シーンの前後の間（12-5）・
設定のバックアップと復元（4-10）・プロンプトの編集（5-7）。"""

import io
import json
import threading
import time
import zipfile

import pytest
from conftest import FakeScriptProvider, make_wav
from PIL import Image
from test_project_app import _create_text, _script_handler, env  # noqa: F401 - env はフィクスチャ
from test_usability_1122 import FakeLlama, fake_llama, gemma_gguf  # noqa: F401 - fake_llama はフィクスチャ

from doc2video import cancel, tools
from doc2video.ai import script
from doc2video.ai.local_llm import LocalLLM
from doc2video.pipeline import estimate_duration_sec, scene_pads
from doc2video.project import ProjectStore, Scene
from doc2video.render.compose import build_scene_audio, compose_video
from doc2video.render.subtitles import SENTENCE_GAP, build_events, scene_duration
from doc2video.settings_store import AppSettings, SettingsStore


def _store(tmp_path) -> ProjectStore:
    return ProjectStore(tmp_path / "data")


@pytest.fixture(autouse=True)
def _clear_cancel():
    yield
    cancel.end()


# --- 3-4 中止 ---


class TestCancelRendering:
    def test_cancel_during_tts_returns_to_script_ready_and_reuses_audio(self, env, tmp_path):  # noqa: F811
        client, fake, _ = env
        pid = _create_text(client)  # 3 文
        real = fake.models.generate_content
        calls = {"n": 0}

        def stop_after_first(**kwargs):
            result = real(**kwargs)
            if "speech" in str(kwargs.get("config")).lower() or fake.tts_texts:
                calls["n"] += 1
                if calls["n"] == 1:
                    cancel.request()  # 1 文目の音声ができたところで「中止」
            return result

        fake.models.generate_content = stop_after_first
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        p = client.get(f"/api/projects/{pid}").json()
        assert p["status"] == "script_ready"
        assert p["progress"] is None and p["output_file"] is None and not p["cancelled"]
        assert len(list((tmp_path / "data" / pid / "audio").glob("*.wav"))) == 1
        # 次の動画生成では、作った 1 文を使い回し、残りの 2 文だけ作る
        fake.models.generate_content = real
        before = len(fake.tts_texts)
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        assert client.get(f"/api/projects/{pid}").json()["status"] == "done"
        assert len(fake.tts_texts) - before == 2

    def test_cancel_api_requires_running_job(self, env):  # noqa: F811
        client, _, _ = env
        pid = _create_text(client)
        r = client.post(f"/api/projects/{pid}/cancel", json={})
        assert r.status_code == 409

    def test_cancel_api_unknown_project(self, env):  # noqa: F811
        client, _, _ = env
        assert client.post("/api/projects/nothere/cancel", json={}).status_code == 404


class TestCancelScripting:
    def test_first_script_cancel_is_kept_as_cancelled(self, env):  # noqa: F811
        client, fake, _ = env

        def handler(prompt, n):
            cancel.request()
            return _script_handler(prompt, n)

        fake.text_handler = handler
        pid = _create_text(client)
        p = client.get(f"/api/projects/{pid}").json()
        assert p["status"] == "failed" and p["cancelled"] is True
        assert "中止しました" in p["error"]
        row = next(r for r in client.get("/api/projects").json() if r["id"] == pid)
        assert row["cancelled"] is True
        # やり直せる
        fake.text_handler = _script_handler
        assert client.post(f"/api/projects/{pid}/script").status_code == 200
        p = client.get(f"/api/projects/{pid}").json()
        assert p["status"] == "script_ready" and not p["cancelled"] and p["error"] is None

    def test_regenerate_cancel_keeps_previous_script(self, env):  # noqa: F811
        client, fake, _ = env
        pid = _create_text(client)
        before = client.get(f"/api/projects/{pid}").json()

        def handler(prompt, n):
            cancel.request()
            return [{"title": "新", "bullets": [], "narration": "作り直した原稿です。"}]

        fake.text_handler = handler
        r = client.post(f"/api/projects/{pid}/script", json={"target_minutes": 2})
        assert r.status_code == 200, r.text
        p = client.get(f"/api/projects/{pid}").json()
        assert p["status"] == "script_ready" and not p["cancelled"]
        assert [s["narration"] for s in p["scenes"]] == [s["narration"] for s in before["scenes"]]
        assert p["input"]["target_minutes"] == before["input"]["target_minutes"]  # 変えた尺も元に戻る

    def test_cancel_during_cover_is_not_swallowed(self, env):  # noqa: F811
        """表紙・見出しの失敗を許す処理（except Exception）に、中止が飲み込まれない。"""
        client, fake, _ = env

        def handler(prompt, n):
            if "表紙" in prompt:
                cancel.request()
                return {"title": "表紙", "subtitle": "", "intro": "紹介です。"}
            return _script_handler(prompt, n)

        fake.text_handler = handler
        r = client.post(
            "/api/projects",
            data={
                "kind": "text",
                "text": "AI についての資料本文です。" * 5,
                "target_minutes": "1",
                "voice": "Kore",
                "speed": "normal",
                "cover": "true",
            },
        )
        assert r.status_code == 200, r.text
        p = client.get(f"/api/projects/{r.json()['id']}").json()
        assert p["status"] == "failed" and p["cancelled"] is True and p["scenes"] == []

    def test_cancel_render_of_done_or_failed_returns_to_script_ready(self, env, tmp_path):  # noqa: F811
        client, fake, _ = env
        pid = _create_text(client)
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        for status in ("done", "failed"):
            store = _store(tmp_path)
            project = store.load(pid)
            project.status = status
            project.error = "前の失敗" if status == "failed" else None
            store.save(project)
            # 声を変えて全部作り直させ、1 文目の後で中止する
            real = fake.models.generate_content

            def stop(real=real, **kwargs):
                result = real(**kwargs)
                cancel.request()
                return result

            fake.models.generate_content = stop
            project = store.load(pid)
            project.voice.speed = "fast" if project.voice.speed != "fast" else "slow"
            store.save(project)
            assert client.post(f"/api/projects/{pid}/render").status_code == 200
            fake.models.generate_content = real
            p = client.get(f"/api/projects/{pid}").json()
            assert p["status"] == "script_ready" and p["error"] is None and p["output_file"] is None

    def test_stale_cancel_does_not_stop_next_job(self):
        from doc2video.jobs import JobRunner

        cancel.request()  # 前のジョブへの中止が残っていても
        seen = {}
        runner = JobRunner(sync=True)
        runner.start("p", lambda: seen.setdefault("requested", cancel.requested()))
        assert seen["requested"] is False


class TestCancelProcesses:
    def test_ffmpeg_is_killed_on_cancel(self):
        cancel.begin()
        timer = threading.Timer(0.5, cancel.request)
        timer.start()
        started = time.monotonic()
        with pytest.raises(cancel.JobCancelled):
            tools.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-re",
                    "-f",
                    "lavfi",
                    "-i",
                    "anullsrc",
                    "-t",
                    "120",
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                timeout=300,
            )
        assert time.monotonic() - started < 10

    def test_run_outside_job_is_not_cancelled(self):
        cancel.request()  # ジョブのスレッドでなければ止めない
        proc = tools.run(["ffmpeg", "-hide_banner", "-version"], capture_output=True, timeout=30)
        assert proc.returncode == 0

    def test_run_timeout(self):
        with pytest.raises(Exception) as info:
            tools.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-re",
                    "-f",
                    "lavfi",
                    "-i",
                    "anullsrc",
                    "-t",
                    "120",
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                timeout=0.5,
            )
        assert type(info.value).__name__ == "TimeoutExpired"

    def test_compose_cancel_removes_temporary_files(self, tmp_path):
        img = tmp_path / "a.png"
        Image.new("RGB", (1920, 1080), (40, 40, 40)).save(img)
        audio = tmp_path / "a.wav"
        audio.write_bytes(make_wav(60.0))
        out = tmp_path / "out.mp4"
        cancel.begin()
        timer = threading.Timer(0.5, cancel.request)
        timer.start()
        with pytest.raises(cancel.JobCancelled):
            compose_video([img], [60.0], audio, None, out)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.png", "a.wav"]

    def test_local_llm_stops_mid_generation(self, tmp_path, fake_llama, monkeypatch):  # noqa: F811
        llm = LocalLLM(gemma_gguf(tmp_path / "m.gguf", 8192), temperature=0.3)
        seen: dict = {"made": 0, "closed": False}

        def chat(self, **kwargs):
            seen.update(kwargs)

            def tokens():
                try:
                    for _ in range(100):
                        seen["made"] += 1
                        if seen["made"] == 3:
                            cancel.request()  # 3 トークン目のあとで中止を頼む
                        yield {"choices": [{"delta": {"content": "x"}}]}
                finally:
                    seen["closed"] = True

            return tokens()

        monkeypatch.setattr(FakeLlama, "create_chat_completion", chat)
        cancel.begin()
        with pytest.raises(cancel.JobCancelled):
            llm.generate_json("p", {"type": "object"})
        assert seen["temperature"] == 0.3 and seen["stream"] is True
        assert seen["made"] == 3  # 次のトークンは作らせない
        assert seen["closed"]  # 生成器を閉じてモデルを止める


# --- 12-5 シーンの前後の間 ---


class TestSceneGaps:
    def test_default_is_unchanged(self):
        assert scene_duration([1.0, 2.0]) == pytest.approx(0.5 + 1.0 + SENTENCE_GAP + 2.0 + 0.5)

    def test_custom_gaps_change_duration_and_audio(self):
        assert scene_duration([1.0], 2.0, 0.0) == pytest.approx(3.0)
        from doc2video.ai.tts import wav_duration

        assert wav_duration(build_scene_audio([make_wav(1.0)], 2.0, 0.0)) == pytest.approx(3.0, abs=0.01)

    def test_subtitles_follow_lead(self):
        events = build_events([[("一文目。", 1.0)], [("二文目。", 1.0)]], pads=[(2.0, 0.5), (0.5, 0.5)])
        assert events[0].start == pytest.approx(2.0)
        assert events[1].start == pytest.approx(2.0 + 1.0 + 0.5 + 0.5)

    def test_scene_pads_uses_settings_default_and_ignores_empty_scene(self):
        st = AppSettings(scene_lead_sec=1.0, scene_tail_sec=2.0)
        assert scene_pads(Scene(index=0, narration="あ"), st) == (1.0, 2.0)
        assert scene_pads(Scene(index=0, narration="あ", lead_sec=0.0), st) == (0.0, 2.0)
        assert scene_pads(Scene(index=0, narration="", lead_sec=5.0), st) == (0.5, 0.5)

    def test_estimate_includes_gaps(self):
        scenes = [Scene(index=0, narration="あ" * 300, lead_sec=2.0, tail_sec=1.0)]
        assert estimate_duration_sec(scenes) == pytest.approx(60 + 3)

    def test_edit_api_saves_gaps_and_render_uses_them(self, env, tmp_path):  # noqa: F811
        client, fake, _ = env
        pid = _create_text(client)
        p = client.get(f"/api/projects/{pid}").json()
        assert p["scene_lead_default"] == 0.5 and p["scene_tail_default"] == 0.5
        scenes = [
            {
                "index": s["index"],
                "narration": s["narration"],
                "card": s["card"],
                "lead_sec": None,
                "tail_sec": None,
            }
            for s in p["scenes"]
        ]
        scenes[0]["lead_sec"] = 2.0
        r = client.put(f"/api/projects/{pid}/scenes", json={"scenes": scenes})
        assert r.status_code == 200, r.text
        assert r.json()["scenes"][0]["lead_sec"] == 2.0 and r.json()["scenes"][1]["lead_sec"] is None
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        done = _store(tmp_path).load(pid)
        sentences = done.scenes[0].sentences
        expected = 2.0 + 0.5 + sum(s.duration_sec for s in sentences) + SENTENCE_GAP * (len(sentences) - 1)
        assert done.scenes[0].duration_sec == pytest.approx(expected, abs=0.01)
        # 前後の間だけを変えても音声は作り直さない
        before = len(fake.tts_texts)
        scenes[0]["lead_sec"] = 1.0
        assert client.put(f"/api/projects/{pid}/scenes", json={"scenes": scenes}).status_code == 200
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        assert len(fake.tts_texts) == before

    def test_edit_without_gap_keys_keeps_values(self, env):  # noqa: F811
        client, _, _ = env
        pid = _create_text(client)
        p = client.get(f"/api/projects/{pid}").json()
        scenes = [{"index": s["index"], "narration": s["narration"], "card": s["card"]} for s in p["scenes"]]
        scenes[0]["lead_sec"] = 1.5
        client.put(f"/api/projects/{pid}/scenes", json={"scenes": scenes})
        del scenes[0]["lead_sec"]
        r = client.put(f"/api/projects/{pid}/scenes", json={"scenes": scenes})
        assert r.json()["scenes"][0]["lead_sec"] == 1.5

    @pytest.mark.parametrize("value", [-0.1, 10.5])
    def test_edit_out_of_range_is_400(self, env, value):  # noqa: F811
        client, _, _ = env
        pid = _create_text(client)
        p = client.get(f"/api/projects/{pid}").json()
        scenes = [{"index": s["index"], "narration": s["narration"], "card": s["card"]} for s in p["scenes"]]
        scenes[0]["tail_sec"] = value
        assert client.put(f"/api/projects/{pid}/scenes", json={"scenes": scenes}).status_code == 400

    def test_settings_default_range(self, env):  # noqa: F811
        client, _, _ = env
        assert (
            client.put("/api/settings", json={"scene_lead_sec": 1.0, "scene_tail_sec": 0}).status_code == 200
        )
        assert client.put("/api/settings", json={"scene_lead_sec": 11}).status_code == 400
        p = client.get(f"/api/projects/{_create_text(client)}").json()
        assert p["scene_lead_default"] == 1.0 and p["scene_tail_default"] == 0


# --- 5-7 プロンプトの編集 ---


class TestSystemPrompt:
    def test_default_and_custom_prompt_reach_ai(self, env):  # noqa: F811
        client, fake, _ = env
        _create_text(client)
        assert script.SYSTEM_INSTRUCTION in str(fake.calls[-1]["config"])
        assert (
            client.put("/api/settings", json={"system_prompt": "あなたは小学生向けの先生です。"}).status_code
            == 200
        )
        _create_text(client)
        assert "あなたは小学生向けの先生です。" in str(fake.calls[-1]["config"])

    def test_same_as_default_is_stored_as_empty(self, env):  # noqa: F811
        client, _, _ = env
        r = client.put(
            "/api/settings", json={"system_prompt": script.SYSTEM_INSTRUCTION.replace("。", "。\r\n", 1)}
        )
        assert r.status_code == 200
        r = client.put("/api/settings", json={"system_prompt": "  " + script.SYSTEM_INSTRUCTION + "\n"})
        body = r.json()
        assert body["system_prompt"] == "" and body["system_prompt_default"] == script.SYSTEM_INSTRUCTION

    def test_too_long_is_400(self, env):  # noqa: F811
        client, _, _ = env
        assert client.put("/api/settings", json={"system_prompt": "あ" * 4001}).status_code == 400

    def test_temperature_range(self, env):  # noqa: F811
        client, _, _ = env
        assert client.put("/api/settings", json={"local_temperature": 1.2}).json()["local_temperature"] == 1.2
        assert client.put("/api/settings", json={"local_temperature": 2.5}).status_code == 400

    def test_system_instruction_context(self):
        assert script.system_instruction() == script.SYSTEM_INSTRUCTION
        token = script.use_system_instruction("独自の指示")
        try:
            assert script.system_instruction() == "独自の指示"
            provider = FakeScriptProvider(lambda p, n: [{"title": "t", "bullets": [], "narration": "n"}])
            script.generate_cards(provider, ["原稿"])
            assert provider.calls[-1]["system"] == "独自の指示"
        finally:
            script.reset_system_instruction(token)
        assert script.system_instruction() == script.SYSTEM_INSTRUCTION


# --- 4-10 設定のバックアップと復元 ---


def _zip(files: dict[str, bytes | str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 36), (200, 10, 10)).save(buf, "PNG")
    return buf.getvalue()


class TestBackup:
    def test_backup_contents_exclude_api_key(self, env):  # noqa: F811
        client, _, _ = env
        client.put("/api/settings", json={"subtitle_line_chars": 30, "aistudio_api_key": "SECRET-KEY"})
        client.post("/api/settings/cover-image", files={"file": ("bg.png", _png(), "image/png")})
        r = client.get("/api/settings/backup")
        assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
        assert "filename*=utf-8''doc2Video_" in r.headers["content-disposition"]
        zf = zipfile.ZipFile(io.BytesIO(r.content))
        data = json.loads(zf.read("settings.json"))
        assert data["subtitle_line_chars"] == 30
        assert "aistudio_api_key" not in data and "setup_completed" not in data
        assert b"SECRET-KEY" not in r.content
        assert data["cover_bg_image"] in zf.namelist()

    def test_restore_round_trip_keeps_api_key(self, env):  # noqa: F811
        client, _, _ = env
        client.put("/api/settings", json={"subtitle_line_chars": 30, "scene_lead_sec": 1.5})
        client.post("/api/settings/cover-image", files={"file": ("bg.png", _png(), "image/png")})
        backup = client.get("/api/settings/backup").content
        client.put("/api/settings", json={"subtitle_line_chars": 12, "aistudio_api_key": "KEEP-ME"})
        client.delete("/api/settings/cover-image")
        r = client.post("/api/settings/restore", files={"file": ("b.zip", backup, "application/zip")})
        assert r.status_code == 200, r.text
        st = r.json()["settings"]
        assert st["subtitle_line_chars"] == 30 and st["scene_lead_sec"] == 1.5
        assert st["aistudio_api_key_set"] is True
        assert st["cover_bg_image"] and client.get("/api/settings/preview/cover").status_code == 200

    @pytest.mark.parametrize(
        "blob",
        [
            b"not a zip",
            _zip({"other.txt": "x"}),
            _zip({"settings.json": "not json"}),
            _zip({"settings.json": "[]"}),
            _zip({"settings.json": json.dumps({"subtitle_line_chars": 99})}),
            _zip({"settings.json": "{}", "evil.exe": "x"}),
            _zip({"settings.json": json.dumps({"bgm_file": "../../x.mp3"}), "../../x.mp3": "x"}),
            _zip(
                {"settings.json": json.dumps({"cover_bg_image": "assets/c.png"}), "assets/c.png": b"broken"}
            ),
        ],
    )
    def test_bad_backup_changes_nothing(self, env, blob):  # noqa: F811
        client, _, _ = env
        client.put("/api/settings", json={"subtitle_line_chars": 33})
        r = client.post("/api/settings/restore", files={"file": ("b.zip", blob, "application/zip")})
        assert r.status_code == 400, r.text
        assert client.get("/api/settings").json()["subtitle_line_chars"] == 33

    def test_restore_from_other_pc_warns_about_paths(self, env, tmp_path):  # noqa: F811
        client, _, _ = env
        blob = _zip(
            {
                "settings.json": json.dumps(
                    {
                        "subtitle_font": "Z:/fonts/none.ttf#0",
                        "voicevox_exe": "Z:/engine/run.exe",
                        "local_model_file": "Z:/models/m.gguf",
                    }
                )
            }
        )
        engine = tmp_path / "engine"
        engine.mkdir()
        (engine / "run.exe").write_bytes(b"")
        client.put("/api/settings", json={"voicevox_exe": str(engine / "run.exe")})
        r = client.post("/api/settings/restore", files={"file": ("b.zip", blob, "application/zip")})
        assert r.status_code == 200, r.text
        warnings = "\n".join(r.json()["warnings"])
        assert "フォント" in warnings and "run.exe" in warnings and "GGUF" in warnings
        st = r.json()["settings"]
        assert st["subtitle_font"] == ""
        # この PC にないパスは、動いている今の値を残す
        assert st["voicevox_exe"] == str(engine / "run.exe")
        assert st["local_model_file"] == ""

    @pytest.mark.parametrize(
        "settings_json",
        [{"bgm_file": ["assets/a.mp3"]}, {"cover_bg_image": {"x": 1}}],
    )
    def test_unhashable_asset_value_is_400(self, env, settings_json):  # noqa: F811
        client, _, _ = env
        blob = _zip({"settings.json": json.dumps(settings_json)})
        assert (
            client.post(
                "/api/settings/restore", files={"file": ("b.zip", blob, "application/zip")}
            ).status_code
            == 400
        )

    def test_corrupt_entry_is_400(self, env):  # noqa: F811
        client, _, _ = env
        blob = bytearray(_zip({"settings.json": json.dumps({"subtitle_line_chars": 20}) * 50}))
        # 中身の CRC を壊す（ローカルヘッダーの CRC-32 の位置: 14〜17 バイト目）
        blob[14] ^= 0xFF
        r = client.post("/api/settings/restore", files={"file": ("b.zip", bytes(blob), "application/zip")})
        assert r.status_code == 400, r.text

    def test_backup_ui_exists(self, env):  # noqa: F811
        client, _, _ = env
        html = client.get("/").text
        for marker in (
            'id="backup-btn"',
            'id="restore-btn"',
            'data-tab="scene"',
            'id="set-system-prompt"',
            'id="cancel-btn"',
        ):
            assert marker in html


def test_settings_store_read_backup_size_limit(tmp_path, monkeypatch):
    from doc2video import settings_store as module

    monkeypatch.setattr(module, "BACKUP_MAX_BYTES", 10)
    with pytest.raises(Exception, match="大きすぎ"):
        SettingsStore(tmp_path).read_backup(b"x" * 11)
