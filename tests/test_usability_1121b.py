"""使い勝手の改善 第2弾のテスト。

OS の呼び出し（エクスプローラーの起動と前面化）と AI 呼び出しはすべて差し替える。
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import FakeClient, FakeProviders, FakeScriptProvider, FakeTTSProvider, text_response
from fastapi.testclient import TestClient

from doc2video import winapi
from doc2video.ai.local_llm import DEFAULT_MAX_TOKENS, DEFAULT_N_CTX
from doc2video.ai.providers import GoogleScriptProvider, max_output_tokens_for
from doc2video.ai.script import (
    AUTO_MAX_MINUTES,
    auto_max_minutes,
    generate_scenes,
    provider_auto_max_minutes,
)
from doc2video.app import create_app
from doc2video.config import Settings
from doc2video.errors import AIError, InputError
from doc2video.ingest.text import MAX_TEXT_CHARS, decode_text_file, markdown_to_plain
from doc2video.pipeline import length_warning, plan_tts
from doc2video.project import Project, ProjectAI, ProjectInput, ProjectStore, Scene, Voice, tts_cache_key


def _scene_handler(prompt, n, schema=None):
    if "表紙" in prompt:
        return {"title": "表紙", "subtitle": "", "intro": "紹介です。"}
    return [{"title": "見出し", "bullets": [], "narration": "原稿です。"}]


@pytest.fixture
def api(tmp_path):
    script = FakeScriptProvider(lambda prompt, n: _scene_handler(prompt, n), backend="vertex")
    tts = FakeTTSProvider()
    providers = FakeProviders(script, tts)
    settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data" / "projects")
    with TestClient(create_app(settings=settings, providers=providers, run_sync=True)) as client:
        yield client, providers


def _create_script(client, text="一文目です。二文目です。\n\n三文目です。四文目です。"):
    r = client.post(
        "/api/projects",
        data={
            "kind": "script",
            "script_mode": "verbatim",
            "text": text,
            "target_minutes": "1",
            "voice": "Kore",
            "speed": "normal",
        },
    )
    assert r.status_code == 200, r.text
    pid = r.json()["id"]
    assert client.get(f"/api/projects/{pid}").json()["status"] == "script_ready"
    return pid


def _scenes_payload(p, **changes):
    scenes = [
        {"index": s["index"], "narration": s["narration"], "subtitle": s["subtitle"]} for s in p["scenes"]
    ]
    for index, fields in changes.items():
        scenes[int(index[1:])].update(fields)
    return {"scenes": scenes}


def _render(client, pid):
    assert client.post(f"/api/projects/{pid}/render").status_code == 200
    p = client.get(f"/api/projects/{pid}").json()
    return p


# ---- 1. 保存フォルダーを開く ----


class TestOpenFolder:
    def test_launches_explorer(self, monkeypatch, tmp_path):
        calls = []
        events = []

        class FakePopen:
            def __init__(self, args, **kwargs):
                calls.append((args, kwargs))

        monkeypatch.setattr(winapi.subprocess, "Popen", FakePopen)
        monkeypatch.setattr(winapi, "_allow_foreground", lambda: events.append("allow"))
        monkeypatch.setattr(
            winapi, "_focus_folder_window", lambda path, before: events.append(("focus", path))
        )
        winapi.open_folder(tmp_path)
        assert len(calls) == 1
        args, kwargs = calls[0]
        assert args == [winapi.explorer_path(), str(tmp_path)]
        assert winapi.explorer_path().lower().endswith("explorer.exe")
        assert kwargs.get("creationflags", 0) & subprocess.CREATE_NO_WINDOW
        assert events[0] == "allow"
        assert ("focus", tmp_path) in events

    def test_popen_failure_is_oserror(self, monkeypatch, tmp_path):
        def boom(*a, **k):
            raise OSError("起動できない")

        monkeypatch.setattr(winapi.subprocess, "Popen", boom)
        monkeypatch.setattr(winapi, "_allow_foreground", lambda: None)
        monkeypatch.setattr(winapi, "_focus_folder_window", lambda path, before: None)
        with pytest.raises(OSError):
            winapi.open_folder(tmp_path)

    def test_focus_failure_is_ignored(self, monkeypatch, tmp_path):
        # 前面に出せなくても、エクスプローラーは開いているのでエラーにしない
        monkeypatch.setattr(winapi.subprocess, "Popen", lambda *a, **k: None)
        monkeypatch.setattr(winapi, "_allow_foreground", lambda: None)

        def fail(path, before):
            raise RuntimeError("前面にできない")

        monkeypatch.setattr(winapi, "_focus_folder_window", fail)
        winapi.open_folder(tmp_path)

    def test_api_error_includes_path(self, api, monkeypatch):
        client, _ = api
        pid = _create_script(client)

        def fail(path):
            raise OSError("だめ")

        monkeypatch.setattr(winapi, "open_folder", fail)
        r = client.post(f"/api/projects/{pid}/open-folder", json={})
        assert r.status_code == 500
        detail = r.json()["detail"]
        assert str(client.app.state.store.dir(pid)) in detail
        assert "だめ" in detail


# ---- 3. TXT / MD の読み込み ----


class TestDecode:
    def test_utf8(self):
        assert decode_text_file("日本語の文章です。".encode()) == ("日本語の文章です。", "utf-8")

    def test_utf8_bom(self):
        assert decode_text_file(b"\xef\xbb\xbf" + "日本語".encode()) == ("日本語", "utf-8")

    def test_shift_jis(self):
        assert decode_text_file("日本語の文章です。".encode("cp932")) == ("日本語の文章です。", "shift_jis")

    def test_binary(self):
        with pytest.raises(InputError):
            decode_text_file(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")

    def test_utf16_bom(self):
        # メモ帳の「Unicode」で保存したファイル
        assert decode_text_file("日本語です。".encode("utf-16")) == ("日本語です。", "utf-16")

    def test_undecodable(self):
        with pytest.raises(InputError):
            decode_text_file(b"abc\x81")


class TestMarkdown:
    @pytest.mark.parametrize(
        ("md", "plain"),
        [
            ("# 見出し", "見出し"),
            ("### 小見出し ###", "小見出し"),
            ("**太字**と*斜体*と__強調__と~~取り消し~~", "太字と斜体と強調と取り消し"),
            ("詳しくは[こちら](https://example.com)を見てください。", "詳しくはこちらを見てください。"),
            ("![構成図](images/a.png)", "構成図"),
            ("`print()` を使います。", "print() を使います。"),
            ("> 引用した文です。", "引用した文です。"),
            ("- 一つ目\n* 二つ目\n+ 三つ目", "一つ目\n二つ目\n三つ目"),
            ("1. 最初\n2. 次", "最初\n次"),
            ("- [ ] 未完了\n- [x] 完了", "未完了\n完了"),
            ("前の段落\n\n---\n\n次の段落", "前の段落\n\n次の段落"),
            ("改行<br>タグ<b>太字</b>", "改行タグ太字"),
            (r"\*記号\*そのもの", "*記号*そのもの"),
            ("一\n\n\n\n二", "一\n\n二"),
            ("普通の日本語の文章です。記号はありません。", "普通の日本語の文章です。記号はありません。"),
        ],
    )
    def test_rules(self, md, plain):
        assert markdown_to_plain(md) == plain

    def test_code_fence_keeps_body(self):
        assert markdown_to_plain("前\n```python\nx = 1\n```\n後") == "前\nx = 1\n後"

    def test_table(self):
        md = "| 項目 | 値 |\n|---|:---:|\n| 速さ | 速い |"
        assert markdown_to_plain(md) == "項目 値\n速さ 速い"

    def test_pipes_in_text_are_kept(self):
        assert markdown_to_plain("入力 A|B|C を選びます。") == "入力 A|B|C を選びます。"

    def test_snake_case_is_kept(self):
        assert markdown_to_plain("変数 file_name を使います。") == "変数 file_name を使います。"


class TestTextPlainApi:
    def _post(self, client, name, data):
        return client.post("/api/text/plain", files={"file": (name, data, "application/octet-stream")})

    def test_txt_utf8(self, api):
        client, _ = api
        r = self._post(client, "a.txt", "本文です。".encode())
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["text"] == "本文です。"
        assert body["chars"] == 5
        assert body["encoding"] == "utf-8"
        assert body["markdown"] is False

    def test_txt_sjis(self, api):
        client, _ = api
        r = self._post(client, "A.TXT", "シフトJISです。".encode("cp932"))
        assert r.status_code == 200, r.text
        assert r.json()["text"] == "シフトJISです。"
        assert r.json()["encoding"] == "shift_jis"

    def test_md(self, api):
        client, _ = api
        r = self._post(client, "a.md", "# 題\n\n- **要点**です。".encode())
        assert r.status_code == 200, r.text
        assert r.json()["text"] == "題\n\n要点です。"
        assert r.json()["markdown"] is True

    def test_bad_extension(self, api):
        client, _ = api
        assert self._post(client, "a.docx", b"abc").status_code == 400

    def test_empty(self, api):
        client, _ = api
        assert self._post(client, "a.txt", b"").status_code == 400
        assert self._post(client, "a.md", b"# \n\n---\n").status_code == 400

    def test_too_long(self, api):
        client, _ = api
        assert self._post(client, "a.txt", ("あ" * MAX_TEXT_CHARS).encode()).status_code == 200
        r = self._post(client, "a.txt", ("あ" * (MAX_TEXT_CHARS + 1)).encode())
        assert r.status_code == 400
        assert "20,000" in r.json()["detail"]

    def test_binary(self, api):
        client, _ = api
        assert self._post(client, "a.txt", b"\x00\x01\x02abc").status_code == 400


# ---- 4. おまかせの上限 ----


class TestAutoLimit:
    def test_constants(self):
        assert AUTO_MAX_MINUTES == 60
        assert auto_max_minutes("vertex") == 60
        assert auto_max_minutes("aistudio") == 60

    def test_local(self):
        # 2026-11-22（第3弾）で 1 字 1 トークンの見込み・出力 20,480・扱える量 32,768 に変えた
        assert DEFAULT_MAX_TOKENS == 20480 and DEFAULT_N_CTX == 32768
        assert auto_max_minutes("local") == 60
        assert auto_max_minutes("local", max_tokens=6144, n_ctx=32768) == 20
        assert auto_max_minutes("local", max_tokens=10**9, n_ctx=10**9) == 60
        assert auto_max_minutes("local", max_tokens=10, n_ctx=20) == 1

    def test_provider(self):
        local = FakeScriptProvider(backend="local")
        local.llm = SimpleNamespace(max_tokens=6144, n_ctx=32768)
        assert provider_auto_max_minutes(local) == 20
        assert provider_auto_max_minutes(FakeScriptProvider(backend="local")) == 60
        assert provider_auto_max_minutes(FakeScriptProvider(backend="vertex")) == 60

    def test_prompt_google(self):
        p = FakeScriptProvider(
            lambda prompt, n: [{"title": "a", "bullets": [], "narration": "原稿。"}], backend="vertex"
        )
        generate_scenes(p, kind="text", text="本文", target_minutes=None)
        assert "最大 60 分" in p.calls[0]["prompt"]
        assert "18,000" in p.calls[0]["prompt"]

    def test_prompt_local(self):
        p = FakeScriptProvider(
            lambda prompt, n: [{"title": "a", "bullets": [], "narration": "原稿。"}], backend="local"
        )
        generate_scenes(p, kind="text", text="本文", target_minutes=None)
        assert "最大 60 分" in p.calls[0]["prompt"]

    def test_google_max_output_tokens(self):
        fake = FakeClient(lambda prompt, n: [{"a": 1}])
        GoogleScriptProvider(fake, "gemini-3.8-flash").generate_json("p", {"type": "array"})
        assert fake.calls[0]["config"].max_output_tokens == 65536
        # 出力の上限が小さい古いモデルには指定しない（大きすぎる値は 400 になる）
        GoogleScriptProvider(fake, "gemini-2.0-flash").generate_json("p", {"type": "array"})
        assert fake.calls[1]["config"].max_output_tokens is None

    @pytest.mark.parametrize(
        ("model", "want"),
        [
            ("gemini-2.5-flash", 65536),
            ("gemini-2.5-pro", 65536),
            ("gemini-3-flash-preview", 65536),
            ("publishers/google/models/gemini-3.8-flash", 65536),
            ("gemini-2.0-flash", None),
            ("gemini-1.5-pro", None),
            ("my-tuned-model", None),
        ],
    )
    def test_max_output_tokens_for(self, model, want):
        assert max_output_tokens_for(model) == want

    def test_health(self, api):
        client, _ = api
        assert client.get("/api/health").json()["auto_max_minutes"] == 60

    def _project(self, chars, backend="vertex"):
        return Project(
            id="abc",
            title="t",
            created_at="2026-01-01T00:00:00+00:00",
            input=ProjectInput(kind="text", target_minutes=None),
            voice=Voice(name="Kore"),
            scenes=[Scene(index=0, narration="あ" * chars)],
            ai=ProjectAI(script_backend=backend),
        )

    def test_length_warning(self):
        assert length_warning(self._project(4500)) is None
        msg = length_warning(self._project(18001))
        assert msg and "60 分" in msg
        # ローカルも 60 分まで（2026-11-22 の第3弾で 10 分から変えた）
        msg = length_warning(self._project(18001, backend="local"))
        assert msg and "60 分" in msg
        assert length_warning(self._project(17000, backend="local")) is None

    def test_minutes_range_unchanged(self, api):
        client, _ = api
        pid = _create_script(client)
        assert client.post(f"/api/projects/{pid}/script", json={"target_minutes": 11}).status_code == 400


# ---- 6. 音声の作り直し ----


class TestTTSReuse:
    def test_only_changed_sentence(self, api):
        client, providers = api
        pid = _create_script(client)
        p = _render(client, pid)
        assert p["status"] == "done", p["error"]
        assert len(providers.tts_provider.texts) == 4
        providers.tts_provider.texts.clear()
        r = client.put(
            f"/api/projects/{pid}/scenes",
            json=_scenes_payload(p, s1={"narration": "三文目を直しました。四文目です。"}),
        )
        assert r.status_code == 200, r.text
        p = _render(client, pid)
        assert p["status"] == "done", p["error"]
        assert [t[0] for t in providers.tts_provider.texts] == ["三文目を直しました。"]

    def test_subtitle_only(self, api):
        client, providers = api
        pid = _create_script(client)
        p = _render(client, pid)
        providers.tts_provider.texts.clear()
        r = client.put(f"/api/projects/{pid}/scenes", json=_scenes_payload(p, s0={"subtitle": "字幕だけ"}))
        assert r.status_code == 200
        p = _render(client, pid)
        assert p["status"] == "done", p["error"]
        assert providers.tts_provider.texts == []

    def test_progress_breakdown(self, api, monkeypatch):
        client, _ = api
        pid = _create_script(client)
        p = _render(client, pid)
        client.put(
            f"/api/projects/{pid}/scenes",
            json=_scenes_payload(p, s1={"narration": "三文目を直しました。四文目です。"}),
        )
        steps = []
        original = ProjectStore.save

        def save(self, project):
            if project.progress is not None:
                steps.append((project.progress.step, project.progress.done, project.progress.total))
            original(self, project)

        monkeypatch.setattr(ProjectStore, "save", save)
        assert _render(client, pid)["status"] == "done"
        audio = [s for s in steps if s[0].startswith("音声を作成しています")]
        assert audio, steps
        assert all("作り直し 1 文" in s[0] and "前回の音声を使う 3 文" in s[0] for s in audio), audio
        assert all(s[2] == 1 for s in audio)
        assert audio[-1][1] == 1

    def test_plan_unit(self, tmp_path):
        project = Project(
            id="abc",
            title="t",
            created_at="2026-01-01T00:00:00+00:00",
            input=ProjectInput(kind="text"),
            voice=Voice(name="Kore", speed="normal"),
            scenes=[
                Scene(index=0, narration="一文目です。二文目です。"),
                Scene(index=1, narration=""),
                Scene(index=2, narration="三文目です。"),
            ],
        )
        (tmp_path / "audio").mkdir()
        key = tts_cache_key("一文目です。", "Kore", "normal", "gemini:m")
        (tmp_path / "audio" / f"{key}.wav").write_bytes(b"x")
        plan = plan_tts(project, tmp_path, "gemini:m")
        assert (plan.synth, plan.reused, plan.scenes) == (2, 1, [1, 3])
        # モデルが変わると全部作り直す
        plan = plan_tts(project, tmp_path, "voicevox:x")
        assert (plan.synth, plan.reused, plan.scenes) == (3, 0, [1, 3])

    def test_plan_api(self, api):
        client, _ = api
        pid = _create_script(client)
        r = client.post(f"/api/projects/{pid}/tts-plan", json={})
        assert r.status_code == 200, r.text
        assert r.json() == {"synth": 4, "reused": 0, "scenes": [1, 2]}
        p = _render(client, pid)
        assert client.post(f"/api/projects/{pid}/tts-plan", json={}).json() == {
            "synth": 0,
            "reused": 4,
            "scenes": [],
        }
        body = {
            "scenes": [
                {"index": 0, "narration": p["scenes"][0]["narration"]},
                {"index": 1, "narration": "新しい文です。"},
            ]
        }
        assert client.post(f"/api/projects/{pid}/tts-plan", json=body).json() == {
            "synth": 1,
            "reused": 2,
            "scenes": [2],
        }
        # 話す速さを変えると全部作り直す
        body = {"speed": "fast"}
        assert client.post(f"/api/projects/{pid}/tts-plan", json=body).json()["synth"] == 4
        # 保存前の内容で計算するだけで、保存はしない
        assert (
            client.get(f"/api/projects/{pid}").json()["scenes"][1]["narration"] == "三文目です。四文目です。"
        )

    def test_cleanup_stale_audio(self, api):
        client, _ = api
        pid = _create_script(client)
        audio = client.app.state.store.dir(pid) / "audio"
        audio.mkdir(parents=True, exist_ok=True)
        (audio / "stale.wav").write_bytes(b"old")
        p = _render(client, pid)
        assert p["status"] == "done", p["error"]
        assert not (audio / "stale.wav").exists()
        used = {Path(s2["audio_file"]).name for s in p["scenes"] for s2 in s["sentences"]}
        assert {f.name for f in audio.glob("*.wav")} == used
        # 直した後は、使わなくなった前の音声が片付く
        client.put(f"/api/projects/{pid}/scenes", json=_scenes_payload(p, s1={"narration": "新しい文です。"}))
        p = _render(client, pid)
        used = {Path(s2["audio_file"]).name for s in p["scenes"] for s2 in s["sentences"]}
        assert {f.name for f in audio.glob("*.wav")} == used
        assert len(used) == 3

    def test_no_cleanup_on_failure(self, api):
        client, providers = api
        pid = _create_script(client)
        audio = client.app.state.store.dir(pid) / "audio"
        audio.mkdir(parents=True, exist_ok=True)
        (audio / "stale.wav").write_bytes(b"old")

        def fail(text, voice, speed):
            raise AIError("合成できない")

        providers.tts_provider.synthesize = fail
        p = _render(client, pid)
        assert p["status"] == "failed"
        assert (audio / "stale.wav").exists()


# ---- 5. 置換した内容の保存 ----


def test_replaced_narration_keeps_subtitle(api):
    client, providers = api
    pid = _create_script(client, text="AIの話です。")
    p = client.get(f"/api/projects/{pid}").json()
    body = _scenes_payload(p, s0={"narration": "エーアイの話です。", "subtitle": "AIの話です。"})
    r = client.put(f"/api/projects/{pid}/scenes", json=body)
    assert r.status_code == 200, r.text
    saved = r.json()["scenes"][0]
    assert saved["narration"] == "エーアイの話です。"
    assert saved["subtitle"] == "AIの話です。"
    p = _render(client, pid)
    assert p["status"] == "done", p["error"]
    assert [t[0] for t in providers.tts_provider.texts] == ["エーアイの話です。"]
    ass = (client.app.state.store.dir(pid) / "work" / "subtitles.ass").read_text(encoding="utf-8")
    assert "AIの話です。" in ass
    assert "エーアイ" not in ass


def test_text_response_helper_is_used():
    # conftest の text_response をそのまま使えること（FakeClient の応答の形）
    assert text_response([1]).text == "[1]"
