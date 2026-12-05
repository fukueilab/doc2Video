"""AI の接続先（Vertex AI / Google AI Studio / この PC の中）の切り替えのテスト。

対象: AI 設定の保存、環境変数からの初期値、接続先ごとの genai.Client、モデル一覧、プロバイダの組み立て、
ローカル LLM（llama-cpp-python をフェイクにする）、VOICEVOX Nemo（HTTP とプロセスをフェイクにする）、
パイプライン（ローカルの PDF・音声キャッシュ・声の確認）、API。

新しいモジュールはまだ無いことがあるので、各テストの中で import する（収集時に全体が止まらないように）。
"""

from __future__ import annotations

import json
import logging
import sys
import urllib.error
import urllib.parse
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import (
    FakeClient,
    FakeLLM,
    FakeProviders,
    FakeScriptProvider,
    FakeTTSProvider,
    FakeVoicevoxEngine,
    make_wav,
)
from fastapi.testclient import TestClient

from doc2video.config import Settings, load_settings
from doc2video.errors import AIError, InputError
from doc2video.settings_store import AppSettings, SettingsStore

MODEL = "gemini-test"


def _gguf(path: Path, size: int = 16) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"GGUF" + b"\0" * (size - 4))
    return path


# ---- settings_store: AI 設定 ----


class TestAiSettingsStore:
    def test_defaults_without_env(self, tmp_path):
        s = SettingsStore(tmp_path).load()
        assert s.script_backend == "vertex"
        assert s.tts_backend == "vertex"
        assert s.gcp_location == "global"
        assert s.aistudio_api_key == ""
        assert s.text_model == "gemini-3.8-flash"
        assert s.tts_model == "gemini-3.8-flash-tts"
        assert s.local_model_dirs == ["data/models"]
        assert s.local_model_file == ""
        assert s.voicevox_url == "http://127.0.0.1:50121"
        assert s.voicevox_style_id is None

    def test_save_and_reload(self, tmp_path):
        store = SettingsStore(tmp_path)
        # 選んだモデルのファイルは実在する .gguf でなければならない（2026-11-21 の改善）
        model = tmp_path / "models" / "a.gguf"
        model.parent.mkdir()
        model.write_bytes(b"0")
        store.update(
            {
                "script_backend": "local",
                "tts_backend": "local",
                "gcp_project": "proj",
                "gcp_location": "us-central1",
                "text_model": "gemini-x",
                "tts_model": "gemini-x-tts",
                "local_model_dirs": [str(model.parent), "  ", "D:/llm"],
                "local_model_file": str(model),
                "voicevox_url": "http://127.0.0.1:20202",
                "voicevox_exe": "C:/voicevox/run.exe",
                "voicevox_style_id": 888753760,
            }
        )
        s = SettingsStore(tmp_path).load()
        assert (s.script_backend, s.tts_backend) == ("local", "local")
        assert (s.gcp_project, s.gcp_location) == ("proj", "us-central1")
        assert (s.text_model, s.tts_model) == ("gemini-x", "gemini-x-tts")
        assert s.local_model_dirs == [str(model.parent), "D:/llm"]  # 空白の要素は除く
        assert s.local_model_file == str(model)
        assert s.voicevox_url == "http://127.0.0.1:20202"
        assert s.voicevox_exe == "C:/voicevox/run.exe"
        assert s.voicevox_style_id == 888753760

    def test_env_defaults_are_initial_values(self, tmp_path):
        defaults = {
            "script_backend": "aistudio",
            "tts_backend": "aistudio",
            "aistudio_api_key": "env-key",
            "text_model": "env-text",
            "gcp_project": "env-proj",
        }
        s = SettingsStore(tmp_path, defaults=defaults).load()
        assert s.script_backend == "aistudio"
        assert s.aistudio_api_key == "env-key"
        assert s.text_model == "env-text"
        assert s.gcp_project == "env-proj"

    def test_saved_values_override_env_defaults(self, tmp_path):
        # AI 設定の追加前に保存された settings.json（一部のキーしか無い）を想定する
        (tmp_path / "settings.json").write_text(
            json.dumps({"text_model": "saved-text", "subtitle_line_chars": 20}), encoding="utf-8"
        )
        s = SettingsStore(tmp_path, defaults={"text_model": "env-text", "gcp_project": "env-proj"}).load()
        assert s.text_model == "saved-text"
        # settings.json に無いキーは環境変数の値が効く
        assert s.gcp_project == "env-proj"
        assert s.subtitle_line_chars == 20

    def test_public_settings_hides_api_key(self):
        from doc2video.settings_store import public_settings

        d = public_settings(AppSettings(aistudio_api_key="secret-key"))
        assert "aistudio_api_key" not in d
        assert d["aistudio_api_key_set"] is True
        assert "secret-key" not in json.dumps(d)
        assert public_settings(AppSettings())["aistudio_api_key_set"] is False
        assert d["script_backend"] == "vertex"

    @pytest.mark.parametrize("key", ["script_backend", "tts_backend"])
    def test_aistudio_without_api_key_rejected(self, tmp_path, key):
        store = SettingsStore(tmp_path)
        with pytest.raises(InputError, match="API キー"):
            store.update({key: "aistudio"})
        assert getattr(SettingsStore(tmp_path).load(), key) == "vertex"

    def test_empty_api_key_does_not_overwrite(self, tmp_path):
        store = SettingsStore(tmp_path)
        store.update({"aistudio_api_key": "k1"})
        store.update({"aistudio_api_key": "", "script_backend": "aistudio"})
        assert store.load().aistudio_api_key == "k1"
        store.update({"tts_backend": "aistudio"})
        assert store.load().aistudio_api_key == "k1"
        store.update({"aistudio_api_key": "k2"})
        assert store.load().aistudio_api_key == "k2"

    def test_api_key_from_env_default_allows_aistudio(self, tmp_path):
        store = SettingsStore(tmp_path, defaults={"aistudio_api_key": "env-key"})
        assert store.update({"script_backend": "aistudio"}).script_backend == "aistudio"

    @pytest.mark.parametrize(
        "patch",
        [
            {"script_backend": "openai"},
            {"tts_backend": ""},
            {"text_model": ""},
            {"tts_model": ""},
            {"voicevox_url": "ftp://127.0.0.1:50121"},
            {"voicevox_url": "127.0.0.1:50121"},
            {"no_such_key": 1},
        ],
    )
    def test_invalid_ai_settings(self, tmp_path, patch):
        with pytest.raises(InputError):
            SettingsStore(tmp_path).update(patch)

    def test_https_voicevox_url_ok(self, tmp_path):
        assert SettingsStore(tmp_path).update({"voicevox_url": "https://voicevox.example"}).voicevox_url == (
            "https://voicevox.example"
        )


class TestSettingsPreview:
    def test_preview_does_not_save(self, tmp_path):
        store = SettingsStore(tmp_path)
        store.update({"subtitle_bg_opacity": 40})
        before = store.path.read_bytes()
        s = store.preview({"subtitle_bg_opacity": 0, "subtitle_line_chars": 30, "subtitle_font_size": 70})
        assert isinstance(s, AppSettings)
        assert (s.subtitle_bg_opacity, s.subtitle_line_chars, s.subtitle_font_size) == (0, 30, 70)
        assert store.path.read_bytes() == before
        assert store.load().subtitle_bg_opacity == 40

    def test_preview_merges_saved_values(self, tmp_path):
        store = SettingsStore(tmp_path)
        store.update({"subtitle_bg_color": "#112233"})
        s = store.preview({"cover_bg_color": "#FF0000"})
        assert s.subtitle_bg_color == "#112233"
        assert s.cover_bg_color == "#FF0000"

    def test_preview_without_saved_file_writes_nothing(self, tmp_path):
        store = SettingsStore(tmp_path)
        store.preview({"subtitle_font_size": 70})
        assert not store.path.exists()

    @pytest.mark.parametrize(
        "patch",
        [
            {"subtitle_font_size": 200},
            {"subtitle_line_chars": 5},
            {"subtitle_bg_opacity": 101},
            {"subtitle_bg_color": "blue"},
            {"cover_bg_color": "#12345"},
            {"subtitle_font": "C:/no/such/font.ttf#0"},
            {"script_backend": "local"},  # 字幕と表紙以外のキーは受け付けない
            {"bgm_volume": 10},
        ],
    )
    def test_preview_invalid(self, tmp_path, patch):
        with pytest.raises(InputError):
            SettingsStore(tmp_path).preview(patch)


# ---- config ----


class TestConfig:
    def test_local_backend_accepted(self):
        assert load_settings({"D2V_AI_BACKEND": "local"}).ai_backend == "local"

    def test_unknown_backend_rejected(self):
        with pytest.raises(ValueError):
            load_settings({"D2V_AI_BACKEND": "openai"})

    def test_ai_defaults(self):
        from doc2video.ai import voicevox
        from doc2video.config import ai_defaults

        s = Settings(ai_backend="aistudio", project=None, location="asia-northeast1", api_key="k")
        d = ai_defaults(s)
        assert d["script_backend"] == "aistudio"
        assert d["tts_backend"] == "aistudio"
        assert d["gcp_project"] == ""
        assert d["gcp_location"] == "asia-northeast1"
        assert d["aistudio_api_key"] == "k"
        assert d["text_model"] == s.text_model
        assert d["tts_model"] == s.tts_model
        assert d["voicevox_exe"] == voicevox.default_exe()
        # そのまま AppSettings になる
        assert AppSettings(**d).script_backend == "aistudio"

    def test_ai_defaults_no_key_and_project(self):
        from doc2video.config import ai_defaults

        d = ai_defaults(Settings(ai_backend="vertex", project="p1", api_key=None))
        assert d["aistudio_api_key"] == ""
        assert d["gcp_project"] == "p1"

    def test_settings_store_for_uses_env_defaults(self, tmp_path):
        from doc2video.pipeline import settings_store_for

        s = Settings(
            ai_backend="aistudio",
            api_key="k",
            text_model="env-model",
            data_dir=tmp_path / "data" / "projects",
        )
        loaded = settings_store_for(s).load()
        assert loaded.script_backend == "aistudio"
        assert loaded.tts_backend == "aistudio"
        assert loaded.text_model == "env-model"
        assert loaded.aistudio_api_key == "k"


# ---- ai/client ----


class TestGetClient:
    def _capture(self, monkeypatch):
        from doc2video.ai import client as client_mod

        captured: dict = {}
        monkeypatch.setattr(client_mod.genai, "Client", lambda **kw: captured.update(kw) or "C")
        return client_mod, captured

    def test_vertex(self, monkeypatch):
        client_mod, captured = self._capture(monkeypatch)
        app = AppSettings(gcp_project="p1", gcp_location="us-central1")
        assert client_mod.get_client("vertex", app) == "C"
        assert captured["vertexai"] is True
        assert captured["project"] == "p1"
        assert captured["location"] == "us-central1"
        assert "api_key" not in captured
        assert "http_options" in captured

    def test_vertex_without_project(self, monkeypatch):
        client_mod, captured = self._capture(monkeypatch)
        client_mod.get_client("vertex", AppSettings())
        assert "project" not in captured
        assert captured["location"] == "global"

    def test_aistudio(self, monkeypatch):
        client_mod, captured = self._capture(monkeypatch)
        client_mod.get_client("aistudio", AppSettings(aistudio_api_key="k"))
        assert captured["api_key"] == "k"
        assert not captured.get("vertexai")
        assert captured["http_options"].api_version == "v1beta"

    def test_aistudio_without_key(self, monkeypatch):
        client_mod, captured = self._capture(monkeypatch)
        with pytest.raises(AIError):
            client_mod.get_client("aistudio", AppSettings())
        assert captured == {}

    @pytest.mark.parametrize("backend", ["local", "openai", ""])
    def test_other_backend(self, monkeypatch, backend):
        client_mod, _ = self._capture(monkeypatch)
        with pytest.raises(ValueError):
            client_mod.get_client(backend, AppSettings(aistudio_api_key="k"))


def _model(name, actions=None):
    if actions is None:
        return SimpleNamespace(name=name)
    return SimpleNamespace(name=name, supported_actions=actions)


MODEL_LIST = [
    _model("publishers/google/models/gemini-3.8-flash"),
    _model("models/gemini-3.8-flash"),  # 重複
    _model("models/gemini-3.8-pro", ["generateContent", "countTokens"]),
    _model("models/gemini-3.8-flash-tts", ["generateContent"]),
    _model("publishers/google/models/gemini-3.8-pro-tts"),
    _model("models/gemini-embedding-001", ["embedContent"]),
    _model("models/gemini-3.8-flash-image"),
    _model("models/gemini-live-3.8-flash"),
    _model("models/gemini-3.8-flash-native-audio"),
    _model("models/gemini-nogen", ["countTokens"]),
    _model("models/imagen-4.0-generate"),
    _model("models/aqa"),
]


class TestListModels:
    def test_script_models(self):
        from doc2video.ai.client import list_models

        c = FakeClient()
        c.model_list = MODEL_LIST
        assert list_models(c, "script") == ["gemini-3.8-flash", "gemini-3.8-pro"]

    def test_tts_models(self):
        from doc2video.ai.client import list_models

        c = FakeClient()
        c.model_list = MODEL_LIST
        assert list_models(c, "tts") == ["gemini-3.8-flash-tts", "gemini-3.8-pro-tts"]

    def test_bad_target(self):
        from doc2video.ai.client import list_models

        c = FakeClient()
        c.model_list = MODEL_LIST
        with pytest.raises(ValueError):
            list_models(c, "image")


# ---- providers ----


class TestGoogleScriptProvider:
    def test_generate_json_config(self):
        from google.genai import types

        from doc2video.ai.providers import GoogleScriptProvider

        c = FakeClient(lambda p, n: {"a": 1})
        p = GoogleScriptProvider(c, MODEL)
        assert (p.backend, p.model, p.supports_pdf) == ("vertex", MODEL, True)
        schema = {"type": "object"}
        out = p.generate_json("プロンプト", schema, system="システム")
        assert json.loads(out) == {"a": 1}
        call = c.calls[0]
        assert call["model"] == MODEL
        assert call["contents"] == "プロンプト"
        cfg = call["config"]
        assert cfg.response_mime_type == "application/json"
        assert cfg.response_json_schema == schema
        assert cfg.system_instruction == "システム"
        assert cfg.temperature == 0.7
        # PDF を渡すと Part と一緒に送る
        p.generate_json("PDF の説明", schema, pdf=b"%PDF-fake")
        contents = c.calls[1]["contents"]
        assert isinstance(contents, list) and isinstance(contents[0], types.Part)
        assert contents[-1] == "PDF の説明"
        # strict は受け取るだけで、いつも構造化出力（制限あり）
        p.generate_json("p", schema, strict=True)
        assert c.calls[2]["config"].response_json_schema == schema

    def test_backend_label(self):
        from doc2video.ai.providers import GoogleScriptProvider

        assert GoogleScriptProvider(FakeClient(), MODEL, backend="aistudio").backend == "aistudio"

    def test_retries_transient_error(self):
        from doc2video.ai.providers import GoogleScriptProvider

        def handler(prompt, n):
            if n == 1:
                return RuntimeError("Server disconnected without sending a response.")
            return {"ok": True}

        c = FakeClient(handler)
        assert json.loads(GoogleScriptProvider(c, MODEL).generate_json("p", {})) == {"ok": True}
        assert c.text_calls == 2

    def test_empty_text_is_error(self):
        from doc2video.ai.providers import GoogleScriptProvider

        c = FakeClient()
        c.models.generate_content = lambda **kw: SimpleNamespace(text="", candidates=[], prompt_feedback=None)
        with pytest.raises(AIError):
            GoogleScriptProvider(c, MODEL).generate_json("p", {})


class TestLocalScriptProvider:
    def test_passes_through(self, tmp_path):
        from doc2video.ai.providers import LocalScriptProvider

        llm = FakeLLM(tmp_path / "gemma.gguf", ['{"title": "T"}'])
        p = LocalScriptProvider(llm)
        assert (p.backend, p.supports_pdf) == ("local", False)
        assert p.model == "gemma.gguf"
        assert json.loads(p.generate_json("プロンプト", {"type": "object"}, system="sys")) == {"title": "T"}
        assert llm.calls[0] == {"prompt": "プロンプト", "schema": {"type": "object"}, "system": "sys"}

    def test_retries_once_on_bad_json(self, tmp_path):
        from doc2video.ai.providers import LocalScriptProvider

        llm = FakeLLM(tmp_path / "m.gguf", ["これは JSON ではない", '[{"a": 1}]'])
        assert json.loads(LocalScriptProvider(llm).generate_json("p", {})) == [{"a": 1}]
        assert len(llm.calls) == 2

    def test_bad_json_everywhere_fails(self, tmp_path):
        from doc2video.ai.providers import LocalScriptProvider

        llm = FakeLLM(tmp_path / "m.gguf", ["{壊れた", "まだ壊れている", "制限ありでも壊れた"])
        with pytest.raises(AIError, match="より大きいモデル"):
            LocalScriptProvider(llm).generate_json("p", {})
        assert len(llm.calls) == 3
        assert [c.get("strict", False) for c in llm.calls] == [False, False, True]

    def test_first_ok_calls_once_without_strict(self, tmp_path):
        from doc2video.ai.providers import LocalScriptProvider

        llm = FakeLLM(tmp_path / "m.gguf", ['```json\n[{"a": 1}]\n```'])
        assert json.loads(LocalScriptProvider(llm).generate_json("p", {})) == [{"a": 1}]
        assert len(llm.calls) == 1
        assert "strict" not in llm.calls[0]

    def test_third_attempt_is_strict(self, tmp_path, caplog):
        from doc2video.ai.providers import LocalScriptProvider

        llm = FakeLLM(tmp_path / "m.gguf", ["{壊れた", "まだ壊れている", '{"ok": true}'])
        with caplog.at_level(logging.WARNING, logger="doc2video"):
            out = LocalScriptProvider(llm).generate_json("p", {})
        assert json.loads(out) == {"ok": True}
        assert [c.get("strict", False) for c in llm.calls] == [False, False, True]
        assert "制限ありで）書き直します" in caplog.text

    def test_strict_requested_goes_straight_to_strict(self, tmp_path):
        from doc2video.ai.providers import LocalScriptProvider

        llm = FakeLLM(tmp_path / "m.gguf", ['[{"a": 1}]'])
        LocalScriptProvider(llm).generate_json("p", {}, strict=True)
        assert [c.get("strict", False) for c in llm.calls] == [True]

    def test_strict_requested_retries_once(self, tmp_path):
        from doc2video.ai.providers import LocalScriptProvider

        llm = FakeLLM(tmp_path / "m.gguf", ['[{"a": 1', '[{"a": 1}]'])  # 1 回目は途中で切れた
        assert json.loads(LocalScriptProvider(llm).generate_json("p", {}, strict=True)) == [{"a": 1}]
        assert [c.get("strict", False) for c in llm.calls] == [True, True]

    def test_pdf_not_accepted(self, tmp_path):
        from doc2video.ai.providers import LocalScriptProvider

        llm = FakeLLM(tmp_path / "m.gguf")
        with pytest.raises(ValueError):
            LocalScriptProvider(llm).generate_json("p", {}, pdf=b"%PDF")
        assert llm.calls == []

    def test_scene_drafts_from_local(self, tmp_path):
        """ローカル LLM の JSON から SceneDraft が作られる。"""
        from doc2video.ai.providers import LocalScriptProvider
        from doc2video.ai.script import SceneDraft, generate_scenes

        out = json.dumps([{"title": "見出し", "bullets": ["a"], "narration": "ローカルの原稿です。"}])
        llm = FakeLLM(tmp_path / "m.gguf", [out])
        scenes = generate_scenes(LocalScriptProvider(llm), kind="text", text="本文")
        assert isinstance(scenes[0], SceneDraft)
        assert scenes[0].narration == "ローカルの原稿です。"
        assert llm.calls[0]["schema"]["type"] == "array"


class TestScriptWithoutPdfSupport:
    def test_pdf_uses_page_texts(self):
        from doc2video.ai.script import generate_scenes

        p = FakeScriptProvider(
            lambda prompt, n: [{"page": 1, "narration": "一"}, {"page": 2, "narration": "二"}]
        )
        scenes = generate_scenes(
            p, kind="pdf", pdf_bytes=b"%PDF", page_count=2, page_texts=["最初のページ", "次のページ"]
        )
        assert [s.narration for s in scenes] == ["一", "二"]
        prompt = p.calls[0]["prompt"]
        assert "## 1 ページ目\n最初のページ" in prompt
        assert "## 2 ページ目\n次のページ" in prompt
        assert p.calls[0]["pdf"] is None

    def test_pdf_without_page_texts_is_value_error(self):
        from doc2video.ai.script import generate_scenes

        p = FakeScriptProvider(lambda prompt, n: [])
        with pytest.raises(ValueError):
            generate_scenes(p, kind="pdf", pdf_bytes=b"%PDF", page_count=2)

    def test_pdf_supported_provider_gets_pdf(self):
        from doc2video.ai.script import generate_scenes

        p = FakeScriptProvider(lambda prompt, n: [{"page": 1, "narration": "一"}], supports_pdf=True)
        generate_scenes(p, kind="pdf", pdf_bytes=b"%PDF-x", page_count=1)
        assert p.calls[0]["pdf"] == b"%PDF-x"

    def test_cover_from_text(self):
        from doc2video.ai.script import generate_cover

        p = FakeScriptProvider(lambda prompt, n: {"title": "表題", "subtitle": "副", "intro": "紹介"})
        cover = generate_cover(p, text="ページの文字", fallback_title="F")
        assert cover.title == "表題"
        assert "ページの文字" in p.calls[0]["prompt"]
        assert p.calls[0]["pdf"] is None


class TestGeminiTTSProvider:
    def test_voices_and_synthesize(self):
        from doc2video.ai import tts
        from doc2video.ai.providers import GeminiTTSProvider

        c = FakeClient(tts_seconds=0.3)
        p = GeminiTTSProvider(c, "tts-model", backend="aistudio")
        assert (p.backend, p.engine, p.model) == ("aistudio", "gemini", "tts-model")
        names = [v["name"] for v in p.list_voices()]
        assert names == [v["name"] for v in tts.list_voices()]
        assert all("label" in v for v in p.list_voices())
        assert p.has_voice("Kore") and not p.has_voice("Nobody")
        assert p.default_voice() == "Kore"
        assert p.cache_model() == "gemini:tts-model"
        wav = p.synthesize("こんにちは。", "Kore", "normal")
        assert tts.wav_duration(wav) == pytest.approx(0.3, abs=0.01)
        assert c.calls[0]["model"] == "tts-model"


class TestVoicevoxTTSProvider:
    def test_voices_and_synthesize(self):
        from doc2video.ai.providers import VoicevoxTTSProvider

        engine = FakeVoicevoxEngine()
        p = VoicevoxTTSProvider(engine)
        assert (p.backend, p.engine, p.model) == ("local", "voicevox", "voicevox-nemo")
        assert p.list_voices()[0] == {"name": "888753760", "label": "Anneli / ノーマル"}
        assert len(p.list_voices()) == 2
        assert p.has_voice("888753761")
        assert not p.has_voice("Kore")
        assert p.default_voice() in {"888753760", "888753761"}
        assert p.cache_model() == "voicevox:voicevox-nemo"
        wav = p.synthesize("文です。", "888753761", "fast")
        assert wav[:4] == b"RIFF"
        assert engine.synth_calls == [("文です。", 888753761, "fast")]


class _Setup:
    """Providers を組み立てるための設定とフェイクの工場。"""

    def __init__(self, tmp_path: Path, **app_kw) -> None:
        self.models_dir = tmp_path / "models"
        self.gguf = _gguf(self.models_dir / "gemma.gguf")
        kw = {"aistudio_api_key": "k", "local_model_dirs": [str(self.models_dir)]}
        kw.update(app_kw)
        self.app = AppSettings(**kw)
        self.clients: dict[str, FakeClient] = {}
        self.client_calls: list[str] = []
        self.llms: list[FakeLLM] = []
        self.voicevox: list[FakeVoicevoxEngine] = []

    def load_app(self) -> AppSettings:
        return self.app

    def client_factory(self, backend: str) -> FakeClient:
        self.client_calls.append(backend)
        return self.clients.setdefault(backend, FakeClient(lambda p, n: {"from": backend}))

    def llm_factory(self, path: Path) -> FakeLLM:
        llm = FakeLLM(path, ['{"from": "local"}'])
        self.llms.append(llm)
        return llm

    def voicevox_factory(self, url: str, exe: str) -> FakeVoicevoxEngine:
        engine = FakeVoicevoxEngine(url, exe)
        self.voicevox.append(engine)
        return engine

    def providers(self):
        from doc2video.ai.providers import Providers

        return Providers(
            self.load_app,
            client_factory=self.client_factory,
            llm_factory=self.llm_factory,
            voicevox_factory=self.voicevox_factory,
        )


class TestProviders:
    @pytest.mark.parametrize(
        "script_backend,tts_backend",
        [
            ("vertex", "vertex"),
            ("vertex", "aistudio"),
            ("aistudio", "vertex"),
            ("local", "vertex"),
            ("vertex", "local"),
            ("local", "local"),
        ],
    )
    def test_combinations(self, tmp_path, script_backend, tts_backend):
        from doc2video.ai.providers import (
            GeminiTTSProvider,
            GoogleScriptProvider,
            LocalScriptProvider,
            VoicevoxTTSProvider,
        )

        setup = _Setup(tmp_path, script_backend=script_backend, tts_backend=tts_backend)
        providers = setup.providers()
        script = providers.script()
        tts = providers.tts()
        assert script.backend == script_backend
        assert tts.backend == tts_backend
        if script_backend == "local":
            assert isinstance(script, LocalScriptProvider)
            assert script.supports_pdf is False
        else:
            assert isinstance(script, GoogleScriptProvider)
            assert script.model == setup.app.text_model
            assert script.supports_pdf is True
        if tts_backend == "local":
            assert isinstance(tts, VoicevoxTTSProvider)
            assert tts.engine == "voicevox"
        else:
            assert isinstance(tts, GeminiTTSProvider)
            assert tts.model == setup.app.tts_model
            # Gemini TTS は声の一覧に接続が要らないため、クライアントは合成のときに初めて作る
            assert tts.client is setup.clients[tts_backend]
        # ローカルだけのときは Google のクライアントを作らない
        google = {b for b in (script_backend, tts_backend) if b != "local"}
        assert set(setup.client_calls) == google

    def test_separate_clients_per_backend(self, tmp_path):
        setup = _Setup(tmp_path, script_backend="vertex", tts_backend="aistudio")
        providers = setup.providers()
        out = providers.script().generate_json("p", {})
        assert json.loads(out) == {"from": "vertex"}
        assert setup.clients["vertex"].text_calls == 1
        providers.tts().synthesize("文です。", "Kore", "normal")
        assert setup.clients["aistudio"].tts_texts
        assert not setup.clients["vertex"].tts_texts
        assert set(setup.client_calls) == {"vertex", "aistudio"}

    def test_settings_change_is_followed(self, tmp_path):
        setup = _Setup(tmp_path, script_backend="vertex", tts_backend="vertex")
        providers = setup.providers()
        assert providers.script().backend == "vertex"
        setup.app = setup.app.model_copy(update={"script_backend": "aistudio", "text_model": "m2"})
        script = providers.script()
        assert script.backend == "aistudio"
        assert script.model == "m2"

    def test_local_llm_reused_and_switched(self, tmp_path):
        setup = _Setup(tmp_path, script_backend="local")
        other = _gguf(setup.models_dir / "sub" / "other.gguf")
        providers = setup.providers()
        providers.script().generate_json("p", {})
        providers.script().generate_json("p", {})
        assert len(setup.llms) == 1
        assert setup.llms[0].model_path.name == "gemma.gguf"
        setup.app = setup.app.model_copy(update={"local_model_file": str(other)})
        providers.script()
        assert len(setup.llms) == 2
        assert setup.llms[1].model_path == other
        assert setup.llms[0].closed == 1
        providers.close()
        assert setup.llms[1].closed == 1

    def test_default_model_file_preferred(self, tmp_path):
        from doc2video.ai.local_llm import DEFAULT_MODEL_FILE

        setup = _Setup(tmp_path, script_backend="local")
        _gguf(setup.models_dir / DEFAULT_MODEL_FILE)
        setup.providers().script()
        assert setup.llms[0].model_path.name == DEFAULT_MODEL_FILE

    def test_no_gguf_is_error(self, tmp_path):
        empty = tmp_path / "empty_models"
        empty.mkdir()
        setup = _Setup(tmp_path, script_backend="local", local_model_dirs=[str(empty)])
        with pytest.raises(AIError, match="empty_models"):
            setup.providers().script()
        assert setup.llms == []

    def test_close_stops_voicevox(self, tmp_path):
        setup = _Setup(tmp_path, tts_backend="local")
        providers = setup.providers()
        providers.tts().list_voices()
        assert setup.voicevox
        providers.close()
        assert all(e.stopped >= 1 for e in setup.voicevox)

    def test_voicevox_factory_gets_url_and_exe(self, tmp_path):
        setup = _Setup(
            tmp_path, tts_backend="local", voicevox_url="http://127.0.0.1:20202", voicevox_exe="C:/x/run.exe"
        )
        setup.providers().tts().list_voices()
        assert (setup.voicevox[0].url, setup.voicevox[0].exe) == ("http://127.0.0.1:20202", "C:/x/run.exe")


# ---- ai/local_llm ----


class TestListGguf:
    def test_recursive_and_filters(self, tmp_path):
        from doc2video.ai.local_llm import list_gguf

        a = tmp_path / "a"
        b = tmp_path / "b"
        _gguf(a / "x.gguf", 20)
        _gguf(a / "sub" / "deep" / "y.gguf")
        _gguf(a / "mmproj-x.gguf")
        _gguf(a / "gemma-MMPROJ-F16.gguf")
        (a / "readme.txt").write_text("x", encoding="utf-8")
        _gguf(b / "z.gguf")
        items = list_gguf([a, str(b), tmp_path / "missing", a])
        assert [i["name"] for i in items] == ["x.gguf", "y.gguf", "z.gguf"]
        x = items[0]
        assert Path(x["path"]).is_absolute()
        assert Path(x["path"]) == (a / "x.gguf").resolve() or Path(x["path"]) == a / "x.gguf"
        assert x["size"] == 20
        assert Path(x["dir"]) == a
        assert Path(items[2]["dir"]) == b

    def test_empty(self, tmp_path):
        from doc2video.ai.local_llm import list_gguf

        assert list_gguf([]) == []
        assert list_gguf([tmp_path / "nothing"]) == []


class TestResolveModel:
    def test_order(self, tmp_path):
        from doc2video.ai.local_llm import DEFAULT_MODEL_FILE, resolve_model

        d = tmp_path / "m"
        first = _gguf(d / "a-first.gguf")
        chosen = _gguf(d / "chosen.gguf")
        assert Path(resolve_model([d], str(chosen))).name == "chosen.gguf"
        # 選んだファイルが無い → 先頭
        assert Path(resolve_model([d], str(d / "gone.gguf"))).name == first.name
        assert Path(resolve_model([d], "")).name == first.name
        # 既定名があれば先頭より優先
        _gguf(d / "sub" / DEFAULT_MODEL_FILE)
        assert Path(resolve_model([d], "")).name == DEFAULT_MODEL_FILE
        assert Path(resolve_model([d], str(chosen))).name == "chosen.gguf"

    def test_none(self, tmp_path):
        from doc2video.ai.local_llm import resolve_model

        assert resolve_model([tmp_path / "nothing"], "") is None


# llama-cpp-python 0.3.36 の Llama.create_chat_completion が受け付ける引数（stopping_criteria は無い）
LLAMA_CHAT_PARAMS = frozenset(
    "messages functions function_call tools tool_choice temperature top_p top_k min_p typical_p stream "
    "stop seed response_format max_tokens presence_penalty frequency_penalty repeat_penalty tfs_z "
    "mirostat_mode mirostat_tau mirostat_eta model logits_processor grammar logit_bias logprobs "
    "top_logprobs".split()
)


def fake_stream(content: str, usage: dict | None = None, pieces: int = 3):
    """実物の stream=True と同じ形の断片（最初に role、本文を数個に分けて、最後に finish_reason）。"""
    yield {"choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
    size = max(1, -(-len(content) // pieces))
    for i in range(0, len(content), size):
        yield {"choices": [{"index": 0, "delta": {"content": content[i : i + size]}, "finish_reason": None}]}
    last: dict = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    if usage is not None:
        last["usage"] = usage
    yield last


class FakeLlama:
    """llama_cpp.Llama の代わり。"""

    instances: list[FakeLlama] = []
    content = '{"title": "T"}'
    usage: dict | None = None  # 応答に入れる usage（None なら入れない）

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.chat_calls: list[dict] = []
        self.closed = False
        FakeLlama.instances.append(self)

    def tokenize(self, text: bytes, add_bos: bool = True, special: bool = False) -> list[int]:
        return list(range(len(text)))

    def n_ctx(self) -> int:
        return self.kwargs.get("n_ctx", 8192)

    def create_chat_completion(self, **kwargs):
        # 実物（llama-cpp-python 0.3.x）が受け付けない引数を渡したら、実物と同じく TypeError にする
        unknown = set(kwargs) - LLAMA_CHAT_PARAMS
        if unknown:
            raise TypeError(
                f"create_chat_completion() got an unexpected keyword argument {sorted(unknown)[0]!r}"
            )
        self.chat_calls.append(kwargs)
        if not kwargs.get("stream"):
            response: dict = {"choices": [{"message": {"role": "assistant", "content": FakeLlama.content}}]}
            if FakeLlama.usage is not None:
                response["usage"] = FakeLlama.usage
            return response
        return fake_stream(FakeLlama.content, FakeLlama.usage)

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def fake_llama(monkeypatch):
    from doc2video.ai import local_llm

    FakeLlama.instances = []
    FakeLlama.content = '{"title": "T"}'
    FakeLlama.usage = None
    monkeypatch.setattr(local_llm, "_import_llama", lambda: FakeLlama)
    return FakeLlama


class TestLocalLLMTiming:
    """呼び出しごとのトークン数・秒数の記録とログ。"""

    def test_usage_logged(self, tmp_path, fake_llama, caplog):
        from doc2video.ai.local_llm import LocalLLM

        fake_llama.usage = {"prompt_tokens": 1234, "completion_tokens": 56, "total_tokens": 1290}
        llm = LocalLLM(_gguf(tmp_path / "g.gguf"))
        assert llm.load_seconds is None and llm.last_stats is None
        with caplog.at_level(logging.INFO, logger="doc2video"):
            llm.generate_json("p", {})
        assert llm.load_seconds is not None and llm.load_seconds >= 0
        stats = llm.last_stats
        assert stats is not None
        assert (stats.prompt_tokens, stats.completion_tokens) == (1234, 56)
        assert stats.seconds >= 0
        text = caplog.text
        assert "モデルを読み込みました" in text
        assert "入力 1,234 トークン" in text and "出力 56 トークン" in text
        assert "g.gguf" in text

    def test_without_usage_counts_tokens(self, tmp_path, fake_llama, caplog):
        """ストリーミングの応答には usage が無いので、入力と出力のトークン数を数えて記録する。"""
        from doc2video.ai.local_llm import LocalLLM

        llm = LocalLLM(_gguf(tmp_path / "g.gguf"))
        with caplog.at_level(logging.INFO, logger="doc2video"):
            assert llm.generate_json("p", {}) == '{"title": "T"}'
        stats = llm.last_stats
        assert stats is not None
        # 偽物の tokenize は 1 バイト = 1 トークン
        assert stats.completion_tokens == len('{"title": "T"}')
        assert stats.prompt_tokens is not None and stats.prompt_tokens > 0
        assert "出力 14 トークン" in caplog.text

    def test_without_usage_or_tokenize(self, tmp_path, fake_llama, monkeypatch, caplog):
        from doc2video.ai.local_llm import LocalLLM

        monkeypatch.delattr(FakeLlama, "tokenize")
        llm = LocalLLM(_gguf(tmp_path / "g.gguf"))
        with caplog.at_level(logging.INFO, logger="doc2video"):
            assert llm.generate_json("p", {}) == '{"title": "T"}'
        stats = llm.last_stats
        assert stats.prompt_tokens is None and stats.completion_tokens is None
        assert stats.tokens_per_second is None
        assert "入力 不明 トークン" in caplog.text and "トークン/秒）" in caplog.text

    def test_uses_streaming_and_only_supported_args(self, tmp_path, fake_llama):
        """実物が受け付けない引数（stopping_criteria など）を渡さない（strict でも）。"""
        from doc2video.ai.local_llm import LocalLLM

        llm = LocalLLM(_gguf(tmp_path / "g.gguf"))
        llm.generate_json("p", {"type": "object"})
        llm.generate_json("p", {"type": "object"}, strict=True)
        for call in fake_llama.instances[0].chat_calls:
            assert call["stream"] is True
            assert set(call) <= LLAMA_CHAT_PARAMS

    def test_empty_stream_is_error(self, tmp_path, fake_llama, monkeypatch):
        from doc2video.ai.local_llm import LocalLLM
        from doc2video.errors import AIError

        monkeypatch.setattr(FakeLlama, "create_chat_completion", lambda self, **kw: iter([]))
        llm = LocalLLM(_gguf(tmp_path / "g.gguf"))
        with pytest.raises(AIError, match="応答が返ってきませんでした"):
            llm.generate_json("p", {})

    def test_broken_usage(self, tmp_path, fake_llama):
        from doc2video.ai.local_llm import LocalLLM

        fake_llama.usage = {"prompt_tokens": "たくさん", "completion_tokens": None}
        llm = LocalLLM(_gguf(tmp_path / "g.gguf"))
        llm.generate_json("p", {})
        assert llm.last_stats.prompt_tokens is None and llm.last_stats.completion_tokens is None

    def test_tokens_per_second(self):
        from doc2video.ai.local_llm import CallStats

        assert CallStats(10, 50, 10.0).tokens_per_second == 5.0
        assert CallStats(10, 50, 0.0).tokens_per_second is None


class _PagesProvider:
    """PDF の原稿作成の工程ログを確かめるための偽の接続先（ローカル相当・PDF を直接読めない）。"""

    supports_pdf = False

    def __init__(self) -> None:
        self.calls: list[str] = []

    def generate_json(self, prompt, schema, *, system=None, pdf=None):
        props = schema.get("properties") or {}
        if schema.get("type") == "array":
            self.calls.append("下書き")
            return json.dumps([{"page": 1, "narration": "あ" * 50}, {"page": 2, "narration": "あ" * 50}])
        if set(props) == {"narration"}:
            self.calls.append("調整")
            return json.dumps({"narration": "い" * 150})
        self.calls.append("表紙")
        return json.dumps({"title": "表紙", "subtitle": "", "intro": "紹介です。"})


def test_generate_scenes_step_logs(caplog):
    from doc2video.ai.script import generate_cover, generate_scenes

    provider = _PagesProvider()
    with caplog.at_level(logging.INFO, logger="doc2video"):
        drafts = generate_scenes(
            provider, kind="pdf", page_count=2, target_minutes=1, page_texts=["一ページ目", "二ページ目"]
        )
        generate_cover(provider, text="資料", fallback_title="F")
    # 目標の尺に届かなくても長さの調整はせず、1回目の原稿をそのまま返す
    assert provider.calls == ["下書き", "表紙"]
    assert sum(len(d.narration) for d in drafts) == 100
    text = caplog.text
    assert "原稿の下書きを作りました" in text and "合計 100 字・目標 300 字" in text
    assert "周目" not in text
    assert "表紙を作りました" in text


class TestLocalLLM:
    def test_generate_json(self, tmp_path, fake_llama):
        from doc2video.ai import local_llm
        from doc2video.ai.local_llm import LocalLLM

        path = _gguf(tmp_path / "g.gguf")
        llm = LocalLLM(path)
        schema = {"type": "object", "properties": {"title": {"type": "string"}}}
        assert llm.generate_json("プロンプト", schema, system="あなたは解説者です") == '{"title": "T"}'
        assert llm.generate_json("二回目", schema) == '{"title": "T"}'
        assert len(fake_llama.instances) == 1  # 読み込みは1回だけ
        inst = fake_llama.instances[0]
        assert str(inst.kwargs["model_path"]) == str(path)
        assert inst.kwargs["n_ctx"] == local_llm.DEFAULT_N_CTX
        assert inst.kwargs["n_gpu_layers"] == -1
        assert inst.kwargs["verbose"] is False
        first = inst.chat_calls[0]
        # 既定（制限なし）では response_format を渡さず、schema をプロンプトの中で指示する
        assert "response_format" not in first
        assert first["messages"][0] == {"role": "system", "content": "あなたは解説者です"}
        user = first["messages"][-1]
        assert user["role"] == "user"
        assert user["content"].startswith("プロンプト")
        assert local_llm.JSON_INSTRUCTION in user["content"]
        assert json.dumps(schema, ensure_ascii=False) in user["content"]
        assert first["max_tokens"] == local_llm.DEFAULT_MAX_TOKENS
        second = inst.chat_calls[1]
        assert [m["role"] for m in second["messages"]] == ["user"]

    def test_generate_json_strict(self, tmp_path, fake_llama, caplog):
        from doc2video.ai.local_llm import LocalLLM

        llm = LocalLLM(_gguf(tmp_path / "g.gguf"))
        schema = {"type": "object", "properties": {"title": {"type": "string"}}}
        with caplog.at_level(logging.INFO, logger="doc2video"):
            llm.generate_json("プロンプト", schema, strict=True)
            llm.generate_json("プロンプト", schema)
        call = fake_llama.instances[0].chat_calls[0]
        assert call["response_format"] == {"type": "json_object", "schema": schema}
        assert call["messages"][-1] == {"role": "user", "content": "プロンプト"}
        assert "（制限あり）" in caplog.text and "（制限なし）" in caplog.text

    def test_lazy_load(self, tmp_path, fake_llama):
        from doc2video.ai.local_llm import LocalLLM

        LocalLLM(_gguf(tmp_path / "g.gguf"))
        assert fake_llama.instances == []

    def test_close_releases(self, tmp_path, fake_llama):
        from doc2video.ai.local_llm import LocalLLM

        llm = LocalLLM(_gguf(tmp_path / "g.gguf"))
        llm.generate_json("p", {})
        llm.close()
        assert fake_llama.instances[0].closed

    def test_missing_file(self, tmp_path, fake_llama):
        from doc2video.ai.local_llm import LocalLLM

        path = tmp_path / "消えた.gguf"
        with pytest.raises(AIError, match="消えた.gguf"):
            LocalLLM(path).generate_json("p", {})

    def test_llama_cpp_not_installed(self, tmp_path, monkeypatch):
        from doc2video.ai.local_llm import LocalLLM

        monkeypatch.setitem(sys.modules, "llama_cpp", None)  # import すると ImportError になる
        with pytest.raises(AIError) as info:
            LocalLLM(_gguf(tmp_path / "g.gguf")).generate_json("p", {})
        assert "pip install" in str(info.value)
        assert "[local]" in str(info.value)

    def test_context_overflow(self, tmp_path, fake_llama):
        from doc2video.ai.local_llm import LocalLLM

        llm = LocalLLM(_gguf(tmp_path / "g.gguf"), n_ctx=512, max_tokens=256)
        with pytest.raises(AIError, match="尺"):
            llm.generate_json("あ" * 1000, {})
        assert all(not i.chat_calls for i in fake_llama.instances)


# ---- ai/voicevox ----

SPEAKERS = [
    {
        "name": "Anneli",
        "speaker_uuid": "u1",
        "styles": [{"name": "ノーマル", "id": 888753760}, {"name": "テンション高め", "id": 888753761}],
    },
    {
        "name": "まい",
        "speaker_uuid": "u2",
        # VOICEVOX 系のエンジンは歌声のスタイルも返す（sing など）。読み上げには使えない。
        # VOICEVOX Nemo 0.26.0 の読み上げのスタイルは type が streaming_talk（実機で確認）
        "styles": [
            {"name": "ノーマル", "id": 1388823424, "type": "streaming_talk"},
            {"name": "ハミング", "id": 6000, "type": "frame_decode"},
            {"name": "歌", "id": 3001, "type": "sing"},
        ],
    },
]


class FakeHttp:
    """VOICEVOX Nemo Engine の HTTP API の代わり。"""

    def __init__(self, alive_after: int = 0) -> None:
        self.calls: list[dict] = []
        self.alive_after = alive_after  # /version が何回目から成功するか（0 = 最初から）
        self.version_calls = 0
        self.never_alive = False

    def __call__(self, method, url, params=None, body=None, timeout=None, **kwargs):
        parsed = urllib.parse.urlsplit(url)
        query = dict(urllib.parse.parse_qsl(parsed.query))
        query.update({k: str(v) for k, v in (params or {}).items()})
        if isinstance(body, (bytes, bytearray)):
            body = json.loads(body.decode("utf-8"))
        elif isinstance(body, str):
            body = json.loads(body)
        path = parsed.path
        self.calls.append(
            {"method": method.upper(), "path": path, "params": query, "body": body, "base": url}
        )
        if path.endswith("/version"):
            self.version_calls += 1
            if self.never_alive or self.version_calls <= self.alive_after:
                raise urllib.error.URLError("connection refused")
            return b'"1.0.0"'
        if path.endswith("/speakers"):
            return json.dumps(SPEAKERS).encode("utf-8")
        if path.endswith("/audio_query"):
            return json.dumps(
                {"accent_phrases": [], "speedScale": 1.0, "outputSamplingRate": 44100, "outputStereo": True}
            ).encode("utf-8")
        if path.endswith("/synthesis"):
            return make_wav(0.6)
        raise AssertionError(f"想定外の呼び出し: {method} {url}")

    def find(self, suffix: str) -> list[dict]:
        return [c for c in self.calls if c["path"].endswith(suffix)]


class FakeProc:
    def __init__(self, exit_code=None) -> None:
        self.exit_code = exit_code
        self.terminated = 0

    def poll(self):
        return self.exit_code

    def terminate(self) -> None:
        self.terminated += 1

    def kill(self) -> None:
        self.terminated += 1

    def wait(self, timeout=None):
        return 0


class FakePopen:
    def __init__(self, proc: FakeProc | None = None) -> None:
        self.calls: list[dict] = []
        self.proc = proc or FakeProc()

    def __call__(self, args, *a, **kwargs):
        self.calls.append({"args": list(args), "kwargs": kwargs})
        return self.proc


class FakeClock:
    def __init__(self, step: float = 0.5) -> None:
        self.now = 0.0
        self.step = step
        self.sleeps: list[float] = []

    def clock(self) -> float:
        self.now += self.step
        return self.now

    def sleep(self, sec: float) -> None:
        self.sleeps.append(sec)
        self.now += sec


def _engine(tmp_path, http=None, popen=None, clock=None, exe: str | None = None):
    from doc2video.ai.voicevox import VoicevoxEngine

    if exe is None:
        exe_path = tmp_path / "voicevox_nemo_engine" / "run.exe"
        exe_path.parent.mkdir(parents=True, exist_ok=True)
        exe_path.write_bytes(b"MZ")
        exe = str(exe_path)
    clock = clock or FakeClock()
    return VoicevoxEngine(
        "http://127.0.0.1:50121",
        exe,
        http=http or FakeHttp(),
        popen=popen or FakePopen(),
        sleep=clock.sleep,
        clock=clock.clock,
        resolve=lambda e: e,
    )


class TestVoicevox:
    def test_constants(self):
        from doc2video.ai import voicevox

        assert voicevox.DEFAULT_URL == "http://127.0.0.1:50121"
        assert voicevox.SPEED_SCALE == {"slow": 0.85, "normal": 1.0, "fast": 1.15}
        assert voicevox.STARTUP_TIMEOUT_SEC == 120
        assert isinstance(voicevox.default_exe(), str)

    def test_alive(self, tmp_path):
        http = FakeHttp()
        assert _engine(tmp_path, http=http).alive() is True
        assert http.find("/version")[0]["method"] == "GET"
        http.never_alive = True
        assert _engine(tmp_path, http=http).alive() is False

    def test_list_styles(self, tmp_path):
        http = FakeHttp()
        popen = FakePopen()
        styles = _engine(tmp_path, http=http, popen=popen).list_styles()
        assert styles == [
            {"id": 888753760, "speaker": "Anneli", "style": "ノーマル"},
            {"id": 888753761, "speaker": "Anneli", "style": "テンション高め"},
            {"id": 1388823424, "speaker": "まい", "style": "ノーマル"},
        ]  # 歌声（id 6000 / 3001）は含めない
        assert http.find("/speakers")[0]["method"] == "GET"
        assert popen.calls == []  # 動いていれば起動しない

    @pytest.mark.parametrize("speed,scale", [("slow", 0.85), ("normal", 1.0), ("fast", 1.15)])
    def test_synthesize(self, tmp_path, speed, scale):
        from doc2video.ai.tts import wav_duration

        http = FakeHttp()
        wav = _engine(tmp_path, http=http).synthesize("こんにちは。", 888753760, speed)
        assert wav[:4] == b"RIFF"
        assert wav_duration(wav) == pytest.approx(0.6, abs=0.01)
        q = http.find("/audio_query")[0]
        assert q["method"] == "POST"
        assert q["params"]["text"] == "こんにちは。"
        assert q["params"]["speaker"] == "888753760"
        s = http.find("/synthesis")[0]
        assert s["method"] == "POST"
        assert s["params"]["speaker"] == "888753760"
        assert s["body"]["speedScale"] == pytest.approx(scale)
        assert s["body"]["outputSamplingRate"] == 24000
        assert s["body"]["outputStereo"] is False
        names = [c["path"].rsplit("/", 1)[-1] for c in http.calls if not c["path"].endswith("/version")]
        assert names.index("audio_query") < names.index("synthesis")

    def test_starts_engine_when_not_running(self, tmp_path):
        http = FakeHttp(alive_after=3)
        popen = FakePopen()
        clock = FakeClock()
        engine = _engine(tmp_path, http=http, popen=popen, clock=clock)
        engine.ensure_running()
        assert len(popen.calls) == 1
        args = popen.calls[0]["args"]
        assert args[0].endswith("run.exe")
        assert args[1:] == ["--host", "127.0.0.1", "--port", "50121"]
        assert http.version_calls >= 4
        assert sum(clock.sleeps) < 120
        # 動き出した後は起動しない
        engine.ensure_running()
        assert len(popen.calls) == 1

    def test_list_styles_starts_engine(self, tmp_path):
        http = FakeHttp(alive_after=1)
        popen = FakePopen()
        assert _engine(tmp_path, http=http, popen=popen).list_styles()
        assert len(popen.calls) == 1

    @pytest.mark.parametrize("exe", ["", "C:/no/such/voicevox_nemo_engine/run.exe"])
    def test_missing_exe(self, tmp_path, exe):
        http = FakeHttp()
        http.never_alive = True
        popen = FakePopen()
        with pytest.raises(AIError, match="run.exe"):
            _engine(tmp_path, http=http, popen=popen, exe=exe).ensure_running()
        assert popen.calls == []

    def test_process_exits(self, tmp_path):
        http = FakeHttp()
        http.never_alive = True
        popen = FakePopen(FakeProc(exit_code=1))
        with pytest.raises(AIError):
            _engine(tmp_path, http=http, popen=popen).ensure_running()

    def test_timeout(self, tmp_path):
        http = FakeHttp()
        http.never_alive = True
        clock = FakeClock(step=5.0)
        with pytest.raises(AIError, match="120 秒"):
            _engine(tmp_path, http=http, clock=clock).ensure_running()

    def test_stop_only_own_process(self, tmp_path):
        popen = FakePopen()
        engine = _engine(tmp_path, http=FakeHttp(alive_after=1), popen=popen)
        engine.ensure_running()
        engine.stop()
        assert popen.proc.terminated >= 1
        # 既に動いていたエンジンは止めない
        popen2 = FakePopen()
        other = _engine(tmp_path, http=FakeHttp(), popen=popen2)
        other.ensure_running()
        other.stop()
        assert popen2.calls == [] and popen2.proc.terminated == 0
        # 何も起動していなくても stop はエラーにならない
        _engine(tmp_path).stop()


# ---- pipeline と API（フェイクのプロバイダを差し込む） ----


def _script_handler(prompt, n, schema=None):
    if "表紙" in prompt:
        return {"title": "表紙のタイトル", "subtitle": "副題", "intro": "この動画では要点をご紹介します。"}
    if schema is not None and "page" in (schema.get("items") or {}).get("properties", {}):
        return [{"page": 1, "narration": "一ページ目です。"}, {"page": 2, "narration": "二ページ目です。"}]
    return [
        {"title": "見出し", "bullets": ["要点"], "narration": "一つ目のシーンです。"},
        {"title": "まとめ", "bullets": [], "narration": "二つ目のシーンです。"},
    ]


def _settings(tmp_path) -> Settings:
    return Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data" / "projects")


@pytest.fixture
def local_api(tmp_path):
    from doc2video.app import create_app

    script = FakeScriptProvider()
    # 返す JSON は schema（ページごと・シーンごと・表紙）で決める
    script.handler = lambda prompt, n: _script_handler(prompt, n, script.calls[-1]["schema"])
    tts = FakeTTSProvider()
    providers = FakeProviders(script, tts)
    settings = _settings(tmp_path)
    client = TestClient(create_app(settings=settings, providers=providers, run_sync=True))
    return client, providers, settings


def _create(client, **data):
    form = {
        "kind": "text",
        "text": "資料の本文です。",
        "target_minutes": "1",
        "voice": "Kore",
        "speed": "normal",
    }
    files = data.pop("files", None)
    form.update(data)
    if form["kind"] == "pdf":
        form.pop("text")
    return client.post("/api/projects", data=form, files=files)


def _audio_names(client, pid) -> set[str]:
    return {p.stem for p in (client.app.state.store.dir(pid) / "audio").glob("*.wav")}


class TestPipelineLocal:
    def test_local_pdf_passes_page_texts(self, local_api, pdf_factory):
        client, providers, _ = local_api
        r = _create(
            client, kind="pdf", cover="true", files={"file": ("d.pdf", pdf_factory(2), "application/pdf")}
        )
        assert r.status_code == 200, r.text
        pid = r.json()["id"]
        p = client.get(f"/api/projects/{pid}").json()
        assert p["status"] == "script_ready", p["error"]
        calls = providers.script_provider.calls
        assert calls and all(c["pdf"] is None for c in calls)
        pages = next(c["prompt"] for c in calls if "表紙" not in c["prompt"])
        assert "## 1 ページ目" in pages and "Page 1" in pages
        assert "## 2 ページ目" in pages and "Page 2" in pages
        cover = next(c["prompt"] for c in calls if "表紙" in c["prompt"])
        assert "Page 1" in cover and "Page 2" in cover
        assert p["ai"]["script_backend"] == "local"
        assert p["ai"]["script_model"] == "fake.gguf"
        assert [s["narration"] for s in p["scenes"] if s["source"] == "generated"] == [
            "一ページ目です。",
            "二ページ目です。",
        ]

    def test_pdf_supported_provider_gets_pdf(self, local_api, pdf_factory):
        client, providers, _ = local_api
        providers.script_provider.supports_pdf = True
        providers.script_provider.backend = "vertex"
        r = _create(client, kind="pdf", files={"file": ("d.pdf", pdf_factory(2), "application/pdf")})
        assert r.status_code == 200, r.text
        assert providers.script_provider.calls[0]["pdf"][:4] == b"%PDF"

    def test_tts_cache_key_depends_on_engine(self, local_api):
        from doc2video.project import tts_cache_key

        client, providers, _ = local_api
        pid = _create(client).json()["id"]
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        p = client.get(f"/api/projects/{pid}").json()
        assert p["status"] == "done", p["error"]
        assert p["voice"]["engine"] == "gemini"
        assert p["ai"]["tts_backend"] == "vertex"
        assert p["ai"]["tts_model"] == "fake-tts"
        text = "一つ目のシーンです。"
        assert tts_cache_key(text, "Kore", "normal", "gemini:fake-tts") in _audio_names(client, pid)

        voicevox = FakeTTSProvider(
            backend="local", engine="voicevox", model="voicevox-nemo", voices=[{"name": "Kore", "label": "x"}]
        )
        providers.tts_provider = voicevox
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        p = client.get(f"/api/projects/{pid}").json()
        assert p["status"] == "done", p["error"]
        assert voicevox.texts  # キャッシュは使われず合成し直す
        assert tts_cache_key(text, "Kore", "normal", "voicevox:voicevox-nemo") in _audio_names(client, pid)
        assert p["voice"]["engine"] == "voicevox"
        assert p["ai"]["tts_backend"] == "local"
        assert p["ai"]["tts_model"] == "voicevox-nemo"

    def test_missing_voice_fails(self, local_api):
        from doc2video.pipeline import run_rendering

        client, providers, settings = local_api
        pid = _create(client).json()["id"]
        gone = FakeTTSProvider(
            backend="local", engine="voicevox", model="voicevox-nemo", voices=[{"name": "1", "label": "a"}]
        )
        store = client.app.state.store
        run_rendering(store, pid, lambda: gone, settings)
        p = store.load(pid)
        assert p.status == "failed"
        assert "声を選び直して" in (p.error or "")
        assert gone.texts == []

    def test_legacy_aivis_voice_fails_even_if_id_matches(self, local_api):
        """以前の版（AivisSpeech）で作った動画は、スタイル ID が同じでも VOICEVOX Nemo の声として使わない。"""
        from doc2video.pipeline import run_rendering

        client, providers, settings = local_api
        pid = _create(client).json()["id"]
        store = client.app.state.store
        project = store.load(pid)
        project.voice.name, project.voice.engine = "1", "aivis"
        store.save(project)
        nemo = FakeTTSProvider(
            backend="local", engine="voicevox", model="voicevox-nemo", voices=[{"name": "1", "label": "a"}]
        )
        run_rendering(store, pid, lambda: nemo, settings)
        p = store.load(pid)
        assert p.status == "failed"
        assert "声を選び直して" in (p.error or "")
        assert nemo.texts == []


class TestLegacyAivisSettings:
    def test_old_aivis_keys_are_ignored(self, tmp_path):
        """以前の版の設定ファイル（aivis_*）を読んでも壊れず、VOICEVOX Nemo の既定値になる。"""
        (tmp_path / "settings.json").write_text(
            json.dumps(
                {
                    "tts_backend": "local",
                    "aivis_url": "http://127.0.0.1:10101",
                    "aivis_exe": "C:/aivis/run.exe",
                    "aivis_style_id": 888753760,
                }
            ),
            encoding="utf-8",
        )
        s = SettingsStore(tmp_path).load()
        assert s.tts_backend == "local"
        assert s.voicevox_url == "http://127.0.0.1:50121"
        assert s.voicevox_exe == ""
        assert s.voicevox_style_id is None
        assert "aivis_url" not in s.model_dump()


class TestVoicesApi:
    def test_voices_from_tts_provider(self, local_api):
        client, providers, _ = local_api
        providers.tts_provider = FakeTTSProvider(
            backend="local",
            engine="voicevox",
            model="voicevox-nemo",
            voices=[{"name": "888753760", "label": "Anneli / ノーマル"}],
        )
        assert client.get("/api/voices").json() == [{"name": "888753760", "label": "Anneli / ノーマル"}]

    def test_voices_failure_502(self, local_api):
        client, providers, _ = local_api

        class Broken(FakeTTSProvider):
            def list_voices(self):
                raise AIError("VOICEVOX Nemo Engine を起動できませんでした")

        providers.tts_provider = Broken()
        r = client.get("/api/voices")
        assert r.status_code == 502
        assert "VOICEVOX Nemo" in r.json()["detail"]

    def test_voices_switch_with_settings(self, tmp_path):
        """実物の Providers で、設定の tts_backend を変えると声の一覧が切り替わる。"""
        from doc2video.ai.providers import Providers
        from doc2video.app import create_app
        from doc2video.pipeline import settings_store_for

        settings = _settings(tmp_path)
        fake = FakeClient(_script_handler)
        engines: list[FakeVoicevoxEngine] = []
        providers = Providers(
            settings_store_for(settings).load,
            client_factory=lambda backend: fake,
            llm_factory=lambda path: FakeLLM(path),
            voicevox_factory=lambda url, exe: engines.append(FakeVoicevoxEngine(url, exe)) or engines[-1],
        )
        client = TestClient(create_app(settings=settings, providers=providers, run_sync=True))
        names = [v["name"] for v in client.get("/api/voices").json()]
        assert "Kore" in names
        assert client.put("/api/settings", json={"tts_backend": "local"}).status_code == 200
        names = [v["name"] for v in client.get("/api/voices").json()]
        assert names == ["888753760", "888753761"]
        # 今の TTS にない声では作れない
        assert _create(client, voice="Kore").status_code == 400
        r = _create(client, voice="888753761")
        assert r.status_code == 200, r.text
        p = client.get(f"/api/projects/{r.json()['id']}").json()
        assert p["voice"]["name"] == "888753761"
        assert p["voice"]["engine"] == "voicevox"
        assert p["voice"]["label"] == "Anneli / テンション高め"


class TestProjectVoiceApi:
    def test_create_rejects_unknown_voice(self, local_api):
        client, _, _ = local_api
        assert _create(client, voice="Puck").status_code == 400

    def test_create_records_engine_and_label(self, local_api):
        client, providers, _ = local_api
        providers.tts_provider = FakeTTSProvider(
            backend="local",
            engine="voicevox",
            model="voicevox-nemo",
            voices=[{"name": "42", "label": "話者 / 声"}],
        )
        r = _create(client, voice="42")
        assert r.status_code == 200, r.text
        p = client.get(f"/api/projects/{r.json()['id']}").json()
        assert p["voice"] == {**p["voice"], "name": "42", "engine": "voicevox", "label": "話者 / 声"}

    def test_put_scenes_changes_voice(self, local_api):
        client, providers, _ = local_api
        providers.tts_provider = FakeTTSProvider(
            voices=[{"name": "Kore", "label": "Kore"}, {"name": "Puck", "label": "Puck"}]
        )
        pid = _create(client).json()["id"]
        p = client.get(f"/api/projects/{pid}").json()
        payload = [
            {
                "index": s["index"],
                "narration": s["narration"],
                "card": s["card"],
                "silent_sec": s["silent_sec"],
            }
            for s in p["scenes"]
        ]
        r = client.put(f"/api/projects/{pid}/scenes", json={"scenes": payload, "voice": "Puck"})
        assert r.status_code == 200, r.text
        assert client.get(f"/api/projects/{pid}").json()["voice"]["name"] == "Puck"
        r = client.put(f"/api/projects/{pid}/scenes", json={"scenes": payload, "voice": "Nobody"})
        assert r.status_code == 400
        assert client.get(f"/api/projects/{pid}").json()["voice"]["name"] == "Puck"
        # voice を省略したら変えない
        assert client.put(f"/api/projects/{pid}/scenes", json={"scenes": payload}).status_code == 200
        assert client.get(f"/api/projects/{pid}").json()["voice"]["name"] == "Puck"

    def test_old_project_voice_without_engine(self, local_api):
        from doc2video.project import Project

        p = Project.model_validate(
            {
                "id": "old",
                "title": "古い",
                "created_at": "2026-11-17T00:00:00+00:00",
                "status": "script_ready",
                "input": {"kind": "text", "target_minutes": 3},
                "voice": {"name": "Kore"},
                "scenes": [],
            }
        )
        assert p.voice.engine == "gemini"
        assert p.voice.label == ""
        assert p.ai is None


@pytest.fixture
def google_api(tmp_path):
    """既存テストと同じ形（client_factory は引数なし）で作るアプリ。"""
    from doc2video.app import create_app

    fake = FakeClient(_script_handler, tts_seconds=0.4)
    fake.model_list = MODEL_LIST
    settings = _settings(tmp_path)
    client = TestClient(create_app(settings=settings, client_factory=lambda: fake, run_sync=True))
    return client, fake


class TestAiApi:
    def test_models_script_and_tts(self, google_api):
        client, _ = google_api
        r = client.get("/api/ai/models", params={"target": "script", "backend": "vertex"})
        assert r.status_code == 200, r.text
        assert r.json() == {"models": ["gemini-3.8-flash", "gemini-3.8-pro"], "error": None}
        r = client.get("/api/ai/models", params={"target": "tts", "backend": "vertex"})
        assert r.json()["models"] == ["gemini-3.8-flash-tts", "gemini-3.8-pro-tts"]

    @pytest.mark.parametrize(
        "params",
        [
            {"target": "image", "backend": "vertex"},
            {"target": "script", "backend": "local"},
            {"target": "script", "backend": "openai"},
        ],
    )
    def test_models_bad_params(self, google_api, params):
        client, _ = google_api
        assert client.get("/api/ai/models", params=params).status_code == 400

    def test_models_error_is_200(self, google_api):
        client, fake = google_api
        fake.list_error = RuntimeError("403 PERMISSION_DENIED")
        r = client.get("/api/ai/models", params={"target": "script", "backend": "vertex"})
        assert r.status_code == 200
        body = r.json()
        assert body["models"] == []
        assert body["error"]

    def test_local_models(self, google_api, tmp_path):
        client, _ = google_api
        d = tmp_path / "gguf"
        g = _gguf(d / "gemma.gguf")
        _gguf(d / "mmproj-gemma.gguf")
        assert client.put("/api/settings", json={"local_model_dirs": [str(d)]}).status_code == 200
        body = client.get("/api/ai/local-models").json()
        assert body["dirs"] == [str(d)]
        assert [m["name"] for m in body["models"]] == ["gemma.gguf"]
        assert Path(body["selected"]).name == g.name

    def test_local_models_none(self, google_api, tmp_path):
        client, _ = google_api
        client.put("/api/settings", json={"local_model_dirs": [str(tmp_path / "nothing")]})
        body = client.get("/api/ai/local-models").json()
        assert body["models"] == [] and body["selected"] is None

    def test_settings_api_hides_key(self, google_api):
        client, _ = google_api
        body = client.get("/api/settings").json()
        assert "aistudio_api_key" not in body
        assert body["aistudio_api_key_set"] is False
        r = client.put("/api/settings", json={"aistudio_api_key": "top-secret", "tts_backend": "aistudio"})
        assert r.status_code == 200, r.text
        assert "top-secret" not in r.text
        assert "aistudio_api_key" not in r.json()
        got = client.get("/api/settings")
        assert "top-secret" not in got.text
        assert got.json()["aistudio_api_key_set"] is True
        assert got.json()["tts_backend"] == "aistudio"

    def test_settings_api_aistudio_without_key_400(self, google_api):
        client, _ = google_api
        r = client.put("/api/settings", json={"script_backend": "aistudio"})
        assert r.status_code == 400
        assert "API キー" in r.json()["detail"]

    def test_health_backends(self, google_api):
        client, _ = google_api
        client.put("/api/settings", json={"tts_backend": "local"})
        body = client.get("/api/health").json()
        assert body["script_backend"] == "vertex"
        assert body["tts_backend"] == "local"
        assert body["backend"] == "vertex"

    def test_ai_test_endpoint(self, local_api):
        client, providers, _ = local_api
        providers.script_provider.handler = lambda prompt, n: {"ok": True}
        r = client.post("/api/ai/test", params={"target": "script"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["ok"] is True and isinstance(body["seconds"], float)
        r = client.post("/api/ai/test", params={"target": "tts"})
        assert r.json()["ok"] is True
        assert client.post("/api/ai/test", params={"target": "bad"}).status_code == 400

    def test_ai_test_reports_failure(self, local_api):
        client, providers, _ = local_api
        providers.script_provider.handler = lambda prompt, n: AIError("モデルを読み込めません")
        r = client.post("/api/ai/test", params={"target": "script"})
        assert r.status_code == 200
        assert r.json()["ok"] is False
        assert r.json()["message"]

    def test_existing_google_flow_still_works(self, google_api):
        client, fake = google_api
        r = _create(client)
        assert r.status_code == 200, r.text
        pid = r.json()["id"]
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        p = client.get(f"/api/projects/{pid}").json()
        assert p["status"] == "done", p["error"]
        assert p["ai"]["script_backend"] == "vertex"
        assert p["ai"]["tts_backend"] == "vertex"
        assert p["voice"]["engine"] == "gemini"


# ---- extract_json ----
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('[{"a": 1}]', [{"a": 1}]),
        ('  {"a": 1}\n', {"a": 1}),
        ('```json\n[{"a": "x]y"}]\n```', [{"a": "x]y"}]),
        ('```\n{"a": 1}\n```', {"a": 1}),
        ('はい、こちらです。\n[{"a": 1}]\n以上です。', [{"a": 1}]),
        ('説明 {"k": [1, 2]} おわり', {"k": [1, 2]}),  # { が [ より先
        ('説明 [{"k": 1}] おわり', [{"k": 1}]),  # [ が { より先
        ('[回答]\n{"narration": "本文"}', {"narration": "本文"}),  # 前置きの [ では読めず { で読める
    ],
)
def test_extract_json(raw, expected):
    from doc2video.ai.local_llm import extract_json

    assert json.loads(extract_json(raw)) == expected


@pytest.mark.parametrize("raw", ["JSON ではない", '[{"a": 1', ""])
def test_extract_json_unreadable_returns_original(raw):
    from doc2video.ai.local_llm import extract_json

    assert extract_json(raw) == raw
