import io
import wave

import pytest
from conftest import FakeClient, audio_response, contents_text, make_pcm, make_wav

from doc2video.ai import client as client_mod
from doc2video.ai.script import SceneDraft, generate_cards, generate_scenes, target_chars
from doc2video.ai.tts import (
    VOICES,
    extract_wav,
    list_voices,
    pcm_to_wav,
    synthesize_sentence,
    wav_duration,
)
from doc2video.config import load_settings
from doc2video.errors import AIError, InputError

MODEL = "gemini-test"


def _gp(client):
    """FakeClient を Google の台本作成プロバイダで包む（生成関数の第1引数は ScriptProvider）。"""
    from doc2video.ai.providers import GoogleScriptProvider

    return GoogleScriptProvider(client, MODEL)


def _app(**kw):
    from doc2video.settings_store import AppSettings

    return AppSettings(**kw)


class TestClientFactory:
    def test_vertex(self, monkeypatch):
        captured = {}
        monkeypatch.setattr(client_mod.genai, "Client", lambda **kw: captured.update(kw) or "C")
        assert client_mod.get_client("vertex", _app(gcp_project="p1")) == "C"
        assert captured["vertexai"] is True
        assert captured["project"] == "p1"
        assert captured["location"] == "global"
        assert "api_key" not in captured

    def test_aistudio(self, monkeypatch):
        captured = {}
        monkeypatch.setattr(client_mod.genai, "Client", lambda **kw: captured.update(kw) or "C")
        client_mod.get_client("aistudio", _app(aistudio_api_key="k"))
        assert captured["api_key"] == "k"
        assert not captured.get("vertexai")
        assert captured["http_options"].api_version == "v1beta"

    def test_aistudio_without_key(self):
        with pytest.raises(AIError, match="API キー"):
            client_mod.get_client("aistudio", _app())

    def test_vertex_without_credentials(self, monkeypatch):
        from google.auth.exceptions import DefaultCredentialsError

        def boom(**kw):
            raise DefaultCredentialsError("no adc")

        monkeypatch.setattr(client_mod.genai, "Client", boom)
        with pytest.raises(AIError, match="gcloud auth application-default login"):
            client_mod.get_client("vertex", _app(gcp_project="p"))

    def test_describe_quota_error(self):
        msg = client_mod.describe_error(RuntimeError("429 RESOURCE_EXHAUSTED quota"))
        assert "クォータ" in msg or "上限" in msg

    def test_default_models(self):
        s = load_settings({})
        assert s.text_model == "gemini-3.8-flash"
        assert s.tts_model == "gemini-3.8-flash-tts"
        assert s.ai_backend == "vertex"


class TestScript:
    def test_target_chars(self):
        assert target_chars(3) == 900

    def test_text_kind(self):
        seen = {}

        def handler(prompt, n):
            seen.setdefault("prompt", prompt)  # 最初の生成のプロンプト
            return [
                {"title": "見出し1", "bullets": ["a", "b"], "narration": "一つ目の説明です。"},
                {"title": "見出し2", "bullets": [], "narration": "二つ目です。"},
            ]

        c = FakeClient(handler)
        scenes = generate_scenes(_gp(c), kind="text", text="本文です。", target_minutes=4)
        assert [s.narration for s in scenes] == ["一つ目の説明です。", "二つ目です。"]
        assert scenes[0].card.title == "見出し1"
        assert scenes[0].card.bullets == ["a", "b"]
        assert "1200" in seen["prompt"]
        assert c.calls[0]["model"] == MODEL

    def test_rewrite_kind(self):
        seen = {}

        def handler(prompt, n):
            seen["prompt"] = prompt
            return [{"title": "T", "bullets": ["x"], "narration": "書き直しました。"}]

        c = FakeClient(handler)
        scenes = generate_scenes(
            _gp(c), kind="script", script_mode="rewrite", text="元の台本", target_minutes=1
        )
        assert scenes[0].narration == "書き直しました。"
        assert "300" in seen["prompt"]
        assert "元の台本" in seen["prompt"]

    def test_bullets_truncated_to_three(self):
        c = FakeClient(lambda p, n: [{"title": "T", "bullets": ["1", "2", "3", "4"], "narration": "x。"}])
        scenes = generate_scenes(_gp(c), kind="text", text="本文")
        assert len(scenes[0].card.bullets) == 3

    def test_verbatim_keeps_narration_exactly(self):
        script = "最初の段落です。  そのまま読みます！\n\n二番目、です。\n\n\n三番目？"
        c = FakeClient(lambda p, n: [{"title": f"T{i}", "bullets": ["b"]} for i in range(3)])
        scenes = generate_scenes(_gp(c), kind="script", script_mode="verbatim", text=script)
        assert [s.narration for s in scenes] == [
            "最初の段落です。  そのまま読みます！",
            "二番目、です。",
            "三番目？",
        ]
        assert [s.card.title for s in scenes] == ["T0", "T1", "T2"]

    def test_verbatim_card_failure_falls_back(self):
        c = FakeClient(lambda p, n: RuntimeError("boom"))
        scenes = generate_scenes(
            _gp(c), kind="script", script_mode="verbatim", text="一文目です。二文目。\n\nつぎ。"
        )
        assert scenes[0].card.title == "一文目です。"
        assert scenes[0].card.bullets == []
        assert scenes[1].card.title == "つぎ。"

    def test_generate_cards_count_mismatch_falls_back(self):
        c = FakeClient(lambda p, n: [{"title": "only one", "bullets": []}])
        cards = generate_cards(_gp(c), ["あ。い。", "う。"])
        assert [card.title for card in cards] == ["あ。", "う。"]

    def test_pdf_kind(self):
        c = FakeClient(
            lambda p, n: [
                {"page": 2, "narration": "二ページ目。"},
                {"page": 1, "narration": "一ページ目。"},
            ]
        )
        scenes = generate_scenes(_gp(c), kind="pdf", pdf_bytes=b"%PDF-fake", page_count=2)
        assert [(s.page, s.narration) for s in scenes] == [(1, "一ページ目。"), (2, "二ページ目。")]
        assert all(s.card is None for s in scenes)

    def test_pdf_count_mismatch_retries_once_then_ok(self):
        def handler(p, n):
            if n == 1:
                return [{"page": 1, "narration": "a"}]
            return [{"page": 1, "narration": "a"}, {"page": 2, "narration": "b"}]

        c = FakeClient(handler)
        scenes = generate_scenes(_gp(c), kind="pdf", pdf_bytes=b"%PDF", page_count=2)
        assert len(scenes) == 2
        assert _generation_calls(c) == 2

    def test_pdf_count_mismatch_twice_fails(self):
        c = FakeClient(lambda p, n: [{"page": 1, "narration": "a"}])
        with pytest.raises(AIError):
            generate_scenes(_gp(c), kind="pdf", pdf_bytes=b"%PDF", page_count=3)
        assert c.text_calls == 2

    def test_returns_scene_drafts(self):
        c = FakeClient(lambda p, n: [{"title": "T", "bullets": [], "narration": "n"}])
        assert isinstance(generate_scenes(_gp(c), kind="text", text="x")[0], SceneDraft)


class TestTts:
    def test_voices(self):
        voices = list_voices()
        assert 4 <= len(voices) <= 6
        assert {v["gender"] for v in voices} >= {"male", "female"} or len({v["gender"] for v in voices}) == 2
        assert voices == VOICES

    def test_pcm_to_wav_header(self):
        wav = pcm_to_wav(make_pcm(1.0))
        with wave.open(io.BytesIO(wav)) as w:
            assert w.getframerate() == 24000
            assert w.getsampwidth() == 2
            assert w.getnchannels() == 1
        assert wav_duration(wav) == pytest.approx(1.0, abs=0.01)

    def test_extract_raw_pcm(self):
        wav = extract_wav(audio_response(make_pcm(0.5), mime="audio/L16;codec=pcm;rate=24000"))
        assert wav[:4] == b"RIFF"
        assert wav_duration(wav) == pytest.approx(0.5, abs=0.01)

    def test_extract_wav_passthrough(self):
        src = make_wav(0.7)
        wav = extract_wav(audio_response(src))
        assert wav_duration(wav) == pytest.approx(0.7, abs=0.01)

    def test_extract_blocked(self):
        from types import SimpleNamespace

        resp = SimpleNamespace(candidates=[], prompt_feedback=SimpleNamespace(block_reason="SAFETY"))
        with pytest.raises(AIError):
            extract_wav(resp)

    def test_synthesize_uses_voice_and_temperature(self):
        c = FakeClient(tts_seconds=0.4)
        wav = synthesize_sentence(c, "tts-model", "こんにちは。", "Kore", "normal")
        assert wav_duration(wav) == pytest.approx(0.4, abs=0.01)
        cfg = c.calls[0]["config"]
        assert cfg.temperature == 0
        assert cfg.speech_config.voice_config.prebuilt_voice_config.voice_name == "Kore"
        assert c.calls[0]["model"] == "tts-model"
        assert "こんにちは。" in c.tts_texts[0]

    def test_synthesize_retries_then_fails(self):
        c = FakeClient(tts_fail=True)
        with pytest.raises(AIError):
            synthesize_sentence(c, "m", "文。", "Kore", "fast")
        assert len(c.tts_texts) == 3

    def test_bad_voice_or_speed(self):
        c = FakeClient()
        with pytest.raises(InputError):
            synthesize_sentence(c, "m", "文。", "Nobody", "normal")
        with pytest.raises(InputError):
            synthesize_sentence(c, "m", "文。", "Kore", "turbo")


def test_script_generation_retries_transient_error():
    def handler(prompt, n):
        if n == 1:
            return RuntimeError("Server disconnected without sending a response.")
        return [{"title": "T", "bullets": [], "narration": "回復しました。"}]

    c = FakeClient(handler)
    scenes = generate_scenes(_gp(c), kind="text", text="本文")
    assert scenes[0].narration == "回復しました。"
    assert _generation_calls(c) == 2


def _generation_calls(c: FakeClient) -> int:
    """原稿作成の呼び出し回数（目標の尺に合わせる長さの調整の呼び出しは除く）。"""
    return sum(
        1
        for call in c.calls
        if "書き足" not in contents_text(call["contents"])
        and "短くして" not in contents_text(call["contents"])
    )
