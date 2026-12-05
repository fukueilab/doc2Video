"""テスト共通のフィクスチャとフェイク AI クライアント。"""

from __future__ import annotations

import io
import json
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pymupdf
import pytest


def make_pcm(seconds: float, rate: int = 24000) -> bytes:
    """無音ではなく小さな値の PCM（16bit mono）を作る。"""
    frames = int(seconds * rate)
    return (b"\x10\x00\xf0\xff") * (frames // 2) + (b"\x10\x00" if frames % 2 else b"")


def make_wav(seconds: float, rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(make_pcm(seconds, rate))
    return buf.getvalue()


def text_response(obj: Any) -> SimpleNamespace:
    return SimpleNamespace(text=json.dumps(obj, ensure_ascii=False), candidates=[], prompt_feedback=None)


def audio_response(data: bytes, mime: str = "audio/wav") -> SimpleNamespace:
    part = SimpleNamespace(inline_data=SimpleNamespace(data=data, mime_type=mime), text=None)
    cand = SimpleNamespace(content=SimpleNamespace(parts=[part]), finish_reason="STOP")
    return SimpleNamespace(text=None, candidates=[cand], prompt_feedback=None)


def is_audio_request(config: Any) -> bool:
    mods = getattr(config, "response_modalities", None) or []
    return any(str(m).upper().endswith("AUDIO") for m in mods)


def contents_text(contents: Any) -> str:
    """contents の中のテキストを（Part でも str でも）連結して返す。"""
    if contents is None:
        return ""
    if isinstance(contents, str):
        return contents
    if isinstance(contents, (list, tuple)):
        return "\n".join(contents_text(c) for c in contents)
    parts = getattr(contents, "parts", None)
    if parts is not None:
        return contents_text(parts)
    text = getattr(contents, "text", None)
    if isinstance(text, str):
        return text
    return ""


class FakeModels:
    def __init__(self, owner: FakeClient) -> None:
        self.owner = owner

    def generate_content(self, *, model: str, contents: Any, config: Any = None) -> Any:
        self.owner.calls.append({"model": model, "contents": contents, "config": config})
        if is_audio_request(config):
            text = contents_text(contents)
            self.owner.tts_texts.append(text)
            if self.owner.tts_fail:
                raise RuntimeError("TTS failed (fake)")
            return audio_response(make_wav(self.owner.tts_seconds))
        self.owner.text_calls += 1
        handler = self.owner.text_handler
        if handler is None:
            raise RuntimeError("text handler not set")
        result = handler(contents_text(contents), self.owner.text_calls)
        if isinstance(result, Exception):
            raise result
        return text_response(result)

    def list(self, **kwargs: Any) -> Any:
        """models.list() の代わり。owner.model_list の要素（.name などを持つ）を返す。"""
        self.owner.list_calls += 1
        if self.owner.list_error is not None:
            raise self.owner.list_error
        return iter(self.owner.model_list)


class FakeClient:
    """genai.Client の代わり。テキスト応答は text_handler(prompt, n) で決める。"""

    def __init__(self, text_handler=None, tts_seconds: float = 0.5, tts_fail: bool = False) -> None:
        self.calls: list[dict] = []
        self.tts_texts: list[str] = []
        self.text_calls = 0
        self.text_handler = text_handler
        self.tts_seconds = tts_seconds
        self.tts_fail = tts_fail
        self.model_list: list[Any] = []
        self.list_error: Exception | None = None
        self.list_calls = 0
        self.models = FakeModels(self)


@pytest.fixture
def fake_client() -> FakeClient:
    return FakeClient()


def make_pdf(path: Path, pages: int = 3, portrait: bool = False, password: str | None = None) -> bytes:
    doc = pymupdf.open()
    for i in range(pages):
        if portrait:
            page = doc.new_page(width=595, height=842)
        else:
            page = doc.new_page(width=842, height=595)
        page.insert_text((72, 72), f"Page {i + 1}", fontsize=36)
    kwargs: dict[str, Any] = {}
    if password:
        kwargs = dict(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw=password, user_pw=password)
    doc.save(path, **kwargs)
    doc.close()
    return path.read_bytes()


@pytest.fixture
def pdf_factory(tmp_path: Path):
    def factory(pages: int = 3, portrait: bool = False, password: str | None = None) -> bytes:
        return make_pdf(tmp_path / f"in_{pages}_{portrait}_{bool(password)}.pdf", pages, portrait, password)

    return factory


@pytest.fixture(autouse=True)
def _no_retry_wait(monkeypatch):
    """TTS の再試行待ちをテストでは 0 にする。"""
    from doc2video.ai import tts

    monkeypatch.setattr(tts, "RETRY_WAIT_SEC", 0.0)
    from doc2video.ai import script

    monkeypatch.setattr(script, "TEXT_RETRY_WAIT_SEC", 0.0)


# ---- AI の接続先（ローカル LLM・VOICEVOX Nemo）を差し替えるフェイク ----


class FakeScriptProvider:
    """ScriptProvider の代わり。handler(prompt, n) の戻り値を JSON 文字列にして返す。"""

    def __init__(
        self, handler=None, *, backend: str = "local", model: str = "fake.gguf", supports_pdf: bool = False
    ):
        self.handler = handler
        self.backend = backend
        self.model = model
        self.supports_pdf = supports_pdf
        self.calls: list[dict] = []

    def generate_json(
        self,
        prompt: str,
        schema: dict,
        *,
        system: str | None = None,
        pdf: bytes | None = None,
        strict: bool = False,
    ) -> str:
        self.calls.append(
            {"prompt": prompt, "schema": schema, "system": system, "pdf": pdf, "strict": strict}
        )
        if self.handler is None:
            raise RuntimeError("handler not set")
        result = self.handler(prompt, len(self.calls))
        if isinstance(result, Exception):
            raise result
        return json.dumps(result, ensure_ascii=False)


class FakeTTSProvider:
    """TTSProvider の代わり。声の一覧は voices（name と label の辞書のリスト）で決める。"""

    def __init__(
        self,
        *,
        backend: str = "vertex",
        engine: str = "gemini",
        model: str = "fake-tts",
        voices: list[dict[str, str]] | None = None,
        seconds: float = 0.4,
    ):
        self.backend = backend
        self.engine = engine
        self.model = model
        self.voices = voices if voices is not None else [{"name": "Kore", "label": "Kore"}]
        self.seconds = seconds
        self.texts: list[tuple[str, str, str]] = []

    def list_voices(self) -> list[dict[str, str]]:
        return list(self.voices)

    def has_voice(self, name: str) -> bool:
        return any(v["name"] == name for v in self.voices)

    def default_voice(self) -> str:
        return self.voices[0]["name"]

    def synthesize(self, text: str, voice: str, speed: str) -> bytes:
        self.texts.append((text, voice, speed))
        return make_wav(self.seconds)

    def cache_model(self) -> str:
        return f"{self.engine}:{self.model}"


class FakeProviders:
    """providers.Providers の代わり（create_app(providers=...) に渡す）。"""

    def __init__(self, script: Any = None, tts: Any = None) -> None:
        self.script_provider = script
        self.tts_provider = tts if tts is not None else FakeTTSProvider()
        self.closed = False

    def script(self) -> Any:
        return self.script_provider

    def tts(self) -> Any:
        return self.tts_provider

    def close(self) -> None:
        self.closed = True


class FakeVoicevoxEngine:
    """voicevox.VoicevoxEngine の代わり。"""

    def __init__(self, url: str = "http://127.0.0.1:50121", exe: str = "", styles: list[dict] | None = None):
        self.url = url
        self.exe = exe
        self.styles = (
            styles
            if styles is not None
            else [
                {"id": 888753760, "speaker": "Anneli", "style": "ノーマル"},
                {"id": 888753761, "speaker": "Anneli", "style": "テンション高め"},
            ]
        )
        self.synth_calls: list[tuple[str, int, str]] = []
        self.stopped = 0

    def alive(self) -> bool:
        return True

    def ensure_running(self) -> None:
        return None

    def list_styles(self) -> list[dict]:
        return list(self.styles)

    def synthesize(self, text: str, style_id: int, speed: str) -> bytes:
        self.synth_calls.append((text, style_id, speed))
        return make_wav(0.4)

    def stop(self) -> None:
        self.stopped += 1


class FakeLLM:
    """local_llm.LocalLLM の代わり。outputs を順に返す（尽きたら最後の値）。"""

    def __init__(self, model_path: Path, outputs: list[str] | None = None) -> None:
        self.model_path = Path(model_path)
        self.outputs = outputs or ['{"ok": true}']
        self.calls: list[dict] = []
        self.closed = 0

    def generate_json(
        self, prompt: str, schema: dict, system: str | None = None, *, strict: bool = False
    ) -> str:
        call = {"prompt": prompt, "schema": schema, "system": system}
        if strict:
            call["strict"] = True
        self.calls.append(call)
        return self.outputs[min(len(self.calls), len(self.outputs)) - 1]

    def close(self) -> None:
        self.closed += 1
