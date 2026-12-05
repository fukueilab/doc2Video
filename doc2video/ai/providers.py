"""台本作成・音声合成の接続先（Google Cloud（Vertex AI）/ Google AI Studio / この PC の中）を切り替える。

pipeline と app はここのインターフェース（ScriptProvider / TTSProvider）だけを使う。
"""

from __future__ import annotations

import io
import json
import logging
import re
import tempfile
import threading
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from google.genai import types

from doc2video import tools
from doc2video.ai import script as script_mod
from doc2video.ai import tts as gemini_tts
from doc2video.ai.client import get_client
from doc2video.ai.local_llm import LocalLLM, extract_json, resolve_model
from doc2video.ai.voicevox import VoicevoxEngine
from doc2video.errors import AIError, InputError
from doc2video.settings_store import AppSettings

logger = logging.getLogger(__name__)

BACKEND_LABELS = {
    "vertex": "Google Cloud（Vertex AI）",
    "aistudio": "Google AI Studio",
    "local": "この PC の中",
}
VOICEVOX_MODEL = "voicevox-nemo"


class ScriptProvider(Protocol):
    backend: str
    model: str
    supports_pdf: bool

    def generate_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        *,
        system: str | None = None,
        pdf: bytes | None = None,
        strict: bool = False,
    ) -> str:
        """JSON の文字列を返す。strict=True は出力の形を必ず schema に合わせる（ローカルでは遅い）。

        Google 側はいつも構造化出力（制限あり）なので strict を無視する。
        """
        ...


class TTSProvider(Protocol):
    backend: str
    engine: str
    model: str

    def list_voices(self) -> list[dict[str, str]]: ...

    def has_voice(self, name: str) -> bool: ...

    def default_voice(self) -> str: ...

    def synthesize(self, text: str, voice: str, speed: str) -> bytes: ...

    def cache_model(self) -> str: ...


# ---- 台本作成 ----
GOOGLE_MAX_OUTPUT_TOKENS = 65536
# 出力の上限が 65,536 トークンある Gemini（2.5 以降）。古いモデルに大きすぎる値を送ると 400 になるので、
# それ以外のモデル（設定で選んだ古いモデルなど）には指定しない（モデルの既定の上限になる）
_LARGE_OUTPUT_MODEL_RE = re.compile(r"gemini-(\d+)(?:\.(\d+))?")


def max_output_tokens_for(model: str) -> int | None:
    m = _LARGE_OUTPUT_MODEL_RE.search(model or "")
    if not m:
        return None
    version = (int(m.group(1)), int(m.group(2) or 0))
    return GOOGLE_MAX_OUTPUT_TOKENS if version >= (2, 5) else None


class GoogleScriptProvider:
    """Gemini（Vertex AI / AI Studio）による構造化出力。"""

    supports_pdf = True

    def __init__(self, client: Any, model: str, backend: str = "vertex") -> None:
        self.client = client
        self.model = model
        self.backend = backend

    def generate_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        *,
        system: str | None = None,
        pdf: bytes | None = None,
        strict: bool = False,
    ) -> str:
        # 構造化出力はいつも有効なので strict は使わない
        contents: Any = prompt
        if pdf is not None:
            contents = [types.Part.from_bytes(data=pdf, mime_type="application/pdf"), prompt]
        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_json_schema=schema,
            temperature=0.7,
            # おまかせの 60 分（約 18,000 字＋JSON）が途中で切れないよう、出力の上限を大きく取る
            max_output_tokens=max_output_tokens_for(self.model),
        )
        response = script_mod._generate(self.client, model=self.model, contents=contents, config=config)
        text = getattr(response, "text", None)
        if not text:
            raise AIError(
                "AI から原稿が返ってきませんでした（安全フィルタでブロックされた可能性があります）。"
            )
        return text


class LocalScriptProvider:
    """llama-cpp-python で読み込んだ GGUF（GGUF 形式 AI モデル）による JSON 生成。PDF はページの文字で渡す。"""

    backend = "local"
    supports_pdf = False

    def __init__(self, llm: Any) -> None:
        self.llm = llm
        self.model = getattr(llm, "name", None) or Path(getattr(llm, "model_path", "local")).name

    def generate_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        *,
        system: str | None = None,
        pdf: bytes | None = None,
        strict: bool = False,
    ) -> str:
        if pdf is not None:
            raise ValueError("ローカルの台本作成には PDF を直接渡せません（ページの文字を渡してください）")
        # 制限なし → 制限なし → 制限あり の順に試す。制限ありは遅いので、読めなかったときの最後の保険にする。
        # strict=True を頼まれたら（件数を必ず合わせたいときなど）、最初から制限ありで書かせる
        attempts = [True, True] if strict else [False, False, True]
        last = ""
        for n, use_strict in enumerate(attempts, start=1):
            if use_strict:
                last = self.llm.generate_json(prompt, schema, system=system, strict=True)
            else:
                last = self.llm.generate_json(prompt, schema, system=system)
            text = extract_json(last)
            try:
                json.loads(text)
                return text
            except (json.JSONDecodeError, TypeError):
                logger.warning(
                    "ローカルのモデルの応答が JSON として読めません（%d 回目・%s）",
                    n,
                    "制限あり" if use_strict else "制限なし",
                )
                if n < len(attempts) and attempts[n]:
                    logger.warning("出力の形を制限して（制限ありで）書き直します")
        raise AIError(
            "ローカルのモデルが決まった形式（JSON）で答えられませんでした。もう一度お試しいただくか、"
            "より大きいモデル（GGUF 形式 AI モデルの E4B / 12B など）を選んでください。"
            f"（応答の先頭: {str(last)[:80]}）"
        )


# ---- 音声合成 ----
class GeminiTTSProvider:
    engine = "gemini"

    def __init__(
        self,
        client: Any,
        model: str,
        backend: str = "vertex",
        client_factory: Callable[[], Any] | None = None,
    ) -> None:
        # 声の一覧・確認には接続が要らないので、client_factory を渡すと合成のときに初めて接続する
        self._client = client
        self._client_factory = client_factory
        self.model = model
        self.backend = backend

    @property
    def client(self) -> Any:
        if self._client is None and self._client_factory is not None:
            self._client = self._client_factory()
        return self._client

    def list_voices(self) -> list[dict[str, str]]:
        return [{"name": v["name"], "label": v["label"]} for v in gemini_tts.list_voices()]

    def has_voice(self, name: str) -> bool:
        return name in gemini_tts.VOICE_NAMES

    def default_voice(self) -> str:
        return "Kore"

    def synthesize(self, text: str, voice: str, speed: str) -> bytes:
        return gemini_tts.synthesize_sentence(self.client, self.model, text, voice, speed)

    def cache_model(self) -> str:
        return f"{self.engine}:{self.model}"


def normalize_wav(data: bytes) -> bytes:
    """WAV を 16bit・モノラル・24kHz にそろえる（違っていれば ffmpeg で変換する）。"""
    try:
        with wave.open(io.BytesIO(data)) as w:
            fmt = (w.getsampwidth(), w.getnchannels(), w.getframerate())
    except (wave.Error, EOFError) as exc:
        raise AIError("VOICEVOX Nemo Engine から WAV ではないデータが返ってきました。") from exc
    if fmt == (gemini_tts.SAMPLE_WIDTH, gemini_tts.CHANNELS, gemini_tts.SAMPLE_RATE):
        return data
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.wav", Path(tmp) / "out.wav"
        src.write_bytes(data)
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
               "-ac", "1", "-ar", str(gemini_tts.SAMPLE_RATE), "-sample_fmt", "s16", str(dst)]  # fmt: skip
        proc = tools.run(cmd, capture_output=True, timeout=120)
        if proc.returncode != 0:
            raise AIError(
                "VOICEVOX Nemo の音声を変換できませんでした: " + proc.stderr.decode(errors="replace")[-200:]
            )
        return dst.read_bytes()


class VoicevoxTTSProvider:
    backend = "local"
    engine = "voicevox"
    model = VOICEVOX_MODEL

    def __init__(self, engine: Any, preferred_style: int | None = None) -> None:
        self.voicevox = engine
        self.preferred_style = preferred_style

    def list_voices(self) -> list[dict[str, str]]:
        return [
            {"name": str(s["id"]), "label": f"{s['speaker']} / {s['style']}"}
            for s in self.voicevox.list_styles()
        ]

    def has_voice(self, name: str) -> bool:
        return any(v["name"] == name for v in self.list_voices())

    def default_voice(self) -> str:
        voices = self.list_voices()
        if not voices:
            raise AIError(
                "VOICEVOX Nemo Engine に使える声がありません。エンジンの版が正しいか（VOICEVOX Nemo の"
                "GitHub Releases のものか）を確認してください。"
            )
        if self.preferred_style is not None and any(v["name"] == str(self.preferred_style) for v in voices):
            return str(self.preferred_style)
        return voices[0]["name"]

    def synthesize(self, text: str, voice: str, speed: str) -> bytes:
        if speed not in gemini_tts.SPEEDS:
            raise InputError(f"未対応の話す速さです: {speed}")
        try:
            style_id = int(voice)
        except ValueError:
            raise InputError(f"VOICEVOX Nemo の声ではありません: {voice}") from None
        return normalize_wav(self.voicevox.synthesize(text, style_id, speed))

    def cache_model(self) -> str:
        return f"{self.engine}:{self.model}"


# ---- 設定から作る ----
class Providers:
    """設定（AppSettings）に従って ScriptProvider / TTSProvider を作る。重いもの（LLM・エンジン）は使い回す。"""

    def __init__(
        self,
        load_app: Callable[[], AppSettings],
        client_factory: Callable[[str], Any] | None = None,
        llm_factory: Callable[[Path], Any] | None = None,
        voicevox_factory: Callable[[str, str], Any] | None = None,
    ) -> None:
        self.load_app = load_app
        self._client_factory = client_factory
        self._llm_factory = llm_factory or (lambda path: LocalLLM(path))
        self._voicevox_factory = voicevox_factory or (lambda url, exe: VoicevoxEngine(url, exe))
        self._lock = threading.Lock()
        self._clients: dict[tuple, Any] = {}
        self._llm: tuple[Path, Any] | None = None
        self._voicevox: tuple[tuple[str, str], Any] | None = None

    def client(self, backend: str, app: AppSettings | None = None) -> Any:
        app = app or self.load_app()
        if self._client_factory is not None:
            return self._client_factory(backend)
        key = (backend, app.gcp_project, app.gcp_location, app.aistudio_api_key)
        with self._lock:
            if key not in self._clients:
                self._clients[key] = get_client(backend, app)
            return self._clients[key]

    def llm(self, app: AppSettings | None = None) -> Any:
        app = app or self.load_app()
        path = resolve_model(app.local_model_dirs, app.local_model_file)
        if path is None:
            folders = "、".join(app.local_model_dirs) or "（未登録）"
            raise AIError(
                f"ローカルの GGUF 形式 AI モデルが見つかりません（探したフォルダー: {folders}）。"
                "AI 設定の「モデル」で .gguf ファイルを選んでください。"
            )
        with self._lock:
            if self._llm is not None and self._llm[0] == path:
                llm = self._llm[1]
            else:
                if self._llm is not None:
                    self._close_quietly(self._llm[1])
                llm = self._llm_factory(path)
                self._llm = (path, llm)
            # 温度は読み込み直さずに変えられるので、使うたびに今の設定にする
            if hasattr(llm, "temperature"):
                llm.temperature = app.local_temperature
            return llm

    def voicevox(self, app: AppSettings | None = None) -> Any:
        app = app or self.load_app()
        key = (app.voicevox_url, app.voicevox_exe)
        with self._lock:
            if self._voicevox is not None and self._voicevox[0] == key:
                return self._voicevox[1]
            if self._voicevox is not None:
                # 前の設定で起動したエンジンは止める
                old = self._voicevox[1]
                if hasattr(old, "stop"):
                    old.stop()
            engine = self._voicevox_factory(app.voicevox_url, app.voicevox_exe)
            self._voicevox = (key, engine)
            return engine

    def voicevox_alive(self, app: AppSettings | None = None) -> bool:
        """VOICEVOX Nemo Engine がすでに動いているか（起動はしない）。"""
        app = app or self.load_app()
        return VoicevoxEngine(app.voicevox_url, "").alive()

    def load_llm(self, app: AppSettings | None = None) -> str:
        """ローカルのモデルを読み込んでモデル名を返す（読み込んだモデルはそのまま使い回す）。"""
        llm = self.llm(app)
        if hasattr(llm, "load"):
            llm.load()
        return str(getattr(llm, "name", "GGUF"))

    def script(self) -> ScriptProvider:
        app = self.load_app()
        if app.script_backend == "local":
            return LocalScriptProvider(self.llm(app))
        return GoogleScriptProvider(self.client(app.script_backend, app), app.text_model, app.script_backend)

    def tts(self) -> TTSProvider:
        app = self.load_app()
        if app.tts_backend == "local":
            return VoicevoxTTSProvider(self.voicevox(app), app.voicevox_style_id)
        return GeminiTTSProvider(
            None, app.tts_model, app.tts_backend, client_factory=lambda: self.client(app.tts_backend, app)
        )

    @staticmethod
    def _close_quietly(obj: Any) -> None:
        try:
            obj.close()
        except Exception:  # noqa: BLE001
            pass

    def close(self) -> None:
        with self._lock:
            if self._llm is not None:
                self._close_quietly(self._llm[1])
                self._llm = None
            if self._voicevox is not None:
                engine = self._voicevox[1]
                if hasattr(engine, "stop"):
                    try:
                        engine.stop()
                    except Exception:  # noqa: BLE001
                        logger.warning("VOICEVOX Nemo Engine を止められませんでした", exc_info=True)
                self._voicevox = None
