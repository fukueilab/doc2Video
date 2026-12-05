"""Gemini-TTS による1文ごとの音声合成。"""

from __future__ import annotations

import io
import logging
import time
import wave
from typing import Any

from google.genai import types

from doc2video.errors import AIError, InputError

logger = logging.getLogger(__name__)

SAMPLE_RATE = 24_000
# 再試行の待ち時間（秒）。n 回目の再試行の前に n 倍待つ。テストでは 0 にする
RETRY_WAIT_SEC = 1.0
SAMPLE_WIDTH = 2
CHANNELS = 1

VOICES: list[dict[str, str]] = [
    {"name": "Achird", "label": "Achird（男性・親しみやすい）", "gender": "male"},
    {"name": "Achernar", "label": "Achernar（女性・やわらかい）", "gender": "female"},
    {"name": "Kore", "label": "Kore（女性・落ち着いた）", "gender": "female"},
    {"name": "Puck", "label": "Puck（男性・明るい）", "gender": "male"},
    {"name": "Aoede", "label": "Aoede（女性・軽やか）", "gender": "female"},
    {"name": "Charon", "label": "Charon（男性・説明向き）", "gender": "male"},
]
VOICE_NAMES = {v["name"] for v in VOICES}

SPEEDS = ("slow", "normal", "fast")
_SPEED_STYLE = {
    "slow": "落ち着いたアナウンサー口調で、ややゆっくり、はっきりと",
    "normal": "聞き取りやすいアナウンサー口調で、自然な速さで",
    "fast": "聞き取りやすいアナウンサー口調で、テンポよく、やや速めに",
}
SAMPLE_TEXT = "こんにちは。この声で、資料の内容をわかりやすくご説明します。"


def list_voices() -> list[dict[str, str]]:
    return VOICES


def pcm_to_wav(pcm: bytes, rate: int = SAMPLE_RATE) -> bytes:
    """16bit・モノラルの PCM に WAV ヘッダを付ける。"""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(CHANNELS)
        w.setsampwidth(SAMPLE_WIDTH)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def wav_duration(wav: bytes) -> float:
    with wave.open(io.BytesIO(wav)) as w:
        return w.getnframes() / w.getframerate()


def _parse_rate(mime: str | None) -> int:
    for token in (mime or "").split(";"):
        key, _, value = token.strip().partition("=")
        if key == "rate" and value.isdigit():
            return int(value)
    return SAMPLE_RATE


def extract_wav(response: Any) -> bytes:
    """TTS の応答から WAV を取り出す。WAV（RIFF）でも生の PCM でも受け付ける。"""
    candidates = getattr(response, "candidates", None) or []
    if not candidates or not getattr(candidates[0], "content", None) or not candidates[0].content.parts:
        feedback = getattr(response, "prompt_feedback", None)
        reason = getattr(feedback, "block_reason", None) if feedback else None
        if reason:
            raise AIError(
                f"安全フィルタでブロックされたため音声が作れませんでした（{reason}）。原稿を言い換えてください。"
            )
        finish = getattr(candidates[0], "finish_reason", None) if candidates else None
        raise AIError(f"音声データが返ってきませんでした（finish_reason={finish}）。")
    for part in candidates[0].content.parts:
        inline = getattr(part, "inline_data", None)
        if inline is None or not inline.data:
            continue
        data: bytes = inline.data
        if data[:4] == b"RIFF":
            with wave.open(io.BytesIO(data)) as w:
                if (w.getsampwidth(), w.getnchannels()) != (SAMPLE_WIDTH, CHANNELS):
                    raise AIError("想定外の音声形式が返ってきました（16bit・モノラルではありません）。")
                rate = w.getframerate()
                frames = w.readframes(w.getnframes())
            if rate != SAMPLE_RATE:
                raise AIError(f"想定外のサンプリングレートの音声が返ってきました（{rate}Hz）。")
            return pcm_to_wav(frames, rate)
        rate = _parse_rate(getattr(inline, "mime_type", None))
        if rate != SAMPLE_RATE:
            raise AIError(f"想定外のサンプリングレートの音声が返ってきました（{rate}Hz）。")
        return pcm_to_wav(data, rate)
    raise AIError("音声データが返ってきませんでした。")


def _tts_config(voice: str) -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        temperature=0,
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice))
        ),
    )


def synthesize_sentence(
    client: Any, model: str, text: str, voice: str, speed: str, retries: int = 2
) -> bytes:
    """1文を音声にして WAV を返す。失敗したら retries 回まで再試行する。"""
    if voice not in VOICE_NAMES:
        raise InputError(f"未対応の声です: {voice}")
    if speed not in SPEEDS:
        raise InputError(f"未対応の話す速さです: {speed}")
    # Gemini 3.8 TTS は本文を逐語として読むので、話し方の指示は speech_metadata に入れる。
    contents = [
        types.Content(
            role="user",
            parts=[types.Part(text=text, speech_metadata=types.SpeechMetadata(style=_SPEED_STYLE[speed]))],
        )
    ]
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            response = client.models.generate_content(
                model=model, contents=contents, config=_tts_config(voice)
            )
            return extract_wav(response)
        except Exception as exc:  # noqa: BLE001 - 一時的な失敗は再試行する
            last_error = exc
            if attempt < retries:
                logger.warning("音声合成に失敗したため再試行します（%d/%d）: %s", attempt + 1, retries, exc)
                if RETRY_WAIT_SEC:
                    time.sleep(RETRY_WAIT_SEC * (attempt + 1))
    from doc2video.ai.client import describe_error

    assert last_error is not None
    raise AIError(describe_error(last_error)) from last_error
