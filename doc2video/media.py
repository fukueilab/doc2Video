"""挿入する動画・画像の検証と、ffmpeg / ffprobe による情報取得・変換。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from doc2video import tools
from doc2video.ai.tts import CHANNELS, SAMPLE_RATE, SAMPLE_WIDTH, pcm_to_wav
from doc2video.errors import InputError

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}
MAX_IMAGE_BYTES = 30 * 1024 * 1024
MAX_VIDEO_BYTES = 500 * 1024 * 1024
MAX_VIDEO_SEC = 600.0
PROBE_TIMEOUT_SEC = 60


@dataclass
class VideoInfo:
    duration: float
    has_audio: bool
    width: int
    height: int


def media_kind(filename: str) -> str:
    """拡張子から image / video を判定する。どちらでもなければ InputError。"""
    suffix = Path(filename).suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return "image"
    if suffix in VIDEO_SUFFIXES:
        return "video"
    raise InputError(
        "挿入できるのは画像（PNG / JPEG / WebP）か動画（MP4 / MOV / WebM / MKV / AVI / M4V）です。"
    )


def validate_image(path: Path) -> None:
    try:
        with Image.open(path) as im:
            im.verify()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise InputError("画像を読み込めませんでした。ファイルが壊れていないか確認してください。") from exc


def _require(tool: str) -> str:
    return tools.require_tool(tool)


def probe_video(path: Path) -> VideoInfo:
    """動画の長さ・音声の有無・解像度を取る。動画として読めなければ InputError。"""
    cmd = [
        _require("ffprobe"), "-v", "error", "-show_entries",
        "format=duration:stream=codec_type,width,height,duration", "-of", "json", str(path),
    ]  # fmt: skip
    proc = tools.run(cmd, capture_output=True, timeout=PROBE_TIMEOUT_SEC)
    if proc.returncode != 0:
        raise InputError("動画を読み込めませんでした。ファイルが壊れていないか確認してください。")
    data = json.loads(proc.stdout or b"{}")
    streams = data.get("streams") or []
    videos = [s for s in streams if s.get("codec_type") == "video"]
    if not videos:
        raise InputError("映像の入っていないファイルです。動画ファイルを選んでください。")
    try:
        duration = float((data.get("format") or {}).get("duration") or videos[0].get("duration") or 0)
    except (TypeError, ValueError):
        duration = 0.0
    if duration <= 0:
        raise InputError("動画の長さを読み取れませんでした。別の形式（MP4 など）で保存し直してください。")
    if duration > MAX_VIDEO_SEC:
        raise InputError(
            f"動画が長すぎます（{duration:.0f} 秒）。{MAX_VIDEO_SEC / 60:.0f} 分以内にしてください。"
        )
    return VideoInfo(
        duration=duration,
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
        width=int(videos[0].get("width") or 0),
        height=int(videos[0].get("height") or 0),
    )


def extract_audio_wav(path: Path, duration: float) -> bytes:
    """動画の音声を 24kHz・16bit・モノラルの WAV にし、ちょうど duration 秒にそろえる（音声がなければ無音）。"""
    frames = int(round(duration * SAMPLE_RATE))
    cmd = [
        _require("ffmpeg"), "-v", "error", "-i", str(path), "-vn",
        "-ac", str(CHANNELS), "-ar", str(SAMPLE_RATE), "-f", "s16le", "-acodec", "pcm_s16le", "-",
    ]  # fmt: skip
    proc = tools.run(cmd, capture_output=True, timeout=PROBE_TIMEOUT_SEC * 5)
    # 音声トラックがない場合は ffmpeg が失敗する（出力なし）ので、無音として扱う
    pcm = proc.stdout if proc.returncode == 0 else b""
    size = frames * SAMPLE_WIDTH * CHANNELS
    pcm = pcm[:size] + b"\x00" * max(0, size - len(pcm))
    return pcm_to_wav(pcm)


def video_thumbnail(path: Path, out_path: Path) -> Path:
    """動画の最初のコマを PNG にする（確認画面のサムネイル用。1920x1080 への収め込みは呼び出し側で行う）。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [_require("ffmpeg"), "-v", "error", "-y", "-i", str(path), "-frames:v", "1", str(out_path)]
    proc = tools.run(cmd, capture_output=True, timeout=PROBE_TIMEOUT_SEC)
    if proc.returncode != 0 or not out_path.is_file():
        raise InputError("動画の最初のコマを取り出せませんでした。別の形式で保存し直してください。")
    return out_path


AUDIO_SUFFIXES = {".mp3", ".wav", ".m4a", ".aac", ".ogg"}
MAX_AUDIO_BYTES = 30 * 1024 * 1024


def probe_audio(path: Path) -> float:
    """音声ファイルの長さ（秒）を返す。音声として読めなければ InputError。"""
    if path.suffix.lower() not in AUDIO_SUFFIXES:
        raise InputError("BGM には MP3 / WAV / M4A / AAC / OGG の音声ファイルを選んでください。")
    cmd = [
        _require("ffprobe"), "-v", "error", "-show_entries", "format=duration:stream=codec_type",
        "-of", "json", str(path),
    ]  # fmt: skip
    proc = tools.run(cmd, capture_output=True, timeout=PROBE_TIMEOUT_SEC)
    data = json.loads(proc.stdout or b"{}") if proc.returncode == 0 else {}
    streams = data.get("streams") or []
    if not any(s.get("codec_type") == "audio" for s in streams):
        raise InputError("音声ファイルとして読み込めませんでした。別の形式で保存し直してください。")
    try:
        duration = float((data.get("format") or {}).get("duration") or 0)
    except (TypeError, ValueError):
        duration = 0.0
    if duration <= 0:
        raise InputError("音声の長さを読み取れませんでした。別の形式で保存し直してください。")
    return duration
