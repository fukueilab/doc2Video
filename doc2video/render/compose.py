"""音声の連結と、ffmpeg による MP4 合成。"""

from __future__ import annotations

import io
import logging
import wave
from pathlib import Path

from doc2video import tools
from doc2video.ai.tts import CHANNELS, SAMPLE_RATE, SAMPLE_WIDTH, pcm_to_wav
from doc2video.render.subtitles import EMPTY_SCENE_SEC, SCENE_PAD, SENTENCE_GAP

logger = logging.getLogger(__name__)

FPS = 30
FFMPEG_TIMEOUT_SEC = 1800
BGM_TARGET_LUFS = -16
# 書き出す音声（AAC）のビットレート。ナレーション（24kHz・モノラル）と BGM には 128kbps で足りる
AUDIO_BITRATE = "128k"


def ffmpeg_available() -> bool:
    return tools.ffmpeg_available()


def _silence_frames(sec: float) -> int:
    return int(round(sec * SAMPLE_RATE))


def silence_wav(sec: float) -> bytes:
    return pcm_to_wav(b"\x00" * SAMPLE_WIDTH * CHANNELS * _silence_frames(sec))


def _pcm_of(wav_bytes: bytes) -> bytes:
    with wave.open(io.BytesIO(wav_bytes)) as w:
        if (w.getframerate(), w.getsampwidth(), w.getnchannels()) != (SAMPLE_RATE, SAMPLE_WIDTH, CHANNELS):
            raise ValueError("連結できるのは 24kHz・16bit・モノラルの WAV だけです")
        return w.readframes(w.getnframes())


def concat_wavs(wavs: list[bytes]) -> bytes:
    return pcm_to_wav(b"".join(_pcm_of(w) for w in wavs))


def build_scene_audio(sentence_wavs: list[bytes], lead: float = SCENE_PAD, tail: float = SCENE_PAD) -> bytes:
    """シーンの音声を作る（前に lead 秒・後に tail 秒・文間 0.3 秒の無音。空なら 3 秒の無音）。"""
    if not sentence_wavs:
        return silence_wav(EMPTY_SCENE_SEC)
    parts: list[bytes] = [silence_wav(lead)]
    for i, wav in enumerate(sentence_wavs):
        if i > 0:
            parts.append(silence_wav(SENTENCE_GAP))
        parts.append(wav)
    parts.append(silence_wav(tail))
    return concat_wavs(parts)


def _filter_path(path: Path) -> str:
    """フィルタ引数（単一引用符の中）用のパス。Windows のドライブ文字の : を逃がす。"""
    text = path.resolve().as_posix()
    if "'" in text:
        raise RuntimeError(f"フォルダー名に ' を含むパスは ffmpeg の字幕フィルタで扱えません: {text}")
    return text.replace(":", "\\:")


VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}
_FIT = "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2,setsar=1"


def is_video(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_SUFFIXES


def segment_frames(durations: list[float], fps: int = FPS) -> list[int]:
    """各シーンのフレーム数。累積の境界を丸めて決めるので、シーン数が多くても音声・字幕とずれが積み重ならない。"""
    frames: list[int] = []
    elapsed = 0.0
    prev = 0
    for dur in durations:
        elapsed += dur
        boundary = round(elapsed * fps)
        frames.append(max(1, boundary - prev))
        prev = prev + frames[-1]
    return frames


def compose_video(
    images: list[Path],
    durations: list[float],
    audio_wav: Path,
    ass_path: Path | None,
    out_path: Path,
    fonts_dir: Path | None = None,
    bgm: Path | None = None,
    bgm_volume: float = 0.15,
    bgm_fade_sec: float = 1.0,
) -> Path:
    """画像・動画（各 duration 秒）と音声・字幕から 1920×1080・30fps の MP4 を作る。

    images には静止画と動画（拡張子で判定）を混ぜてよい。動画は元の音声を使わず、尺より短ければ
    最後のコマで止めて延ばし、長ければ尺で切る。音声は audio_wav だけを使う。
    """
    if not ffmpeg_available():
        raise RuntimeError(tools.MISSING_HELP)
    if len(images) != len(durations) or not images:
        raise ValueError("画像と尺の数が一致していません")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    inputs: list[str] = []
    chains: list[str] = []
    for i, (src, frames) in enumerate(zip(images, segment_frames(durations), strict=True)):
        # 入力は少し長めに用意し、trim でフレーム数ちょうどに切る
        d = f"{frames / FPS + 0.5:.3f}"
        if is_video(src):
            inputs += ["-i", str(src.resolve())]
            chains.append(
                f"[{i}:v]{_FIT},fps={FPS},tpad=stop_mode=clone:stop_duration={d},"
                f"trim=end_frame={frames},setpts=PTS-STARTPTS,format=yuv420p[v{i}]"
            )
        else:
            inputs += ["-loop", "1", "-framerate", str(FPS), "-t", d, "-i", str(src.resolve())]
            chains.append(
                f"[{i}:v]{_FIT},fps={FPS},trim=end_frame={frames},setpts=PTS-STARTPTS,format=yuv420p[v{i}]"
            )
    joined = "".join(f"[v{i}]" for i in range(len(images)))
    tail = f"{joined}concat=n={len(images)}:v=1:a=0"
    if ass_path is not None:
        # 字幕ファイルは ffmpeg の作業ディレクトリからの相対名で渡し、パス中の記号のエスケープ問題を避ける
        if not ass_path.name.replace(".", "").replace("_", "").replace("-", "").isalnum():
            raise ValueError(f"字幕ファイル名は英数字にしてください: {ass_path.name}")
        tail += f",subtitles=filename='{ass_path.name}'"
        if fonts_dir is not None:
            tail += f":fontsdir='{_filter_path(fonts_dir)}'"
    tail += ",format=yuv420p[vout]"
    total = sum(durations)
    audio_index = len(images)
    audio_map = f"{audio_index}:a:0"
    graph_parts = [*chains, tail]
    if bgm is not None:
        # BGM はループさせて小さく流し、動画の長さで切って最後の bgm_fade_sec 秒でフェードアウトする（0 ならしない）
        fade = min(max(0.0, bgm_fade_sec), total)
        fade_filter = f",afade=t=out:st={max(0.0, total - fade):.3f}:d={fade:.3f}" if fade > 0 else ""
        graph_parts.append(
            # 曲ごとの音量差をなくすため、先にラウドネスを -16 LUFS にそろえてから比率をかける
            f"[{audio_index + 1}:a]atrim=0:{total:.3f},asetpts=PTS-STARTPTS,"
            f"loudnorm=I={BGM_TARGET_LUFS}:LRA=11:TP=-2,"
            f"aformat=sample_rates=48000:channel_layouts=stereo,"
            f"volume={max(0.0, bgm_volume):.3f}"
            f"{fade_filter}[bgm]"
        )
        graph_parts.append(
            f"[{audio_index}:a]aformat=sample_rates=48000:channel_layouts=stereo[voice];"
            "[voice][bgm]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aout]"
        )
        audio_map = "[aout]"
    graph = ";\n".join(graph_parts)
    # シーン数が多いとコマンドラインが長くなるので、フィルタグラフはファイルで渡す（ffmpeg 7 以降の -/ 構文）
    graph_file = out_path.with_suffix(".filter.txt").resolve()
    graph_file.write_text(graph, encoding="utf-8")

    tmp_out = out_path.with_name(out_path.stem + ".tmp.mp4")
    bgm_inputs = ["-stream_loop", "-1", "-i", str(bgm.resolve())] if bgm is not None else []
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        *inputs,
        "-i", str(audio_wav.resolve()),
        *bgm_inputs,
        "-/filter_complex", str(graph_file),
        "-map", "[vout]", "-map", audio_map,
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(FPS),
        "-c:a", "aac", "-b:a", AUDIO_BITRATE,
        "-t", f"{total:.3f}",
        "-movflags", "+faststart",
        str(tmp_out.resolve()),
    ]  # fmt: skip
    logger.info("ffmpeg で動画を合成します（%.1f 秒、%d シーン）", total, len(images))
    cwd = ass_path.parent if ass_path is not None else None
    try:
        proc = tools.run(cmd, capture_output=True, timeout=FFMPEG_TIMEOUT_SEC, cwd=cwd)
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace")[-1500:]
            raise RuntimeError(f"ffmpeg での動画合成に失敗しました: {err}")
        tmp_out.replace(out_path)
    except BaseException:
        # 中止・失敗のときは、書きかけの動画を保存フォルダーに残さない
        tmp_out.unlink(missing_ok=True)
        raise
    finally:
        graph_file.unlink(missing_ok=True)
    return out_path


PREVIEW_TEXT = "これは字幕のプレビューです。設定した文字数で左から並び、あふれると次の行に送られます。"


def render_subtitle_preview(style, out_path: Path, text: str = PREVIEW_TEXT) -> Path:
    """設定画面用に、灰色の背景に字幕を焼き込んだ 1 枚の画像（1920×1080）を作る。"""
    from PIL import Image

    from doc2video.render.subtitles import build_ass, build_events

    work = out_path.parent
    bg = work / "preview_bg.png"
    Image.new("RGB", (1920, 1080), (120, 130, 145)).save(bg)
    events = build_events([[(text, 4.0)]], [5.0], style)[:1]
    ass = work / "preview.ass"
    ass.write_text(build_ass(events, style), encoding="utf-8")
    vf = f"subtitles=filename='{ass.name}':fontsdir='{_filter_path(style.font_path.parent)}'"
    start = f"{events[0].start + 0.1:.2f}" if events else "0"
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-loop", "1", "-t", "6", "-i", bg.name,
        "-vf", vf, "-ss", start, "-frames:v", "1", out_path.name,
    ]  # fmt: skip
    proc = tools.run(cmd, capture_output=True, timeout=120, cwd=work)
    if proc.returncode != 0:
        raise RuntimeError(
            "字幕のプレビューを作れませんでした: " + proc.stderr.decode("utf-8", errors="replace")[-500:]
        )
    return out_path
