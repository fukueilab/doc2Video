import json
import subprocess
from pathlib import Path

import pytest
from conftest import make_wav
from PIL import Image

from doc2video.ai.script import Card
from doc2video.ai.tts import wav_duration
from doc2video.render.card import find_font, fit_image, render_card
from doc2video.render.compose import (
    build_scene_audio,
    compose_video,
    concat_wavs,
    silence_wav,
)
from doc2video.render.subtitles import (
    SubtitleEvent,
    SubtitleStyle,
    build_ass,
    build_events,
    format_ass_time,
    scene_duration,
    split_caption,
)

NL = "\\N"  # ASS の改行


class TestSubtitles:
    def test_scene_duration(self):
        assert scene_duration([1.0, 2.0]) == pytest.approx(0.5 + 3.0 + 0.3 + 0.5)
        assert scene_duration([1.0]) == pytest.approx(2.0)

    def test_empty_scene_is_three_seconds(self):
        assert scene_duration([]) == 3.0

    def test_split_caption_short(self):
        style = SubtitleStyle(font_path=find_font())
        assert split_caption("短い文。", 2.0, style) == [("短い文。", 2.0)]

    def test_split_caption_long_distributes_time(self):
        style = SubtitleStyle(font_path=find_font())
        text = "あ" * 60 + "い" * 40  # 24 字 × 2 行ずつ → 3 枚
        chunks = split_caption(text, 10.0, style)
        assert len(chunks) == 3
        assert "".join(t.replace(NL, "") for t, _ in chunks) == text
        assert sum(d for _, d in chunks) == pytest.approx(10.0)
        for t, d in chunks:
            assert d == pytest.approx(10.0 * len(t.replace(NL, "")) / 100)

    def test_build_events_timeline(self):
        events = build_events([[("一。", 1.0), ("二。", 2.0)], [], [("三。", 1.5)]])
        assert [e.text for e in events] == ["一。", "二。", "三。"]
        assert events[0].start == pytest.approx(0.5)
        assert events[0].end == pytest.approx(1.5)
        assert events[1].start == pytest.approx(1.8)
        assert events[1].end == pytest.approx(3.8)
        # 1シーン目 4.3 秒、2シーン目（空）3 秒
        assert events[2].start == pytest.approx(4.3 + 3.0 + 0.5)
        assert events[2].end == pytest.approx(4.3 + 3.0 + 0.5 + 1.5)

    def test_build_events_wraps_two_lines(self):
        events = build_events([[("あ" * 30, 3.0)]])
        assert events[0].text == "あ" * 24 + "\\N" + "あ" * 6

    def test_build_events_splits_long_sentence(self):
        events = build_events([[("あ" * 96, 4.0)]])
        assert len(events) == 2
        assert events[0].end == pytest.approx(events[1].start)
        assert events[1].end == pytest.approx(0.5 + 4.0)

    def test_format_ass_time(self):
        assert format_ass_time(0) == "0:00:00.00"
        assert format_ass_time(3661.5) == "1:01:01.50"
        assert format_ass_time(12.346) == "0:00:12.35"
        assert format_ass_time(59.999) == "0:01:00.00"

    def test_build_ass(self):
        ass = build_ass([SubtitleEvent(0.5, 1.5, "こんにちは")], SubtitleStyle(font_path=find_font()))
        assert "[Script Info]" in ass
        assert "PlayResX: 1920" in ass and "PlayResY: 1080" in ass
        assert "[V4+ Styles]" in ass and "Yu Gothic" in ass
        assert "Dialogue: 0,0:00:00.50,0:00:01.50" in ass
        assert "こんにちは" in ass


class TestCard:
    def test_find_font(self):
        assert find_font().exists()

    def test_find_font_explicit_missing(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            find_font(str(tmp_path / "nofont.ttf"))

    def test_render_card(self, tmp_path):
        out = render_card(
            Card(title="見出しのテスト", bullets=["一つ目の項目", "二つ目の項目", "三つ目の項目"]),
            tmp_path / "card.png",
            find_font(),
        )
        with Image.open(out) as im:
            assert im.size == (1920, 1080)
            # 背景一色ではない（文字が描かれている）
            assert len(im.convert("L").getcolors(maxcolors=100000) or []) > 2

    def test_fit_portrait_image(self, tmp_path):
        src = tmp_path / "tall.png"
        Image.new("RGB", (1000, 2000), (255, 0, 0)).save(src)
        out = fit_image(src, tmp_path / "fit.png")
        with Image.open(out) as im:
            assert im.size == (1920, 1080)
            rgb = im.convert("RGB")
            assert rgb.getpixel((960, 540)) == (255, 0, 0)
            assert rgb.getpixel((10, 540)) != (255, 0, 0)  # 左右に余白


class TestAudio:
    def test_silence_and_concat(self):
        assert wav_duration(silence_wav(1.25)) == pytest.approx(1.25, abs=0.001)
        joined = concat_wavs([make_wav(0.5), silence_wav(0.3), make_wav(0.2)])
        assert wav_duration(joined) == pytest.approx(1.0, abs=0.001)

    def test_scene_audio_matches_scene_duration(self):
        audio = build_scene_audio([make_wav(1.0), make_wav(2.0)])
        assert wav_duration(audio) == pytest.approx(scene_duration([1.0, 2.0]), abs=0.001)

    def test_empty_scene_audio(self):
        assert wav_duration(build_scene_audio([])) == pytest.approx(3.0, abs=0.001)


def _ffprobe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True,
        check=True,
    )
    return json.loads(out.stdout)


class TestCompose:
    def test_two_scenes_to_mp4(self, tmp_path):
        imgs = []
        for i, color in enumerate([(200, 30, 30), (30, 30, 200)]):
            p = tmp_path / f"img{i}.png"
            Image.new("RGB", (1920, 1080), color).save(p)
            imgs.append(p)
        durations = [1.0, 1.5]
        audio = tmp_path / "audio.wav"
        audio.write_bytes(concat_wavs([silence_wav(1.0), make_wav(1.5)]))
        ass = tmp_path / "subs.ass"
        ass.write_text(
            build_ass([SubtitleEvent(0.2, 0.9, "字幕テスト")], SubtitleStyle(font_path=find_font())),
            encoding="utf-8",
        )
        out = compose_video(imgs, durations, audio, ass, tmp_path / "out.mp4")
        info = _ffprobe(out)
        video = [s for s in info["streams"] if s["codec_type"] == "video"]
        audio_streams = [s for s in info["streams"] if s["codec_type"] == "audio"]
        assert video and audio_streams
        assert (video[0]["width"], video[0]["height"]) == (1920, 1080)
        assert video[0]["codec_name"] == "h264"
        assert audio_streams[0]["codec_name"] == "aac"
        assert float(info["format"]["duration"]) == pytest.approx(2.5, abs=0.1)


def test_compose_handles_apostrophe_in_image_dir(tmp_path):
    d = tmp_path / "it's here"
    d.mkdir()
    img = d / "a.png"
    Image.new("RGB", (1920, 1080), (10, 120, 10)).save(img)
    audio = d / "a.wav"
    audio.write_bytes(silence_wav(1.0))
    out = compose_video([img], [1.0], audio, None, tmp_path / "out" / "o.mp4")
    assert float(_ffprobe(out)["format"]["duration"]) == pytest.approx(1.0, abs=0.1)
