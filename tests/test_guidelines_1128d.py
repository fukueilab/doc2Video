"""機能の追加 第4弾: 画面の文言（2-2）・完成画面のボタン（2-7）・
字幕の文字色（12-3）・BGM のフェードアウトの長さ（12-4）・シーン数の表示（12-10）。"""

import json
import subprocess

import pytest
from conftest import make_wav
from PIL import Image
from test_project_app import env  # noqa: F401 - env はフィクスチャ

from doc2video.render import compose
from doc2video.render.card import find_font
from doc2video.render.subtitles import SubtitleEvent, SubtitleStyle, build_ass
from doc2video.settings_store import AppSettings

# --- 12-3 字幕の文字色 ---


def test_text_color_in_ass_style():
    ass = build_ass([SubtitleEvent(0, 1, "字幕")], SubtitleStyle(font_path=find_font(), text_color="#FFCC00"))
    style = next(line for line in ass.splitlines() if line.startswith("Style: Default,"))
    # ASS は &HAABBGGRR（AA=00 は不透明）
    assert style.split(",")[3] == "&H0000CCFF"
    assert style.split(",")[4] == "&H0000CCFF"


def test_default_text_color_is_white():
    ass = build_ass([SubtitleEvent(0, 1, "字幕")], SubtitleStyle(font_path=find_font()))
    assert ",&H00FFFFFF,&H00FFFFFF," in ass


def test_settings_text_color(env):  # noqa: F811
    client, _, _ = env
    assert client.get("/api/settings").json()["subtitle_text_color"] == "#FFFFFF"
    assert client.put("/api/settings", json={"subtitle_text_color": "#112233"}).status_code == 200
    assert AppSettings(subtitle_text_color="#112233").subtitle_style().text_color == "#112233"
    assert client.put("/api/settings", json={"subtitle_text_color": "red"}).status_code == 400
    # 保存前の値でプレビューを描ける
    r = client.post("/api/settings/preview/subtitle", json={"subtitle_text_color": "#FF0000"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("image/")


# --- 12-4 BGM のフェードアウトの長さ ---


def _graph(tmp_path, monkeypatch, fade):
    seen = {}
    real_run = compose.tools.run

    def spy(cmd, *args, **kwargs):
        if "-/filter_complex" in cmd:
            seen["graph"] = open(cmd[cmd.index("-/filter_complex") + 1], encoding="utf-8").read()
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(compose.tools, "run", spy)
    img = tmp_path / "a.png"
    Image.new("RGB", (1920, 1080), (20, 20, 20)).save(img)
    audio = tmp_path / "v.wav"
    audio.write_bytes(make_wav(4.0))
    bgm = tmp_path / "bgm.wav"
    bgm.write_bytes(make_wav(1.0))
    out = compose.compose_video(
        [img], [4.0], audio, None, tmp_path / f"o{fade}.mp4", bgm=bgm, bgm_fade_sec=fade
    )
    info = json.loads(
        subprocess.run(
            ["ffprobe", "-v", "error", "-show_format", "-of", "json", str(out)],
            capture_output=True,
            text=True,
        ).stdout
    )
    assert float(info["format"]["duration"]) == pytest.approx(4.0, abs=0.1)
    return seen["graph"]


def test_bgm_fade_length(tmp_path, monkeypatch):
    graph = _graph(tmp_path, monkeypatch, 3.0)
    assert "afade=t=out:st=1.000:d=3.000" in graph


def test_bgm_fade_zero_has_no_fade(tmp_path, monkeypatch):
    assert "afade" not in _graph(tmp_path, monkeypatch, 0.0)


def test_bgm_fade_longer_than_video_is_capped(tmp_path, monkeypatch):
    assert "afade=t=out:st=0.000:d=4.000" in _graph(tmp_path, monkeypatch, 10.0)


def test_settings_bgm_fade(env):  # noqa: F811
    client, _, _ = env
    assert client.get("/api/settings").json()["bgm_fade_sec"] == 1.0
    assert client.put("/api/settings", json={"bgm_fade_sec": 2.5}).json()["bgm_fade_sec"] == 2.5
    assert client.put("/api/settings", json={"bgm_fade_sec": 11}).status_code == 400


# --- 画面（2-2・2-7・12-10）---


def test_page_markers(env):  # noqa: F811
    client, _, _ = env
    html = client.get("/").text
    # 2-7: 完成画面の操作はボタンで1行に
    assert '<button type="button" id="download-link">MP4 をダウンロード</button>' in html
    assert 'class="secondary" id="open-folder-done"' in html and 'class="secondary" id="edit-again"' in html
    # 2-2: ヘッダーにモデル名（内部の識別子）を出さない
    assert "台本作成: ${scriptLabel}" in html and "BACKEND_SHORT" not in html
    # 12-10: シーン数
    assert "シーンの動画になります" in html
    # 12-3・12-4: 設定の入力欄
    assert 'id="set-text-color"' in html and 'id="set-bgm-fade"' in html
