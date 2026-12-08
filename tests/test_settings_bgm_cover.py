"""設定・字幕の見た目・BGM・表紙・動画一覧（長さ・コピー・削除）のテスト。"""

import io
import json
import subprocess
from pathlib import Path

import pytest
from conftest import FakeClient
from fastapi.testclient import TestClient
from PIL import Image

from doc2video import tools
from doc2video.app import create_app
from doc2video.config import Settings, load_settings
from doc2video.errors import InputError
from doc2video.formatting import format_length
from doc2video.render.card import find_font, list_japanese_fonts, render_cover
from doc2video.render.subtitles import SubtitleEvent, SubtitleStyle, build_ass, split_caption, wrap_text
from doc2video.settings_store import AppSettings, SettingsStore


def _style(**kw) -> SubtitleStyle:
    return SubtitleStyle(font_path=find_font(), **kw)


def make_tone(path: Path, seconds: float, freq: int = 440) -> Path:
    subprocess.run(
        [
            tools.require_tool("ffmpeg"),
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq}:duration={seconds}",
            str(path),
        ],
        check=True,
    )
    return path


# ---- 環境変数 ----


def test_env_prefix_d2v():
    s = load_settings({"D2V_AI_BACKEND": "aistudio", "D2V_TEXT_MODEL": "m1"})
    assert s.ai_backend == "aistudio"
    assert s.text_model == "m1"


# ---- 長さの表示 ----


@pytest.mark.parametrize(
    "sec,label",
    [
        (144, "02分24秒"),
        (59, "00分59秒"),
        (59.6, "01分00秒"),
        (600, "10分00秒"),
        (3600, "1時間0分0秒"),
        (3661, "1時間1分1秒"),
        (10799, "2時間59分59秒"),
    ],
)
def test_format_length(sec, label):
    assert format_length(sec) == label


# ---- 字幕 ----


class TestSubtitleWrap:
    def test_fills_first_line_greedily(self):
        style = _style(line_chars=10)
        lines = wrap_text("あ" * 15, style)
        assert lines == ["あ" * 10, "あ" * 5]

    def test_half_width_fits_more(self):
        style = _style(line_chars=10)
        lines = wrap_text("a" * 15, style)
        assert len(lines) == 1

    def test_does_not_break_inside_english_word(self):
        style = _style(line_chars=10)
        lines = wrap_text("今日はあいうSpreadsheetを使います", style)
        assert any(line.startswith("Spreadsheet") or "Spreadsheet" in line for line in lines)
        assert all("Spread" not in line or "Spreadsheet" in line for line in lines)

    def test_no_punctuation_at_line_start(self):
        style = _style(line_chars=10)
        lines = wrap_text("あ" * 10 + "、いうえお。", style)
        assert not any(line.startswith(("、", "。")) for line in lines)

    def test_split_caption_two_lines_per_card(self):
        style = _style(line_chars=10)
        chunks = split_caption("あ" * 25, 5.0, style)
        assert [len(t.replace("\\N", "")) for t, _ in chunks] == [20, 5]
        assert chunks[0][0].count("\\N") == 1
        assert sum(d for _, d in chunks) == pytest.approx(5.0)
        assert chunks[0][1] == pytest.approx(4.0)


class TestAss:
    def test_single_background_for_multiline(self):
        style = _style(line_chars=10, font_size=50, bg_color="#112233", bg_opacity=80)
        ass = build_ass([SubtitleEvent(1.0, 2.0, "一行目\\N二行目")], style)
        dialogues = [line for line in ass.splitlines() if line.startswith("Dialogue:")]
        boxes = [d for d in dialogues if "\\p1" in d]
        texts = [d for d in dialogues if "\\p1" not in d]
        assert len(boxes) == 1 and len(texts) == 1
        assert boxes[0].startswith("Dialogue: 0,") and texts[0].startswith("Dialogue: 1,")
        # 背景色（BGR）と不透明度 80% → アルファ 0x33
        assert "&H332211&" in boxes[0]
        assert "\\1a&H33&" in boxes[0]
        # 2行分の高さの矩形（1行より高い）
        one = build_ass([SubtitleEvent(1.0, 2.0, "一行目")], style)
        h2 = _box_height(boxes[0])
        h1 = _box_height([d for d in one.splitlines() if "\\p1" in d][0])
        assert h2 > h1 * 1.6
        # 文字は左上基準で置く（左揃え）
        assert "\\an7" in texts[0]
        assert ",50," in ass  # フォントサイズ

    def test_box_width_fixed_by_line_chars(self):
        style = _style(line_chars=10, font_size=50)
        a = build_ass([SubtitleEvent(0, 1, "短")], style)
        b = build_ass([SubtitleEvent(0, 1, "とても長い字幕の一行")], style)
        assert _box_width(a) == _box_width(b)


def _drawing(dialogue: str) -> list[str]:
    import re

    return re.search(r"\}(m [^{]*)\{", dialogue).group(1).split()


def _box_height(dialogue: str) -> float:
    # 描画コマンドは「m x y l x y l x y l x y」の形（命令・x・y の3つ組）
    pts = _drawing(dialogue)
    ys = [float(pts[i]) for i in range(2, len(pts), 3)]
    return max(ys) - min(ys)


def _box_width(ass: str) -> float:
    box = [d for d in ass.splitlines() if "\\p1" in d][0]
    pts = _drawing(box)
    xs = [float(pts[i]) for i in range(1, len(pts), 3)]
    return max(xs) - min(xs)


# ---- 設定 ----


class TestSettingsStore:
    def test_defaults(self, tmp_path):
        s = SettingsStore(tmp_path).load()
        assert s.subtitle_line_chars == 24
        assert s.subtitle_font_size == 56
        assert s.subtitle_bg_color == "#000000"
        assert s.subtitle_bg_opacity == 50
        assert s.bgm_volume == 15
        assert s.bgm_file is None

    def test_update_and_reload(self, tmp_path):
        store = SettingsStore(tmp_path)
        store.update({"subtitle_line_chars": 20, "subtitle_bg_color": "#FF0000"})
        assert SettingsStore(tmp_path).load().subtitle_line_chars == 20
        assert SettingsStore(tmp_path).load().subtitle_bg_color == "#FF0000"

    @pytest.mark.parametrize(
        "patch",
        [
            {"subtitle_line_chars": 5},
            {"subtitle_font_size": 200},
            {"subtitle_bg_color": "red"},
            {"bgm_volume": 90},
            {"subtitle_bg_opacity": 101},
        ],
    )
    def test_invalid(self, tmp_path, patch):
        with pytest.raises(InputError):
            SettingsStore(tmp_path).update(patch)

    def test_missing_font_falls_back(self, tmp_path):
        s = AppSettings(subtitle_font=str(tmp_path / "nofont.ttf"))
        style = s.subtitle_style()
        assert style.font_path.exists()


def test_list_japanese_fonts():
    fonts = list_japanese_fonts()
    assert fonts and all(Path(f["path"]).exists() for f in fonts)
    assert all(f["name"] for f in fonts)


# ---- 表紙 ----


class TestCover:
    def test_cover_with_color(self, tmp_path):
        out = render_cover(
            "タイトルです", "サブタイトル", tmp_path / "c.png", find_font(), bg_color="#204080"
        )
        with Image.open(out) as im:
            assert im.size == (1920, 1080)
            assert im.convert("RGB").getpixel((5, 5)) == (0x20, 0x40, 0x80)

    def test_cover_with_image(self, tmp_path):
        bg = tmp_path / "bg.png"
        Image.new("RGB", (800, 600), (0, 200, 0)).save(bg)
        out = render_cover("タイトル", "", tmp_path / "c.png", find_font(), bg_image=bg)
        with Image.open(out) as im:
            r, g, b = im.convert("RGB").getpixel((5, 540))
            assert g > r and g > b

    def test_cover_broken_image_uses_color(self, tmp_path):
        bg = tmp_path / "bg.png"
        bg.write_bytes(b"broken")
        out = render_cover("タイトル", "", tmp_path / "c.png", find_font(), bg_color="#000000", bg_image=bg)
        with Image.open(out) as im:
            assert im.convert("RGB").getpixel((5, 5)) == (0, 0, 0)


# ---- BGM の合成 ----


def test_compose_with_bgm_loops_and_fades(tmp_path):
    from doc2video.render.compose import compose_video, silence_wav

    img = tmp_path / "a.png"
    Image.new("RGB", (1920, 1080), (30, 30, 30)).save(img)
    voice = tmp_path / "v.wav"
    voice.write_bytes(silence_wav(5.0))
    bgm = make_tone(tmp_path / "bgm.wav", 2.0)
    out = compose_video([img], [5.0], voice, None, tmp_path / "o.mp4", bgm=bgm, bgm_volume=0.3)

    def mean_volume(start: float, length: float) -> float:
        r = subprocess.run(
            [
                tools.require_tool("ffmpeg"),
                "-v",
                "info",
                "-ss",
                str(start),
                "-t",
                str(length),
                "-i",
                str(out),
                "-vn",
                "-af",
                "volumedetect",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
        )
        line = [x for x in r.stderr.splitlines() if "mean_volume" in x][0]
        return float(line.split("mean_volume:")[1].split("dB")[0])

    # ループしているので 2 秒以降も鳴っている
    assert mean_volume(2.5, 1.0) > -60
    # 最後の 1 秒はフェードアウトで小さくなる
    assert mean_volume(4.6, 0.35) < mean_volume(3.0, 0.5) - 3


# ---- API ----


def _handler(prompt, n):
    if "表紙" in prompt:
        return {
            "title": "AI の表紙タイトル",
            "subtitle": "副題です",
            "intro": "この動画では資料の要点をご紹介します。",
        }
    return [
        {"title": "見出し", "bullets": ["要点"], "narration": "一つ目のシーンです。"},
        {"title": "まとめ", "bullets": [], "narration": "二つ目のシーンです。"},
    ]


@pytest.fixture
def api(tmp_path):
    fake = FakeClient(_handler, tts_seconds=0.4)
    settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data" / "projects")
    client = TestClient(create_app(settings=settings, client_factory=lambda: fake, run_sync=True))
    return client, fake


def _create(client, **extra):
    data = {
        "kind": "text",
        "text": "資料の本文です。",
        "target_minutes": "2",
        "voice": "Kore",
        "speed": "normal",
    }
    data.update({k: v for k, v in extra.items() if k != "files"})
    r = client.post("/api/projects", data=data, files=extra.get("files"))
    return r


class TestProjectList:
    def test_list_shows_length(self, api):
        client, _ = api
        pid = _create(client).json()["id"]
        row = next(r for r in client.get("/api/projects").json() if r["id"] == pid)
        assert row["target_minutes"] == 2
        assert row["length_label"] == "02分00秒"
        assert row["length_is_target"] is True
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        row = next(r for r in client.get("/api/projects").json() if r["id"] == pid)
        assert row["length_is_target"] is False
        assert row["duration_sec"] == pytest.approx(
            sum(s["duration_sec"] for s in client.get(f"/api/projects/{pid}").json()["scenes"])
        )

    def test_copy(self, api):
        client, _ = api
        pid = _create(client).json()["id"]
        client.post(f"/api/projects/{pid}/render")
        r = client.post(f"/api/projects/{pid}/copy")
        assert r.status_code == 200, r.text
        new_id = r.json()["id"]
        assert new_id != pid
        orig = client.get(f"/api/projects/{pid}").json()
        copy = client.get(f"/api/projects/{new_id}").json()
        assert copy["title"] == orig["title"] + "（コピー）"
        assert len(copy["scenes"]) == len(orig["scenes"])
        assert copy["status"] == "done"
        assert client.get(f"/api/projects/{new_id}/video").status_code == 200
        assert client.get(f"/api/projects/{new_id}/scenes/0/image").status_code == 200

    def test_delete(self, api):
        client, _ = api
        pid = _create(client).json()["id"]
        pdir = client.app.state.store.dir(pid)
        assert pdir.is_dir()
        assert client.delete(f"/api/projects/{pid}").status_code == 200
        assert not pdir.exists()
        assert client.get(f"/api/projects/{pid}").status_code == 404
        assert client.delete(f"/api/projects/{pid}").status_code == 404

    def test_delete_and_copy_running_409(self, api):
        client, _ = api
        pid = _create(client).json()["id"]
        store = client.app.state.store
        p = store.load(pid)
        p.status = "rendering"
        store.save(p)
        assert client.delete(f"/api/projects/{pid}").status_code == 409
        assert client.post(f"/api/projects/{pid}/copy").status_code == 409


class TestSettingsApi:
    def test_get_put(self, api):
        client, _ = api
        assert client.get("/api/settings").json()["subtitle_line_chars"] == 24
        r = client.put("/api/settings", json={"subtitle_line_chars": 18, "subtitle_font_size": 60})
        assert r.status_code == 200
        assert client.get("/api/settings").json()["subtitle_font_size"] == 60
        assert client.put("/api/settings", json={"subtitle_bg_color": "blue"}).status_code == 400

    def test_fonts_and_previews(self, api):
        client, _ = api
        assert client.get("/api/settings/fonts").json()
        for kind in ("subtitle", "cover"):
            r = client.get(f"/api/settings/preview/{kind}")
            assert r.status_code == 200
            with Image.open(io.BytesIO(r.content)) as im:
                assert im.size[0] > 0

    def test_bgm_upload_and_remove(self, api, tmp_path):
        client, _ = api
        tone = make_tone(tmp_path / "t.mp3", 1.0)
        r = client.post("/api/settings/bgm", files={"file": ("t.mp3", tone.read_bytes(), "audio/mpeg")})
        assert r.status_code == 200, r.text
        assert client.get("/api/settings").json()["bgm_file"]
        assert client.get("/api/settings/bgm").status_code == 200
        assert client.delete("/api/settings/bgm").status_code == 200
        assert client.get("/api/settings").json()["bgm_file"] is None

    def test_bgm_rejects_non_audio(self, api):
        client, _ = api
        r = client.post("/api/settings/bgm", files={"file": ("x.mp3", b"not audio", "audio/mpeg")})
        assert r.status_code == 400

    def test_cover_image_upload(self, api):
        client, _ = api
        buf = io.BytesIO()
        Image.new("RGB", (400, 300), (10, 20, 30)).save(buf, format="PNG")
        r = client.post("/api/settings/cover-image", files={"file": ("bg.png", buf.getvalue(), "image/png")})
        assert r.status_code == 200, r.text
        assert client.get("/api/settings").json()["cover_bg_image"]
        assert client.delete("/api/settings/cover-image").status_code == 200

    def test_settings_applied_to_render(self, api):
        client, _ = api
        client.put("/api/settings", json={"subtitle_font_size": 40, "subtitle_bg_color": "#123456"})
        pid = _create(client).json()["id"]
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        ass = (client.app.state.store.dir(pid) / "work" / "subtitles.ass").read_text(encoding="utf-8")
        assert ",40," in ass and "&H563412&" in ass


class TestCoverAndBgmProjects:
    def test_cover_scene_created_and_kept(self, api):
        client, fake = api
        r = _create(client, cover="true")
        assert r.status_code == 200, r.text
        pid = r.json()["id"]
        p = client.get(f"/api/projects/{pid}").json()
        assert p["scenes"][0]["source"] == "cover"
        assert p["scenes"][0]["card"]["title"] == "AI の表紙タイトル"
        assert p["scenes"][0]["card"]["bullets"] == ["副題です"]
        assert p["scenes"][0]["narration"].startswith("この動画では")
        assert len(p["scenes"]) == 3
        # タイトルを直すと表紙画像が描き直される
        payload = [
            {
                "index": s["index"],
                "narration": s["narration"],
                "card": s["card"],
                "silent_sec": s["silent_sec"],
            }
            for s in p["scenes"]
        ]
        payload[0]["card"] = {"title": "直したタイトル", "bullets": ["直した副題"]}
        assert client.put(f"/api/projects/{pid}/scenes", json={"scenes": payload}).status_code == 200
        assert client.get(f"/api/projects/{pid}").json()["scenes"][0]["card"]["title"] == "直したタイトル"
        # 作り直しても表紙は残る
        assert client.post(f"/api/projects/{pid}/script", json={"target_minutes": 3}).status_code == 200
        p = client.get(f"/api/projects/{pid}").json()
        assert p["scenes"][0]["source"] == "cover"
        assert p["scenes"][0]["card"]["title"] == "直したタイトル"
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        assert client.get(f"/api/projects/{pid}").json()["status"] == "done"

    def test_cover_generation_failure_falls_back(self, api):
        client, fake = api

        def handler(prompt, n):
            if "表紙" in prompt:
                return RuntimeError("boom")
            return _handler(prompt, n)

        fake.text_handler = handler
        pid = _create(client, cover="true").json()["id"]
        p = client.get(f"/api/projects/{pid}").json()
        assert p["status"] == "script_ready"
        assert p["scenes"][0]["source"] == "cover"
        assert p["scenes"][0]["card"]["title"] == p["title"]

    def test_bgm_without_any_file_400(self, api, monkeypatch):
        monkeypatch.setattr("doc2video.settings_store.default_bgm_path", lambda: None)  # 標準の BGM も無い場合
        client, _ = api
        r = _create(client, bgm="true")
        assert r.status_code == 400

    def test_bgm_with_default_and_project_file(self, api, tmp_path):
        client, _ = api
        tone = make_tone(tmp_path / "t.wav", 1.0)
        client.post("/api/settings/bgm", files={"file": ("t.wav", tone.read_bytes(), "audio/wav")})
        pid = _create(client, bgm="true").json()["id"]
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        p = client.get(f"/api/projects/{pid}").json()
        assert p["status"] == "done", p["error"]
        assert p["input"]["bgm"] is True
        # この動画だけ別の BGM
        other = make_tone(tmp_path / "o.wav", 1.0, 880)
        r = _create(client, bgm="true", files={"bgm_file": ("o.wav", other.read_bytes(), "audio/wav")})
        assert r.status_code == 200, r.text
        p2 = client.get(f"/api/projects/{r.json()['id']}").json()
        assert p2["input"]["bgm_file"]

    def test_old_project_json_without_new_fields(self, api):
        client, _ = api
        pid = _create(client).json()["id"]
        path = client.app.state.store.dir(pid) / "project.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        for key in ("bgm", "bgm_file", "cover"):
            data["input"].pop(key, None)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        assert client.get(f"/api/projects/{pid}").status_code == 200


# ---- レビュー指摘の回帰テスト ----


def test_invalid_bgm_upload_keeps_existing(api, tmp_path):
    client, _ = api
    tone = make_tone(tmp_path / "t.wav", 1.0)
    client.post("/api/settings/bgm", files={"file": ("t.wav", tone.read_bytes(), "audio/wav")})
    before = client.get("/api/settings").json()["bgm_file"]
    assert before
    r = client.post("/api/settings/bgm", files={"file": ("bad.mp3", b"broken", "audio/mpeg")})
    assert r.status_code == 400
    assert client.get("/api/settings").json()["bgm_file"] == before
    assert client.get("/api/settings/bgm").status_code == 200


def test_invalid_cover_upload_keeps_existing(api):
    client, _ = api
    buf = io.BytesIO()
    Image.new("RGB", (40, 30), (1, 2, 3)).save(buf, format="PNG")
    client.post("/api/settings/cover-image", files={"file": ("bg.png", buf.getvalue(), "image/png")})
    before = client.get("/api/settings").json()["cover_bg_image"]
    r = client.post("/api/settings/cover-image", files={"file": ("bad.png", b"broken", "image/png")})
    assert r.status_code == 400
    assert client.get("/api/settings").json()["cover_bg_image"] == before


def test_ass_uses_full_font_name_for_weight():
    from doc2video.render.card import list_japanese_fonts

    light = next((f for f in list_japanese_fonts() if f["name"] == "Yu Gothic Light"), None)
    if light is None:
        pytest.skip("Yu Gothic Light がない環境")
    path, _, index = light["value"].rpartition("#")
    style = SubtitleStyle(font_path=Path(path), font_index=int(index))
    ass = build_ass([SubtitleEvent(0, 1, "字幕")], style)
    assert "Style: Default,Yu Gothic Light," in ass


def test_hanging_punctuation_stays_inside_box():
    style = _style(line_chars=10)
    for text in ["あ" * 10 + "」。」です", "あ" * 9 + "い。」」の"]:
        for line in wrap_text(text, style):
            assert style.text_width(line) <= style.inner_width + style.pad_x * 0.9 + 0.5
            assert not line.startswith(("、", "。", "」"))


def test_settings_dir_for_custom_data_dir(tmp_path):
    from doc2video.pipeline import settings_store_for

    custom = Settings(data_dir=tmp_path / "videos")
    assert settings_store_for(custom).root == tmp_path / "videos" / "_settings"
    default = Settings(data_dir=tmp_path / "data" / "projects")
    assert settings_store_for(default).root == tmp_path / "data"


def test_deleted_or_settings_folders_not_listed(api):
    client, _ = api
    store = client.app.state.store
    (store.root / ".deleted_abc").mkdir(parents=True)
    (store.root / ".deleted_abc" / "project.json").write_text("{}", encoding="utf-8")
    assert all(not r["id"].startswith(".") for r in client.get("/api/projects").json())
