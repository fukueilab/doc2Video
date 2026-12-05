"""表紙に自分の画像を添えるのテスト。"""

import io

import pytest
from conftest import FakeClient
from fastapi.testclient import TestClient
from PIL import Image

from doc2video.app import create_app
from doc2video.config import Settings
from doc2video.render.card import ILLUST_BOX, find_font, render_cover

SCENES = [
    {"title": f"見出し{i}", "bullets": ["要点"], "narration": f"シーン{i}のナレーションです。"}
    for i in range(1, 4)
]


def png(color=(220, 20, 20), size=(400, 300)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture
def api(tmp_path):
    fake = FakeClient(lambda prompt, n: SCENES, tts_seconds=0.3)
    settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data")
    return TestClient(create_app(settings=settings, client_factory=lambda: fake, run_sync=True)), tmp_path


def _create(client, **extra):
    data = {"kind": "text", "text": "AI についての資料本文です。" * 5, "target_minutes": "1",
            "voice": "Kore", "speed": "normal", "cover": "true", **extra}  # fmt: skip
    r = client.post("/api/projects", data=data)
    assert r.status_code == 200, r.text
    return r.json()["id"]


def _proj(client, pid):
    return client.get(f"/api/projects/{pid}").json()


def _upload(client, pid, index=0, data=None, name="art.png"):
    return client.post(
        f"/api/projects/{pid}/scenes/{index}/illustration", files={"file": (name, data or png(), "image/png")}
    )


class TestRenderCover:
    def test_illustration_drawn_in_right_box(self, tmp_path):
        art = tmp_path / "a.png"
        art.write_bytes(png((220, 20, 20), (600, 600)))
        plain = render_cover("題名", "副題", tmp_path / "p.png", find_font(None))
        with_art = render_cover("題名", "副題", tmp_path / "w.png", find_font(None), illustration=art)
        cx = (ILLUST_BOX[0] + ILLUST_BOX[2]) // 2
        cy = (ILLUST_BOX[1] + ILLUST_BOX[3]) // 2
        with Image.open(with_art) as im, Image.open(plain) as base:
            assert im.size == (1920, 1080)
            r, g, b = im.convert("RGB").getpixel((cx, cy))
            assert r > 180 and g < 60 and b < 60
            assert base.convert("RGB").getpixel((cx, cy)) != (r, g, b)

    def test_unreadable_illustration_is_ignored(self, tmp_path):
        bad = tmp_path / "bad.png"
        bad.write_bytes(b"not an image")
        out = render_cover("題名", "", tmp_path / "o.png", find_font(None), illustration=bad)
        plain = render_cover("題名", "", tmp_path / "p.png", find_font(None))
        assert out.read_bytes() == plain.read_bytes()

    def test_transparent_png_keeps_background(self, tmp_path):
        buf = io.BytesIO()
        Image.new("RGBA", (200, 200), (255, 0, 0, 0)).save(buf, "PNG")
        art = tmp_path / "t.png"
        art.write_bytes(buf.getvalue())
        out = render_cover("題名", "", tmp_path / "o.png", find_font(None), bg_color="#1E3A8A", illustration=art)
        with Image.open(out) as im:
            assert im.convert("RGB").getpixel((1480, 445)) == (0x1E, 0x3A, 0x8A)


class TestApi:
    def test_upload_sets_file_and_redraws(self, api):
        client, tmp = api
        pid = _create(client)
        p = _proj(client, pid)
        assert p["scenes"][0]["source"] == "cover"
        img = tmp / "data" / pid / p["scenes"][0]["image_file"]
        before = img.read_bytes()
        r = _upload(client, pid)
        assert r.status_code == 200, r.text
        s = r.json()["scenes"][0]
        assert s["illustration_file"] and (tmp / "data" / pid / s["illustration_file"]).is_file()
        assert img.read_bytes() != before
        assert r.json()["status"] == "script_ready" and r.json()["output_file"] is None

    def test_delete_restores_cover_and_removes_file(self, api):
        client, tmp = api
        pid = _create(client)
        s0 = _proj(client, pid)["scenes"][0]
        img = tmp / "data" / pid / s0["image_file"]
        before = img.read_bytes()
        rel = _upload(client, pid).json()["scenes"][0]["illustration_file"]
        r = client.delete(f"/api/projects/{pid}/scenes/0/illustration")
        assert r.status_code == 200, r.text
        assert r.json()["scenes"][0]["illustration_file"] is None
        assert not (tmp / "data" / pid / rel).exists()
        assert img.read_bytes() == before

    @pytest.mark.parametrize(
        ("index", "data", "name"),
        [(1, None, "a.png"), (99, None, "a.png"), (0, b"garbage", "a.png"), (0, b"", "a.png"), (0, None, "a.mp4")],
    )
    def test_rejects_bad_requests(self, api, index, data, name):
        client, _ = api
        pid = _create(client)
        body = png() if data is None else data
        r = client.post(f"/api/projects/{pid}/scenes/{index}/illustration", files={"file": (name, body, "image/png")})
        assert r.status_code == 400, r.text
        assert _proj(client, pid)["scenes"][0]["illustration_file"] is None

    def test_decompression_bomb_is_400(self, api):
        client, _ = api
        pid = _create(client)
        buf = io.BytesIO()
        Image.new("1", (20000, 10000)).save(buf, format="PNG")
        r = _upload(client, pid, data=buf.getvalue())
        assert r.status_code == 400, r.text
        assert _proj(client, pid)["scenes"][0]["illustration_file"] is None

    def test_long_title_not_truncated_with_illustration(self, tmp_path):
        from doc2video.render.card import ILLUST_TEXT_WIDTH, fit_cover_lines

        title = "あ" * 29
        lines, _ = fit_cover_lines(title, find_font(None), 112, ILLUST_TEXT_WIDTH, shrink=True)
        assert "".join(lines) == title

    def test_delete_on_non_cover_is_400(self, api):
        client, _ = api
        pid = _create(client)
        assert client.delete(f"/api/projects/{pid}/scenes/1/illustration").status_code == 400

    def test_replace_keeps_single_file(self, api):
        client, tmp = api
        pid = _create(client)
        _upload(client, pid, data=png((0, 255, 0)))
        _upload(client, pid, data=png((0, 0, 255)))
        files = list((tmp / "data" / pid / "media").glob("*_illust.png"))
        assert len(files) == 1

    def test_duplicate_copies_file_and_survives_original_delete(self, api):
        client, tmp = api
        pid = _create(client)
        _upload(client, pid)
        r = client.post(f"/api/projects/{pid}/scenes/duplicate", json={"index": 0})
        assert r.status_code == 200, r.text
        a, b = r.json()["scenes"][0], r.json()["scenes"][1]
        assert a["illustration_file"] != b["illustration_file"]
        assert (tmp / "data" / pid / b["illustration_file"]).is_file()
        r = client.post(f"/api/projects/{pid}/scenes/delete", json={"indices": [0]})
        assert r.status_code == 200
        assert not (tmp / "data" / pid / a["illustration_file"]).exists()
        assert (tmp / "data" / pid / b["illustration_file"]).is_file()

    def test_rescript_keeps_cover_illustration(self, api):
        client, tmp = api
        pid = _create(client)
        rel = _upload(client, pid).json()["scenes"][0]["illustration_file"]
        assert client.post(f"/api/projects/{pid}/script", json={}).status_code == 200
        s0 = _proj(client, pid)["scenes"][0]
        assert s0["source"] == "cover" and s0["illustration_file"] == rel
        assert (tmp / "data" / pid / rel).is_file()

    def test_editing_cover_text_keeps_illustration(self, api):
        client, tmp = api
        pid = _create(client)
        _upload(client, pid)
        p = _proj(client, pid)
        img = tmp / "data" / pid / p["scenes"][0]["image_file"]
        payload = [{"index": s["index"], "narration": s["narration"]} for s in p["scenes"]]
        payload[0]["card"] = {"title": "新しい題名", "bullets": []}
        assert client.put(f"/api/projects/{pid}/scenes", json={"scenes": payload}).status_code == 200
        with Image.open(img) as im:
            r, g, b = im.convert("RGB").getpixel(((ILLUST_BOX[0] + ILLUST_BOX[2]) // 2, (ILLUST_BOX[1] + ILLUST_BOX[3]) // 2))
        assert r > 180 and g < 60

    def test_render_video_with_illustration(self, api):
        client, _ = api
        pid = _create(client)
        _upload(client, pid)
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        p = _proj(client, pid)
        assert p["status"] == "done", p["error"]
