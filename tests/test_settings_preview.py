"""設定画面のプレビュー（保存前の値で描く POST API）と、字幕の折り返しの回帰テスト。"""

import io

import pytest
from conftest import FakeClient
from fastapi.testclient import TestClient
from PIL import Image

from doc2video.app import create_app
from doc2video.config import Settings
from doc2video.render.card import find_font
from doc2video.render.subtitles import SIDE_MARGIN, VIDEO_W, SubtitleStyle, wrap_text


@pytest.fixture
def api(tmp_path):
    settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data" / "projects")
    client = TestClient(create_app(settings=settings, client_factory=lambda: FakeClient(), run_sync=True))
    return client


def _png(r) -> bytes:
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("image/png")
    with Image.open(io.BytesIO(r.content)) as im:
        assert im.size[0] > 0
    return r.content


class TestSubtitlePreviewPost:
    def test_drawn_with_unsaved_values(self, api):
        client = api
        assert client.put("/api/settings", json={"subtitle_bg_opacity": 50}).status_code == 200
        path = client.app.state.settings_store.path
        saved = path.read_bytes()

        clear = _png(client.post("/api/settings/preview/subtitle", json={"subtitle_bg_opacity": 0}))
        solid = _png(client.post("/api/settings/preview/subtitle", json={"subtitle_bg_opacity": 100}))
        assert clear != solid
        base = _png(client.post("/api/settings/preview/subtitle", json={}))
        big = _png(
            client.post(
                "/api/settings/preview/subtitle", json={"subtitle_line_chars": 30, "subtitle_font_size": 70}
            )
        )
        assert big != base
        # 保存はしない
        assert path.read_bytes() == saved
        body = client.get("/api/settings").json()
        assert body["subtitle_bg_opacity"] == 50
        assert body["subtitle_line_chars"] == 24
        assert body["subtitle_font_size"] == 56

    def test_get_still_uses_saved_values(self, api):
        client = api
        client.put("/api/settings", json={"subtitle_bg_opacity": 100})
        saved = _png(client.get("/api/settings/preview/subtitle"))
        post_same = _png(client.post("/api/settings/preview/subtitle", json={"subtitle_bg_opacity": 100}))
        post_other = _png(client.post("/api/settings/preview/subtitle", json={"subtitle_bg_opacity": 0}))
        assert saved == post_same
        assert saved != post_other

    @pytest.mark.parametrize(
        "body",
        [
            {"subtitle_font_size": 200},
            {"subtitle_line_chars": 5},
            {"subtitle_bg_opacity": -1},
            {"subtitle_bg_color": "red"},
            {"subtitle_font": "C:/no/such/font.ttf#0"},
            {"script_backend": "local"},
        ],
    )
    def test_invalid_400(self, api, body):
        client = api
        r = client.post("/api/settings/preview/subtitle", json=body)
        assert r.status_code == 400
        assert not client.app.state.settings_store.path.exists()


class TestCoverPreviewPost:
    def test_drawn_with_unsaved_color(self, api):
        client = api
        red = _png(client.post("/api/settings/preview/cover", json={"cover_bg_color": "#FF0000"}))
        green = _png(client.post("/api/settings/preview/cover", json={"cover_bg_color": "#00FF00"}))
        assert red != green
        with Image.open(io.BytesIO(red)) as im:
            r, g, b = im.convert("RGB").getpixel((5, 5))
        assert r > g and r > b
        assert client.get("/api/settings").json()["cover_bg_color"] == "#1E3A8A"
        assert not client.app.state.settings_store.path.exists()

    def test_invalid_400(self, api):
        client = api
        assert (
            client.post("/api/settings/preview/cover", json={"cover_bg_color": "#GG0000"}).status_code == 400
        )

    def test_unknown_kind_404(self, api):
        assert api.post("/api/settings/preview/bgm", json={}).status_code in (404, 405)


class TestSubtitleWrapWide:
    """文字数 30・サイズ 70 でも、帯は画面幅に収まり、帯の中に収まる字数で折り返す（既存ロジックの回帰）。"""

    def _style(self) -> SubtitleStyle:
        return SubtitleStyle(font_path=find_font(), line_chars=30, font_size=70)

    def test_box_fits_screen(self):
        style = self._style()
        assert style.box_width <= VIDEO_W - SIDE_MARGIN * 2
        assert style.inner_width > 0

    def test_wraps_at_fitting_chars(self):
        style = self._style()
        limit = style.inner_width + 0.5
        fit = max(n for n in range(1, 60) if style.text_width("あ" * n) <= limit)
        assert 10 <= fit <= 30
        lines = wrap_text("あ" * 60, style)
        assert len(lines[0]) == fit
        assert "".join(lines) == "あ" * 60
        assert all(style.text_width(line) <= limit for line in lines)

    def test_mixed_text_stays_inside(self):
        style = self._style()
        text = "新しい経費精算システムは来月から使えます。申請は Spreadsheet ではなくスマホのアプリから行えます。"
        for line in wrap_text(text, style):
            assert style.text_width(line) <= style.inner_width + style.pad_x * 0.9 + 0.5
