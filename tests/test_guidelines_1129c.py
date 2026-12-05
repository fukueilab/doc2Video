"""機能の追加 第7弾: 次の操作の強調（2-12）・PDF のドロップ（4-6）・
しきい値の設定（5-8）・原稿の書き出し（8-4）・エンディング（12-8）。"""

from pathlib import Path
from urllib.parse import unquote

import pytest
from conftest import contents_text
from test_project_app import _create_text, env  # noqa: F401 - env はフィクスチャ

from doc2video.ai import script
from doc2video.pipeline import estimate_duration_sec, length_warning, make_ending_scene, script_document
from doc2video.project import Project, ProjectInput, ProjectStore, Scene, Voice
from doc2video.settings_store import AppSettings

ROOT = Path(__file__).resolve().parents[1]


def _create(client, **extra):
    data = {
        "kind": "text",
        "text": "AI についての資料本文です。" * 5,
        "target_minutes": "1",
        "voice": "Kore",
        "speed": "normal",
        **extra,
    }
    r = client.post("/api/projects", data=data)
    assert r.status_code == 200, r.text
    return r.json()["id"]


def _download_name(r) -> str:
    return unquote(r.headers["content-disposition"].split("filename*=utf-8''")[1])


# --- 12-8 エンディング ---


class TestEnding:
    def test_ending_scene_is_added_last(self, env, tmp_path):  # noqa: F811
        client, _, _ = env
        pid = _create(client, ending="true")
        p = client.get(f"/api/projects/{pid}").json()
        last = p["scenes"][-1]
        assert last["source"] == "ending"
        assert last["card"]["title"] == "ご視聴ありがとうございました"
        assert last["narration"] == "ご視聴ありがとうございました"
        assert (tmp_path / "data" / pid / last["image_file"]).is_file()

    def test_no_ending_by_default(self, env):  # noqa: F811
        client, _, _ = env
        pid = _create_text(client)
        assert all(s["source"] != "ending" for s in client.get(f"/api/projects/{pid}").json()["scenes"])

    def test_custom_text_and_line_breaks(self, env):  # noqa: F811
        client, _, _ = env
        r = client.put("/api/settings", json={"ending_text": "  ご視聴\r\nありがとう\nございました\n4行目\n"})
        assert r.status_code == 200
        assert r.json()["ending_text"] == "ご視聴\nありがとう\nございました 4行目"
        pid = _create(client, ending="true")
        last = client.get(f"/api/projects/{pid}").json()["scenes"][-1]
        assert last["card"]["title"] == "ご視聴\nありがとう\nございました 4行目"
        assert last["narration"] == "ご視聴ありがとうございました 4行目"

    def test_empty_text_adds_no_ending(self, env):  # noqa: F811
        client, _, _ = env
        client.put("/api/settings", json={"ending_text": ""})
        pid = _create(client, ending="true")
        assert all(s["source"] != "ending" for s in client.get(f"/api/projects/{pid}").json()["scenes"])
        assert make_ending_scene("  ") is None

    def test_too_long_text_is_400(self, env):  # noqa: F811
        client, _, _ = env
        assert client.put("/api/settings", json={"ending_text": "あ" * 41}).status_code == 400

    def test_kept_on_rescript_and_not_revived_after_delete(self, env):  # noqa: F811
        client, _, _ = env
        pid = _create(client, ending="true")
        assert client.post(f"/api/projects/{pid}/script", json={"target_minutes": 2}).status_code == 200
        scenes = client.get(f"/api/projects/{pid}").json()["scenes"]
        assert scenes[-1]["source"] == "ending" and sum(s["source"] == "ending" for s in scenes) == 1
        # 削除すると、作り直しても戻さない
        last = scenes[-1]["index"]
        assert client.post(f"/api/projects/{pid}/scenes/delete", json={"indices": [last]}).status_code == 200
        assert client.post(f"/api/projects/{pid}/script", json={}).status_code == 200
        assert all(s["source"] != "ending" for s in client.get(f"/api/projects/{pid}").json()["scenes"])

    def test_stays_last_when_rescript_adds_scenes(self, env):  # noqa: F811
        client, fake, _ = env
        pid = _create(client, ending="true")
        five = [{"title": f"見出し{i}", "bullets": [], "narration": f"シーン{i}の原稿です。"} for i in range(5)]
        fake.text_handler = lambda prompt, n: five
        assert client.post(f"/api/projects/{pid}/script", json={"target_minutes": 3}).status_code == 200
        sources = [s["source"] for s in client.get(f"/api/projects/{pid}").json()["scenes"]]
        assert sources == ["generated"] * 5 + ["ending"]

    def test_backup_restore_normalizes_ending_text(self, tmp_path):
        from doc2video.settings_store import SettingsStore

        store = SettingsStore(tmp_path)
        restored, _ = store.apply_backup({"ending_text": " 一\n二\n三\n四 "}, {})
        assert restored.ending_text == "一\n二\n三 四"

    def test_edit_ending_text(self, env):  # noqa: F811
        client, _, _ = env
        pid = _create(client, ending="true")
        p = client.get(f"/api/projects/{pid}").json()
        payload = [{"index": s["index"], "narration": s["narration"], "card": s["card"]} for s in p["scenes"]]
        payload[-1]["card"] = {"title": "またお会いしましょう", "bullets": ["無視される"]}
        payload[-1]["narration"] = "またお会いしましょう。"
        r = client.put(f"/api/projects/{pid}/scenes", json={"scenes": payload})
        assert r.status_code == 200, r.text
        last = r.json()["scenes"][-1]
        assert last["card"] == {"title": "またお会いしましょう", "bullets": []}
        assert last["narration"] == "またお会いしましょう。"

    def test_render_with_ending(self, env, tmp_path):  # noqa: F811
        client, _, _ = env
        pid = _create(client, ending="true", cover="false")
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        p = client.get(f"/api/projects/{pid}").json()
        assert p["status"] == "done", p["error"]


# --- 8-4 原稿の書き出し ---


def _project(**kw) -> Project:
    return Project(
        id="p1",
        title=kw.get("title", "AIの基礎"),
        created_at="2026-11-29T01:00:00+00:00",
        input=ProjectInput(kind="text"),
        voice=Voice(name="Kore"),
        scenes=kw.get("scenes", []),
    )


class TestExport:
    def test_md_and_txt_contents(self):
        from doc2video.ai.script import Card

        scenes = [
            Scene(
                index=0,
                source="cover",
                card=Card(title="生成AI\n入門", bullets=[]),
                narration="この動画では…",
            ),
            Scene(index=1, card=Card(title="はじめに", bullets=[]), narration="最初のシーンです。"),
            Scene(index=2, source="image", narration=""),
            Scene(
                index=3,
                source="ending",
                card=Card(title="ご視聴ありがとうございました", bullets=[]),
                narration="ご視聴ありがとうございました",
            ),
        ]
        p = _project(scenes=scenes)
        md = script_document(p, "md")
        assert md.startswith("# 生成AI 入門\n")
        assert "## 表紙\nこの動画では…" in md and "## はじめに\n最初のシーンです。" in md
        assert "## シーン 3\n\n## エンディング" in md
        txt = script_document(p, "txt")
        assert txt.startswith("生成AI 入門\n") and "#" not in txt
        assert "【はじめに】\n最初のシーンです。" in txt and "【エンディング】" in txt

    def test_api_download_names(self, env):  # noqa: F811
        client, _, _ = env
        pid = _create_text(client)
        for fmt, media in (("txt", "text/plain"), ("md", "text/markdown")):
            r = client.get(f"/api/projects/{pid}/script.{fmt}")
            assert r.status_code == 200
            assert r.headers["content-type"].startswith(media)
            assert _download_name(r).endswith(f".{fmt}")
            assert "最初のシーンです。" in r.content.decode("utf-8")

    def test_unknown_format_and_project(self, env):  # noqa: F811
        client, _, _ = env
        pid = _create_text(client)
        assert client.get(f"/api/projects/{pid}/script.docx").status_code == 404
        assert client.get("/api/projects/nothere/script.txt").status_code == 404


# --- 5-8 しきい値の設定 ---


class TestThresholds:
    def test_settings_range(self, env):  # noqa: F811
        client, _, _ = env
        st = client.get("/api/settings").json()
        assert st["chars_per_minute"] == 300 and st["length_tolerance_percent"] == 30
        assert (
            client.put(
                "/api/settings", json={"chars_per_minute": 400, "length_tolerance_percent": 20}
            ).status_code
            == 200
        )
        assert client.put("/api/settings", json={"chars_per_minute": 100}).status_code == 400
        assert client.put("/api/settings", json={"length_tolerance_percent": 95}).status_code == 400
        assert client.get("/api/health").json()["chars_per_minute"] == 400

    def test_estimate_and_warning_use_settings(self):
        scenes = [Scene(index=0, narration="あ" * 400, lead_sec=0, tail_sec=0)]
        assert estimate_duration_sec(scenes, AppSettings(chars_per_minute=400)) == pytest.approx(60)
        assert estimate_duration_sec(scenes) == pytest.approx(80)
        p = _project(scenes=scenes)
        p.input.target_minutes = 1
        # 300 字/分なら目標 300 字から 33% 離れて注意、400 字/分なら目標どおり
        assert "30% 以上" in (length_warning(p) or "")
        assert length_warning(p, AppSettings(chars_per_minute=400)) is None
        assert "40% 以上" not in (length_warning(p, AppSettings(length_tolerance_percent=40)) or "")

    def test_warning_follows_settings_right_away(self, env):  # noqa: F811
        client, _, _ = env
        pid = _create_text(client)  # 目標 1 分・原稿は約 30 字なので、離れすぎの注意が出る
        assert client.get(f"/api/projects/{pid}").json()["warning"]
        client.put("/api/settings", json={"length_tolerance_percent": 90, "chars_per_minute": 150})
        warning = client.get(f"/api/projects/{pid}").json()["warning"] or ""
        assert "30% 以上" not in warning

    def test_script_prompt_uses_chars_per_minute(self, env):  # noqa: F811
        client, fake, _ = env
        client.put("/api/settings", json={"chars_per_minute": 400})
        _create_text(client)  # 目標 1 分
        prompts = [contents_text(c["contents"]) for c in fake.calls]
        assert any("約400字" in p for p in prompts)
        assert script.chars_per_minute() == 300  # ジョブの外では既定のまま

    def test_target_chars(self):
        assert script.target_chars(2) == 600
        assert script.target_chars(2, 450) == 900


# --- 2-12・4-6（画面）---


def test_page_has_new_controls():
    html = (ROOT / "doc2video" / "static" / "index.html").read_text(encoding="utf-8")
    assert '$("retry-script-btn").classList.toggle("secondary", canRender);' in html  # 2-12
    assert "function choosePdf(file)" in html and 'id="pdf-note"' in html  # 4-6
    assert 'id="ending-check"' in html and 'id="set-ending-text"' in html  # 12-8
    assert 'id="export-txt-btn"' in html and 'id="export-md-btn"' in html  # 8-4
    assert 'id="set-chars-per-minute"' in html and 'id="set-length-tolerance"' in html  # 5-8
    assert ">表紙・エンディング<" in html and ">シーン・長さ<" in html


def test_store_roundtrip_keeps_ending_source(tmp_path):
    store = ProjectStore(tmp_path)
    p = _project(scenes=[make_ending_scene("おわり")])
    store.create(p)
    assert store.load("p1").scenes[0].source == "ending"
