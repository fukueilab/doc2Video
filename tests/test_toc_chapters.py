"""目次のシーンと、台本の行から動画を再生する開始時刻（12-9）のテスト"""

import json
import subprocess

import pytest
from conftest import FakeClient, FakeScriptProvider
from fastapi.testclient import TestClient
from PIL import Image

from doc2video.ai.script import ChapterDraft, generate_chapters, parse_chapters
from doc2video.app import create_app
from doc2video.config import Settings
from doc2video.pipeline import (
    chapter_narration,
    make_toc_scenes,
    scene_starts,
    script_document,
    toc_narration,
)
from doc2video.project import Project, ProjectInput, Scene, Voice
from doc2video.render.card import find_font, render_toc

SIX = [
    {"title": f"見出し{i}", "bullets": ["要点"], "narration": f"シーン{i}のナレーションです。"}
    for i in range(1, 7)
]
CHAPTERS = [{"title": "導入", "start": 1}, {"title": "本論", "start": 3}, {"title": "まとめ", "start": 6}]


def _handler(chapters=CHAPTERS, scenes=SIX):
    def handler(prompt, n):
        if "章に分けてください" in prompt:
            return chapters
        return scenes

    return handler


def _make_api(tmp_path, handler):
    fake = FakeClient(handler, tts_seconds=0.4)
    settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data")
    return TestClient(create_app(settings=settings, client_factory=lambda: fake, run_sync=True)), fake


@pytest.fixture
def api(tmp_path):
    return _make_api(tmp_path, _handler())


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


def _proj(client, pid):
    return client.get(f"/api/projects/{pid}").json()


def _sources(p):
    return [s["source"] for s in p["scenes"]]


class TestParseChapters:
    def test_valid(self):
        items = [{"title": "導入", "start": 1}, {"title": "本論", "start": 3}]
        got = parse_chapters(items, 6)
        assert [(c.title, c.start) for c in got] == [("導入", 1), ("本論", 3)]

    def test_title_is_one_line_and_truncated(self):
        got = parse_chapters([{"title": "長い\n名前" + "あ" * 40, "start": 1}, {"title": "b", "start": 2}], 5)
        assert "\n" not in got[0].title and len(got[0].title) <= 25

    @pytest.mark.parametrize(
        "items",
        [
            [{"title": "a", "start": 1}],  # 章が 1 つ
            [{"title": "a", "start": 2}, {"title": "b", "start": 3}],  # 1 番から始まらない
            [{"title": "a", "start": 1}, {"title": "b", "start": 1}],  # 重複
            [{"title": "a", "start": 1}, {"title": "b", "start": 4}, {"title": "c", "start": 3}],  # 昇順でない
            [{"title": "a", "start": 1}, {"title": "b", "start": 9}],  # 範囲外
            [{"title": "a", "start": 1}, {"title": "b", "start": "3"}],  # 数でない
            [{"title": "a", "start": 1}, {"title": "b", "start": True}],
            [{"title": str(i), "start": i} for i in range(1, 10)],  # 9 章
            [],
        ],
    )
    def test_invalid(self, items):
        assert parse_chapters(items, 8) is None


class TestGenerateChapters:
    def _summaries(self, n=6):
        return [f"見出し{i}：本文" for i in range(1, n + 1)]

    def test_ok_and_prompt_lists_scenes(self):
        provider = FakeScriptProvider(lambda p, n: CHAPTERS)
        got = generate_chapters(provider, self._summaries())
        assert [c.start for c in got] == [1, 3, 6]
        assert "3. 見出し3：本文" in provider.calls[0]["prompt"]

    def test_too_few_scenes_does_not_ask_ai(self):
        provider = FakeScriptProvider(lambda p, n: CHAPTERS)
        assert generate_chapters(provider, self._summaries(3)) is None
        assert provider.calls == []

    def test_ai_error_returns_none(self):
        provider = FakeScriptProvider(lambda p, n: RuntimeError("boom"))
        assert generate_chapters(provider, self._summaries()) is None

    def test_unusable_answer_returns_none(self):
        provider = FakeScriptProvider(lambda p, n: [{"title": "a", "start": 1}])
        assert generate_chapters(provider, self._summaries()) is None


class TestRenderToc:
    def test_png_size_and_highlight_changes_image(self, tmp_path):
        font = find_font(None)
        names = ["導入", "本論", "まとめ"]
        a = render_toc(names, None, tmp_path / "a.png", font)
        b = render_toc(names, 1, tmp_path / "b.png", font)
        c = render_toc(names, 2, tmp_path / "c.png", font)
        with Image.open(a) as im:
            assert im.size == (1920, 1080)
        assert b.read_bytes() != a.read_bytes() != c.read_bytes() and b.read_bytes() != c.read_bytes()

    def test_long_names_and_eight_chapters_do_not_fail(self, tmp_path):
        out = render_toc(["とても長い章の名前" * 10] * 8, 7, tmp_path / "x.png", find_font(None))
        assert out.is_file()

    def test_empty_name_still_draws(self, tmp_path):
        assert render_toc(["", "b"], 0, tmp_path / "y.png", find_font(None)).is_file()


class TestMakeTocScenes:
    def test_layout_and_narration(self):
        drafts = [ChapterDraft(title="導入", start=1), ChapterDraft(title="本論", start=3)]
        toc, starts = make_toc_scenes(drafts)
        assert toc.source == "toc" and toc.chapters == ["導入", "本論"] and toc.chapter is None
        assert toc.narration == "この動画は次の2つの章で進めます。第1章、導入。第2章、本論。"
        assert sorted(starts) == [0, 2]
        assert starts[2].source == "chapter" and starts[2].chapter == 1
        assert starts[2].narration == "第2章、本論"
        assert chapter_narration(1, "") == "第1章" and toc_narration([""]) .endswith("第1章。")


class TestScripting:
    def test_toc_scenes_inserted_in_order(self, api, tmp_path):
        client, _ = api
        pid = _create(client, toc="true")
        p = _proj(client, pid)
        assert _sources(p) == [
            "toc", "chapter", "generated", "generated",
            "chapter", "generated", "generated", "generated",
            "chapter", "generated",
        ]  # fmt: skip
        assert [s["index"] for s in p["scenes"]] == list(range(10))
        toc = p["scenes"][0]
        assert toc["chapters"] == ["導入", "本論", "まとめ"] and toc["chapter"] is None
        assert [s["chapter"] for s in p["scenes"] if s["source"] == "chapter"] == [0, 1, 2]
        assert p["scenes"][4]["narration"] == "第2章、本論"
        for s in p["scenes"]:
            if s["source"] in ("toc", "chapter"):
                assert (tmp_path / "data" / pid / s["image_file"]).is_file()
        assert p["warning"] is None or "目次" not in p["warning"]

    def test_no_toc_by_default(self, api):
        client, _ = api
        p = _proj(client, _create(client))
        assert set(_sources(p)) == {"generated"}
        assert p["input"]["toc"] is False

    def test_cover_goes_before_toc(self, api):
        client, _ = api
        p = _proj(client, _create(client, toc="true", cover="true", ending="true"))
        sources = _sources(p)
        assert sources[:3] == ["cover", "toc", "chapter"]
        assert sources[-1] == "ending"

    def test_too_few_scenes_warns_without_toc(self, tmp_path):
        client, fake = _make_api(tmp_path, _handler(scenes=SIX[:3]))
        p = _proj(client, _create(client, toc="true"))
        assert set(_sources(p)) == {"generated"}
        assert "目次は作りませんでした" in p["warning"]
        assert not any("章に分けてください" in c["contents"].__str__() for c in fake.calls)

    def test_unusable_chapters_warns_and_continues(self, tmp_path):
        client, _ = _make_api(tmp_path, _handler(chapters=[{"title": "a", "start": 1}]))
        p = _proj(client, _create(client, toc="true"))
        assert p["status"] == "script_ready"
        assert set(_sources(p)) == {"generated"}
        assert "目次は作りませんでした" in p["warning"]

    def test_rescript_rebuilds_without_duplicates_and_keeps_inserted(self, api, tmp_path):
        client, _ = api
        pid = _create(client, toc="true", cover="true")
        before = _proj(client, pid)
        old_images = {s["image_file"] for s in before["scenes"] if s["source"] in ("toc", "chapter")}
        r = client.post(f"/api/projects/{pid}/script", json={})
        assert r.status_code == 200, r.text
        after = _proj(client, pid)
        assert _sources(after) == _sources(before)
        assert _sources(after).count("toc") == 1 and _sources(after).count("chapter") == 3
        assert _sources(after)[0] == "cover"
        new_images = {s["image_file"] for s in after["scenes"] if s["source"] in ("toc", "chapter")}
        assert not old_images & new_images
        for rel in old_images:
            assert not (tmp_path / "data" / pid / rel).exists()  # 古い目次の画像は消える

    def test_rescript_keeps_inserted_image_position(self, api):
        client, _ = api
        from test_scene_editing import png_bytes

        pid = _create(client, toc="true")
        n = len(_proj(client, pid)["scenes"])
        r = client.post(
            f"/api/projects/{pid}/scenes/insert",
            data={"position": str(n), "silent_sec": "3"},
            files={"file": ("p.png", png_bytes(), "image/png")},
        )
        assert r.status_code == 200, r.text
        client.post(f"/api/projects/{pid}/script", json={})
        after = _proj(client, pid)
        assert after["scenes"][-1]["source"] == "image"
        assert _sources(after).count("toc") == 1

    def test_old_project_json_without_toc_loads(self):
        data = {
            "id": "p1",
            "title": "t",
            "created_at": "2026-01-01T00:00:00+00:00",
            "input": {"kind": "text"},
            "voice": {"name": "Kore"},
            "scenes": [{"index": 0, "narration": "a"}],
        }
        p = Project.model_validate_json(json.dumps(data))
        assert p.input.toc is False and p.scenes[0].chapters == [] and p.scenes[0].chapter is None


class TestEditChapters:
    def _payload(self, p, **override):
        out = []
        for s in p["scenes"]:
            e = {"index": s["index"], "narration": s["narration"]}
            if s["source"] in ("toc", "chapter"):
                e["chapters"] = override.get("chapters", s["chapters"])
            out.append(e)
        return out

    def test_rename_updates_all_toc_scenes_and_images(self, api, tmp_path):
        client, _ = api
        pid = _create(client, toc="true")
        p = _proj(client, pid)
        toc_like = [s for s in p["scenes"] if s["source"] in ("toc", "chapter")]
        before = {s["index"]: (tmp_path / "data" / pid / s["image_file"]).read_bytes() for s in toc_like}
        r = client.put(
            f"/api/projects/{pid}/scenes", json={"scenes": self._payload(p, chapters=["はじめに", "中身", "おわり"])}
        )
        assert r.status_code == 200, r.text
        after = r.json()
        for s in after["scenes"]:
            if s["source"] in ("toc", "chapter"):
                assert s["chapters"] == ["はじめに", "中身", "おわり"]
                assert (tmp_path / "data" / pid / s["image_file"]).read_bytes() != before[s["index"]]
        # 直していない読み上げる文は、新しい名前に合わせて変わる
        assert after["scenes"][4]["narration"] == "第2章、中身"
        assert after["scenes"][0]["narration"] == "この動画は次の3つの章で進めます。第1章、はじめに。第2章、中身。第3章、おわり。"

    def test_hand_edited_narration_is_kept_on_rename(self, api):
        client, _ = api
        pid = _create(client, toc="true")
        p = _proj(client, pid)
        payload = self._payload(p, chapters=["あ", "い", "う"])
        payload[4]["narration"] = "ここから本論です。"
        r = client.put(f"/api/projects/{pid}/scenes", json={"scenes": payload})
        assert r.status_code == 200, r.text
        assert r.json()["scenes"][4]["narration"] == "ここから本論です。"
        assert r.json()["scenes"][1]["narration"] == "第1章、あ"

    def test_changing_chapter_count_is_400(self, api):
        client, _ = api
        pid = _create(client, toc="true")
        p = _proj(client, pid)
        r = client.put(f"/api/projects/{pid}/scenes", json={"scenes": self._payload(p, chapters=["a", "b"])})
        assert r.status_code == 400
        assert "章の数" in r.text

    def test_omitting_chapters_keeps_them(self, api):
        client, _ = api
        pid = _create(client, toc="true")
        p = _proj(client, pid)
        payload = [{"index": s["index"], "narration": s["narration"]} for s in p["scenes"]]
        r = client.put(f"/api/projects/{pid}/scenes", json={"scenes": payload})
        assert r.status_code == 200, r.text
        assert r.json()["scenes"][0]["chapters"] == ["導入", "本論", "まとめ"]

    def test_deleting_one_chapter_scene_keeps_others(self, api):
        client, _ = api
        pid = _create(client, toc="true")
        r = client.post(f"/api/projects/{pid}/scenes/delete", json={"indices": [4]})
        assert r.status_code == 200, r.text
        sources = _sources(r.json())
        assert sources.count("chapter") == 2 and sources.count("toc") == 1
        assert r.json()["excluded_pages"] == []


class TestChapterEditSafety:
    def test_empty_chapter_name_can_be_saved(self, tmp_path):
        client, _ = _make_api(tmp_path, _handler(chapters=[{"title": "", "start": 1}, {"title": "B", "start": 3}]))
        pid = _create(client, toc="true")
        p = _proj(client, pid)
        assert p["scenes"][0]["chapters"] == ["", "B"]
        payload = [{"index": s["index"], "narration": s["narration"], "chapters": s.get("chapters")} for s in p["scenes"]]
        payload = [{k: v for k, v in e.items() if v is not None} for e in payload]
        assert client.put(f"/api/projects/{pid}/scenes", json={"scenes": payload}).status_code == 200

    def test_conflicting_names_rejected_and_nothing_written(self, api):
        client, _ = api
        pid = _create(client, toc="true")
        p = _proj(client, pid)
        payload = [{"index": s["index"], "narration": s["narration"]} for s in p["scenes"]]
        payload[0]["chapters"] = ["A", "本論", "まとめ"]
        payload[1]["chapters"] = ["B", "本論", "まとめ"]
        r = client.put(f"/api/projects/{pid}/scenes", json={"scenes": payload})
        assert r.status_code == 400
        assert _proj(client, pid)["scenes"][0]["chapters"] == ["導入", "本論", "まとめ"]

    def test_bad_count_does_not_rewrite_earlier_card_image(self, api, tmp_path):
        client, _ = api
        pid = _create(client, toc="true")
        p = _proj(client, pid)
        gen = next(s for s in p["scenes"] if s["source"] == "generated")
        img = tmp_path / "data" / pid / gen["image_file"]
        before = img.read_bytes()
        payload = [{"index": s["index"], "narration": s["narration"]} for s in p["scenes"]]
        payload[gen["index"]]["card"] = {"title": "書き換えた見出し", "bullets": []}
        payload[1]["chapters"] = ["a", "b"]
        assert client.put(f"/api/projects/{pid}/scenes", json={"scenes": payload}).status_code == 400
        assert img.read_bytes() == before


class TestExport:
    def test_headings(self, api):
        client, _ = api
        pid = _create(client, toc="true")
        p = Project.model_validate(_proj(client, pid))
        md = script_document(p, "md")
        assert "## 目次" in md and "## 第2章 本論" in md
        txt = script_document(p, "txt")
        assert "【目次】" in txt and "【第3章 まとめ】" in txt


class TestSceneStarts:
    def _project(self, status="done", output="a.mp4", durations=(2.0, 3.5, 1.0)):
        scenes = [Scene(index=i, narration="x", duration_sec=d) for i, d in enumerate(durations)]
        return Project(
            id="p1",
            title="t",
            created_at="2026-01-01T00:00:00+00:00",
            status=status,
            input=ProjectInput(kind="text"),
            voice=Voice(name="Kore"),
            scenes=scenes,
            output_file=output,
        )

    def test_cumulative(self):
        assert scene_starts(self._project()) == [0.0, 2.0, 5.5]

    def test_none_without_video(self):
        assert scene_starts(self._project(status="script_ready", output=None)) is None
        assert scene_starts(self._project(output=None)) is None

    def test_none_when_a_duration_is_missing(self):
        p = self._project()
        p.scenes[1].duration_sec = None
        assert scene_starts(p) is None

    def test_real_render_matches_video_length(self, api, tmp_path):
        client, _ = api
        pid = _create(client, toc="true")
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        p = _proj(client, pid)
        assert p["status"] == "done", p["error"]
        starts = p["scene_starts"]
        assert len(starts) == len(p["scenes"]) == 10
        assert starts[0] == 0.0 and starts == sorted(starts)
        total = starts[-1] + p["scenes"][-1]["duration_sec"]
        video = tmp_path / "data" / pid / p["output_file"]
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(video)],
            capture_output=True,
            text=True,
            check=True,
        )
        assert float(json.loads(out.stdout)["format"]["duration"]) == pytest.approx(total, abs=0.15)

    def test_editing_script_hides_starts(self, api):
        client, _ = api
        pid = _create(client, toc="true")
        client.post(f"/api/projects/{pid}/render")
        p = _proj(client, pid)
        assert p["scene_starts"] is not None
        payload = [{"index": s["index"], "narration": s["narration"] + "。"} for s in p["scenes"]]
        r = client.put(f"/api/projects/{pid}/scenes", json={"scenes": payload})
        assert r.json()["scene_starts"] is None
