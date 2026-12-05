"""字幕表示用原稿を先にし、アナウンス原稿を字幕に連動させる機能のテスト。"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from conftest import FakeClient
from fastapi.testclient import TestClient
from test_scene_editing import _create_pdf

from doc2video.app import create_app
from doc2video.config import Settings
from doc2video.ingest.text import narration_from_subtitle
from doc2video.pipeline import plan_tts
from doc2video.project import Project, tts_cache_key

INDEX_HTML = (Path(__file__).parent.parent / "doc2video" / "static" / "index.html").read_text(
    encoding="utf-8"
)


@pytest.fixture
def api(tmp_path):
    fake = FakeClient(tts_seconds=0.4)
    settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data")
    return TestClient(create_app(settings=settings, client_factory=lambda: fake, run_sync=True)), fake


def _payload(p, **extra):
    return [
        {
            "index": s["index"],
            "narration": s["narration"],
            "card": s["card"],
            "silent_sec": s["silent_sec"],
            **extra,
        }
        for s in p["scenes"]
    ]


class TestNarrationFromSubtitle:
    @pytest.mark.parametrize(
        ("subtitle", "expected"),
        [
            ("今日は晴れです。\n\n明日は雨です。", "今日は晴れです。\n明日は雨です。"),
            ("一行目\n二行目\n\n\n三行目", "一行目二行目\n三行目"),
            ("  前後の空白  \n\n  です  ", "前後の空白\nです"),
            ("文の途中で\n\n区切ります", "文の途中で\n区切ります"),
            ("", ""),
            (None, ""),
            ("\n \n\n", ""),
            ("Hello\nWorld", "Hello World"),
            ("日本語\nABC\n日本語", "日本語ABC日本語"),
            ("一。\r\n\r\n二。\r三。", "一。\n二。三。"),
            ("はじめに\n\n本日は晴れです。", "はじめに\n本日は晴れです。"),
            ("Hello.\nWorld", "Hello. World"),
            ("Hello,\nworld", "Hello, world"),
        ],
    )
    def test_conversion(self, subtitle, expected):
        assert narration_from_subtitle(subtitle) == expected

    def test_js_twin_has_same_rule(self):
        # 画面側の同じ規則（英数字どうしの改行だけ半角空白）が残っていること
        assert "function narrationFromSubtitle" in INDEX_HTML
        assert "/[0-9A-Za-z.,!?;:]$/" in INDEX_HTML and "/^[0-9A-Za-z]/" in INDEX_HTML


class TestSaveLinked:
    def test_linked_save_rebuilds_narration_from_subtitle(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 2)
        p = client.get(f"/api/projects/{pid}").json()
        payload = _payload(p)
        payload[0].update(
            subtitle="こんにちは。\n\nさようなら。", narration_linked=True, narration="無視される"
        )
        assert client.put(f"/api/projects/{pid}/scenes", json={"scenes": payload}).status_code == 200
        s = client.get(f"/api/projects/{pid}").json()["scenes"][0]
        assert s["narration"] == "こんにちは。\nさようなら。"
        assert s["subtitle"] == "こんにちは。\n\nさようなら。"
        assert s["narration_linked"] is True

    def test_linked_stays_linked_when_subtitle_changes(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 1)
        payload = _payload(client.get(f"/api/projects/{pid}").json())
        payload[0].update(subtitle="A。", narration_linked=True)
        client.put(f"/api/projects/{pid}/scenes", json={"scenes": payload})
        # 連動のまま字幕だけ変える（narration_linked 省略 = 今のまま）
        payload[0].pop("narration_linked")
        payload[0].update(subtitle="B。\n\nC。", narration="古い")
        client.put(f"/api/projects/{pid}/scenes", json={"scenes": payload})
        s = client.get(f"/api/projects/{pid}").json()["scenes"][0]
        assert s["narration"] == "B。\nC。" and s["narration_linked"] is True

    def test_individual_edit_unlinks(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 1)
        payload = _payload(client.get(f"/api/projects/{pid}").json())
        payload[0].update(subtitle="字幕です。", narration_linked=True)
        client.put(f"/api/projects/{pid}/scenes", json={"scenes": payload})
        payload[0].update(narration="読みだけ変える。", narration_linked=False)
        client.put(f"/api/projects/{pid}/scenes", json={"scenes": payload})
        s = client.get(f"/api/projects/{pid}").json()["scenes"][0]
        assert (s["narration"], s["subtitle"], s["narration_linked"]) == (
            "読みだけ変える。",
            "字幕です。",
            False,
        )

    def test_cannot_link_without_subtitle(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 1)
        before = client.get(f"/api/projects/{pid}").json()["scenes"][0]
        payload = _payload(client.get(f"/api/projects/{pid}").json(), narration_linked=True)
        assert "subtitle" not in payload[0]  # 省略 = 今の値（None）
        client.put(f"/api/projects/{pid}/scenes", json={"scenes": payload})
        s = client.get(f"/api/projects/{pid}").json()["scenes"][0]
        assert s["narration_linked"] is False and s["narration"] == before["narration"]

    def test_empty_subtitle_with_link_gives_empty_narration(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 1)
        payload = _payload(client.get(f"/api/projects/{pid}").json())
        payload[0].update(subtitle="", narration_linked=True)
        assert client.put(f"/api/projects/{pid}/scenes", json={"scenes": payload}).status_code == 200
        s = client.get(f"/api/projects/{pid}").json()["scenes"][0]
        assert s["narration"] == "" and s["subtitle"] == ""

    def test_old_client_omitting_key_keeps_state(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 1)
        payload = _payload(client.get(f"/api/projects/{pid}").json())
        payload[0].update(subtitle="字幕。", narration_linked=True)
        client.put(f"/api/projects/{pid}/scenes", json={"scenes": payload})
        old = _payload(client.get(f"/api/projects/{pid}").json())  # narration_linked も subtitle も送らない
        client.put(f"/api/projects/{pid}/scenes", json={"scenes": old})
        s = client.get(f"/api/projects/{pid}").json()["scenes"][0]
        assert s["narration_linked"] is True and s["narration"] == "字幕。"


def test_old_project_json_without_new_key():
    old = {
        "id": "abc",
        "title": "t",
        "created_at": "2026-11-17T00:00:00+00:00",
        "status": "script_ready",
        "input": {"kind": "pdf", "target_minutes": 3},
        "voice": {"name": "Kore"},
        "scenes": [{"index": 0, "narration": "x", "subtitle": "字幕"}, {"index": 1, "narration": "y"}],
    }
    p = Project.model_validate(old)
    assert [s.narration_linked for s in p.scenes] == [False, False]
    assert p.scenes[1].subtitle is None


def test_tts_reuse_uses_confirmed_narration(tmp_path):
    p = Project.model_validate(
        {
            "id": "a",
            "title": "t",
            "created_at": "2026-12-05T00:00:00+00:00",
            "input": {"kind": "script"},
            "voice": {"name": "Kore", "speed": "normal"},
            "scenes": [
                {
                    "index": 0,
                    "narration": "こんにちは。さようなら。",
                    "subtitle": "こんにちは。\n\nさようなら。",
                    "narration_linked": True,
                }
            ],
        }
    )
    (tmp_path / "audio").mkdir()
    for text in ("こんにちは。", "さようなら。"):
        (tmp_path / "audio" / f"{tts_cache_key(text, 'Kore', 'normal', 'm')}.wav").write_bytes(b"x")
    plan = plan_tts(p, tmp_path, "m")
    assert (plan.synth, plan.reused) == (0, 2)


class TestUiText:
    def test_bgm_wording(self):
        assert "BGM 音量を設定の BGM で指定した ${st.bgm_volume}% で使います" in INDEX_HTML
        assert "設定の BGM を音量" not in INDEX_HTML

    def test_subtitle_field_comes_first(self):
        assert INDEX_HTML.index('<label>字幕表示用原稿 <span class="sub-state') < INDEX_HTML.index(
            '<label>アナウンス原稿（読み上げ） <span class="nar-state'
        )
        assert "字幕表示用原稿からコピー" in INDEX_HTML and "アナウンス原稿からコピー" not in INDEX_HTML

    def test_find_target_order(self):
        assert INDEX_HTML.index('name="find-target" value="subtitle" checked') < INDEX_HTML.index(
            'name="find-target" value="narration"'
        )


def test_chapter_rename_updates_linked_toc_subtitle(tmp_path):
    """連動中の目次シーンは、章名の変更で字幕も新しい章名の文にして連動を保つ（古い章名が字幕に残らない）。"""
    from test_toc_chapters import _create, _handler, _make_api, _proj

    client, _ = _make_api(tmp_path, _handler())
    pid = _create(client, toc="true")
    p = _proj(client, pid)
    toc = p["scenes"][0]
    subtitle = toc["narration"]
    base = [
        {
            "index": s["index"],
            "narration": s["narration"],
            **({"chapters": s["chapters"]} if s["chapters"] else {}),
        }
        for s in p["scenes"]
    ]
    base[0].update(subtitle=subtitle, narration_linked=True)
    assert client.put(f"/api/projects/{pid}/scenes", json={"scenes": base}).status_code == 200
    renamed = [dict(e) for e in base]
    for e in renamed:
        if "chapters" in e:
            e["chapters"] = ["あ", "い", "う"]
    r = client.put(f"/api/projects/{pid}/scenes", json={"scenes": renamed})
    assert r.status_code == 200, r.text
    s0 = r.json()["scenes"][0]
    assert s0["narration_linked"] is True
    assert "第1章、あ" in s0["narration"] and "第1章、あ" in s0["subtitle"]
    # 次の保存でも読みが古い字幕に戻らない
    renamed[0]["narration"] = s0["narration"]
    renamed[0]["subtitle"] = s0["subtitle"]
    renamed[0].pop("narration_linked", None)
    r = client.put(f"/api/projects/{pid}/scenes", json={"scenes": renamed})
    assert "第1章、あ" in r.json()["scenes"][0]["narration"]


def test_narration_edit_does_not_touch_subtitle_in_ui():
    # アナウンス原稿の入力で字幕の値を書き換えない（自動作成中の字幕は今の表示のまま個別になる）
    start = INDEX_HTML.index('narration.addEventListener("input"')
    block = INDEX_HTML[start : INDEX_HTML.index("subtitle.addEventListener", start)]
    assert "subtitle.value" not in block
    assert 'subtitle.dataset.auto = "0"' in block


class TestLinkOnlyChange:
    def test_link_flag_only_does_not_drop_finished_video(self, api, pdf_factory, tmp_path):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 1)
        payload = _payload(client.get(f"/api/projects/{pid}").json())
        payload[0].update(subtitle="字幕です。", narration="字幕です。", narration_linked=False)
        client.put(f"/api/projects/{pid}/scenes", json={"scenes": payload})
        # 完成済みの動画がある状態にする
        path = tmp_path / "data" / pid / "project.json"
        import json

        data = json.loads(path.read_text(encoding="utf-8"))
        data["status"], data["output_file"] = "done", "out.mp4"
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        # 文が同じまま連動だけ入れる
        payload[0].update(narration_linked=True)
        r = client.put(f"/api/projects/{pid}/scenes", json={"scenes": payload})
        assert r.status_code == 200
        assert r.json()["status"] == "done" and r.json()["output_file"] == "out.mp4"
        assert r.json()["scenes"][0]["narration_linked"] is True


_JS_TWIN_CASES = [
    "今日は晴れです。\n\n明日は雨です。",
    "はじめに\n\n本日は晴れです。",
    "一行目\n二行目\n\n\n三行目",
    "Hello.\nWorld",
    "Hello,\nworld",
    "日本語\nABC\n日本語",
    "一。\r\n\r\n二。\r三。",
    "﻿前後　\n\n です ",
    "\x1f制御\x85文字\n\n続き",
    "",
    "\n \n\n",
]


@pytest.mark.skipif(shutil.which("node") is None, reason="node が無い")
def test_js_twin_matches_server(tmp_path):
    """画面の narrationFromSubtitle と、サーバーの narration_from_subtitle が同じ結果になること。"""
    start = INDEX_HTML.index("function narrationFromSubtitle")
    func = INDEX_HTML[start : INDEX_HTML.index("\n}\n", start) + 3]
    script = tmp_path / "twin.js"
    script.write_text(
        func + "\nconst cases = JSON.parse(process.argv[2]);\n"
        "console.log(JSON.stringify(cases.map(narrationFromSubtitle)));\n",
        encoding="utf-8",
    )
    out = subprocess.run(
        ["node", str(script), json.dumps(_JS_TWIN_CASES)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout
    assert json.loads(out) == [narration_from_subtitle(c) for c in _JS_TWIN_CASES]


class TestSaveThenTtsPlan:
    def test_linked_save_gives_same_plan_as_individual_narration(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 1)
        payload = _payload(client.get(f"/api/projects/{pid}").json())
        payload[0].update(subtitle="こんにちは。\n\nさようなら。", narration_linked=True)
        assert client.put(f"/api/projects/{pid}/scenes", json={"scenes": payload}).status_code == 200
        saved = client.get(f"/api/projects/{pid}").json()["scenes"][0]["narration"]
        plan_saved = client.post(f"/api/projects/{pid}/tts-plan", json={}).json()
        # 画面が入力中に送る見込み（連動中は字幕から作った読み）と、保存後の見込みが同じ
        body = {"scenes": [{"index": 0, "narration": narration_from_subtitle("こんにちは。\n\nさようなら。")}]}
        assert client.post(f"/api/projects/{pid}/tts-plan", json=body).json() == plan_saved
        assert saved == "こんにちは。\nさようなら。"
