"""字幕表示用原稿・原稿の長さ調整・改行入りのカード・経過時間。"""

from __future__ import annotations

import json

import pytest
from conftest import FakeClient, FakeScriptProvider
from fastapi.testclient import TestClient

from doc2video.ai.script import Card, generate_scenes
from doc2video.app import create_app
from doc2video.config import Settings
from doc2video.render.card import find_font, render_card, render_cover
from doc2video.render.subtitles import (
    SCENE_PAD,
    SENTENCE_GAP,
    SubtitleStyle,
    build_events,
    split_unit,
)


@pytest.fixture
def style() -> SubtitleStyle:
    return SubtitleStyle(font_path=find_font(), line_chars=24, font_size=56)


# ---- 改行入りの見出し ----
class TestMultilineCards:
    def test_render_card_with_newlines(self, tmp_path):
        out = render_card(
            Card(title="見出し\n二行目", bullets=["一つ目\nの要点", "二つ目"]),
            tmp_path / "c.png",
            find_font(),
        )
        assert out.is_file()

    def test_render_cover_with_newlines(self, tmp_path):
        out = render_cover("タイトル\n二行目", "サブ\nタイトル", tmp_path / "v.png", find_font())
        assert out.is_file()

    def test_ai_title_newlines_removed(self):
        def handler(prompt, n):
            return [{"title": "見出し\n二行目", "bullets": ["要点\nその2"], "narration": "あ。" * 150}]

        drafts = generate_scenes(FakeScriptProvider(handler), kind="text", text="本文", target_minutes=1)
        assert "\n" not in drafts[0].card.title
        assert drafts[0].card.title == "見出し 二行目"
        assert all("\n" not in b for b in drafts[0].card.bullets)


# ---- 原稿の長さ調整 ----
# 2026-11-21 の改善で、generate_scenes は長さを自動で調整しなくなった（1回目の原稿をそのまま返す）。
# 調整の関数（_fit_length / trim_to_length）は残しているので、ここでは直接呼んで確かめる。
def _drafts(*narrations: str, pages: bool = False) -> list:
    from doc2video.ai.script import SceneDraft

    return [
        SceneDraft(narration=n, page=i if pages else None, card=None if pages else Card(title=str(i)))
        for i, n in enumerate(narrations, start=1)
    ]


class TestFitLength:
    def test_generate_scenes_does_not_adjust(self):
        def handler(prompt, n):
            if "書き足" in prompt or "短く" in prompt:
                raise AssertionError("長さの調整は自動では頼まない")
            return [{"title": "一", "bullets": [], "narration": "短い原稿です。"}]

        provider = FakeScriptProvider(handler, backend="vertex")
        drafts = generate_scenes(provider, kind="text", text="本文", target_minutes=5)
        assert len(provider.calls) == 1
        assert drafts[0].narration == "短い原稿です。"

    def test_short_script_is_expanded(self):
        from doc2video.ai.script import _fit_length

        def handler(prompt, n):
            return {"narration": "長くした原稿です。" * 20}

        provider = FakeScriptProvider(handler, backend="vertex")
        progress: list[str] = []
        drafts = _drafts("短い原稿です。", "これも短い原稿です。")
        _fit_length(provider, drafts, 300, source_text="資料の本文", on_progress=progress.append)
        adjust = [c for c in provider.calls if "書き足" in c["prompt"]]
        assert len(adjust) >= 2  # シーンごとに頼む
        assert all("約" in c["prompt"] and "字" in c["prompt"] for c in adjust)
        assert all("資料の本文" in c["prompt"] for c in adjust)  # 元の資料も渡す
        assert all(d.narration.startswith("長くした原稿です。") for d in drafts)
        assert any("長さ" in p for p in progress)

    def test_close_to_target_is_not_adjusted(self):
        from doc2video.ai.script import _fit_length

        provider = FakeScriptProvider(lambda prompt, n: {"narration": "x"}, backend="vertex")
        _fit_length(provider, _drafts("あ" * 290), 300)
        assert provider.calls == []

    def test_too_long_is_shortened(self):
        from doc2video.ai.script import _fit_length

        provider = FakeScriptProvider(lambda prompt, n: {"narration": "い" * 300}, backend="vertex")
        drafts = _drafts("あ" * 1500)
        _fit_length(provider, drafts, 300)
        assert any("短く" in c["prompt"] for c in provider.calls)
        assert drafts[0].narration == "い" * 300

    def test_local_too_long_is_trimmed_without_ai(self):
        from doc2video.ai.script import _fit_length

        texts = ["".join(f"{p}ページの{i}番目の説明の文です。" for i in range(12)) for p in range(1, 26)]
        provider = FakeScriptProvider(lambda prompt, n: {"narration": "x"})  # backend="local"
        drafts = _drafts(*texts, pages=True)
        _fit_length(provider, drafts, 3000)
        assert provider.calls == []  # 削るのに AI は呼ばない
        total = sum(len(d.narration) for d in drafts)
        assert sum(len(t) for t in texts) > 3000 * 1.3
        assert 3000 * 0.7 <= total <= 3000 * 1.3
        for d, t in zip(drafts, texts, strict=True):
            assert d.narration.endswith("。")  # 文の切れ目で終わる
            assert t.startswith(d.narration)  # 先頭から残す

    def test_trim_skips_empty_scene_while_trimming_others(self):
        from doc2video.ai.script import SceneDraft, trim_to_length

        long_text = "長い説明の文です。" * 40  # 360 字
        drafts = [SceneDraft(narration=long_text, page=1), SceneDraft(narration="", page=2)]
        trim_to_length(drafts, 100)
        assert 0 < len(drafts[0].narration) < len(long_text)
        assert drafts[0].narration.endswith("。")
        assert drafts[1].narration == ""

    def test_trim_respects_min_scene_chars_and_empty(self):
        from doc2video.ai.script import SceneDraft, trim_to_length

        text = "一つ目の文です。\n二つ目の文です。\n三つ目の文です。\n四つ目の文です。"
        drafts = [SceneDraft(narration=text, page=1), SceneDraft(narration="", page=2)]
        trim_to_length(drafts, 16)
        # 目安は MIN_SCENE_CHARS（80 字）なので、元が 35 字なら削らない
        assert drafts[0].narration == text
        assert drafts[1].narration == ""

    def test_trim_keeps_newline_separators(self):
        from doc2video.ai.script import _trim_narration

        text = "一つ目の文です。\n二つ目の文です。\n三つ目の文です。\n四つ目の文です。"
        assert _trim_narration(text, 17) == "一つ目の文です。\n二つ目の文です。"

    def test_trim_closer_overshoot_is_kept(self):
        from doc2video.ai.script import _trim_narration

        # 9 字目で 1 文目が終わり、2 文目を足すと 19 字。want=15 なら 19 のほうが近い（4 < 6）
        text = "あいうえおかきく。けこさしすせそたち。つてと。"
        assert _trim_narration(text, 15) == "あいうえおかきく。けこさしすせそたち。"
        assert _trim_narration(text, 12) == "あいうえおかきく。"

    def test_trim_single_long_sentence_is_kept(self):
        from doc2video.ai.script import _trim_narration

        text = "とても長い一文" * 10 + "。"
        assert _trim_narration(text, 20) == text  # 1 文だけなら削っても 1 文残る
        # 句点のない長い原稿も 1 文として扱い、途中では切らない
        long_text = "あ" * 300
        assert _trim_narration(long_text, 100) == long_text

    def test_trim_does_not_cut_at_comma(self):
        from doc2video.ai.script import _trim_narration

        # 120 字を超える文は split_sentences だと読点で分かれるが、削るときは文の終わりでだけ切る
        long_sentence = "必要な管理としては、" + "決められた検査項目を守らせる、" * 10 + "などがあります。"
        text = "最初の文です。" + long_sentence + "最後の文です。"
        trimmed = _trim_narration(text, 60)
        assert trimmed == "最初の文です。"
        assert not trimmed.endswith("、")
        assert _trim_narration(text, len(text) - 5) == "最初の文です。" + long_sentence

    def test_trim_does_not_cut_at_newline_inside_sentence(self):
        from doc2video.ai.script import _trim_narration

        # 文の途中の改行（読点で終わる行）は切れ目にしない
        text = "最初です。\n\n  二番目の文、長い説明を続ける、\n三番目です。四番目です。"
        assert _trim_narration(text, 22) == "最初です。\n\n  二番目の文、長い説明を続ける、\n三番目です。"
        assert _trim_narration(text, 8) == "最初です。"

    def test_broken_adjustment_keeps_original(self):
        from doc2video.ai.script import _fit_length

        provider = FakeScriptProvider(lambda prompt, n: RuntimeError("壊れた応答"), backend="vertex")
        drafts = _drafts("短い原稿です。")
        _fit_length(provider, drafts, 300)
        assert drafts[0].narration == "短い原稿です。"

    def test_wrong_shape_adjustment_keeps_original(self):
        from doc2video.ai.script import _fit_length

        provider = FakeScriptProvider(lambda prompt, n: {"text": "形が違う"}, backend="vertex")
        drafts = _drafts("短い原稿です。")
        _fit_length(provider, drafts, 300)
        assert drafts[0].narration == "短い原稿です。"

    def test_verbatim_script_not_adjusted(self):
        def handler(prompt, n):
            return [{"title": "見出し", "bullets": []}]

        provider = FakeScriptProvider(handler)
        drafts = generate_scenes(
            provider, kind="script", script_mode="verbatim", text="短い台本です。", target_minutes=3
        )
        assert drafts[0].narration == "短い台本です。"
        assert not any("書き足" in c["prompt"] for c in provider.calls)

    def test_pdf_short_pages_are_returned_as_is(self):
        def handler(prompt, n):
            if "書き足" in prompt:
                raise AssertionError("長さの調整は自動では頼まない")
            return [{"page": 1, "narration": "短い説明。"}, {"page": 2, "narration": ""}]

        provider = FakeScriptProvider(handler)
        drafts = generate_scenes(
            provider, kind="pdf", page_count=2, page_texts=["一ページ目の文字", ""], target_minutes=1
        )
        assert len(provider.calls) == 1
        assert drafts[0].narration == "短い説明。"
        assert drafts[1].narration == ""

    def test_pdf_count_mismatch_retries_strict(self):
        def handler(prompt, n):
            if n == 1:
                return [{"page": 1, "narration": "一ページ目です。" * 30}]  # 件数が足りない
            return [
                {"page": 1, "narration": "一ページ目です。" * 30},
                {"page": 2, "narration": "二ページ目です。" * 30},
            ]

        provider = FakeScriptProvider(handler)
        drafts = generate_scenes(
            provider, kind="pdf", page_count=2, page_texts=["一", "二"], target_minutes=1
        )
        assert [c["strict"] for c in provider.calls[:2]] == [False, True]
        assert len(drafts) == 2

    def test_prompt_has_scene_guide(self):
        def handler(prompt, n):
            return [{"title": "一", "bullets": [], "narration": "あ" * 2400}]

        provider = FakeScriptProvider(handler)
        generate_scenes(provider, kind="text", text="本文", target_minutes=8)
        first = provider.calls[0]["prompt"]
        assert "シーン" in first and "8" in first


# ---- 字幕表示用原稿の分割 ----
class TestSubtitleUnits:
    def test_units_split_by_blank_lines(self):
        from doc2video.project import subtitle_units

        assert subtitle_units("一つ目\n二行目\n\n二つ目") == ["一つ目\n二行目", "二つ目"]

    def test_units_ignore_extra_blank_lines_and_crlf(self):
        from doc2video.project import subtitle_units

        text = "\r\n\r\n一つ目\r\n\r\n\r\n  \r\n二つ目\r\n\r\n"
        assert subtitle_units(text) == ["一つ目", "二つ目"]

    def test_empty(self):
        from doc2video.project import subtitle_units

        assert subtitle_units("") == []
        assert subtitle_units(" \n \n") == []


class TestSplitUnit:
    def test_explicit_newline_kept(self, style):
        chunks = split_unit("一行目\n二行目", 2.0, style)
        assert chunks == [("一行目\\N二行目", 2.0)]

    def test_long_line_wrapped(self, style):
        text = "あ" * 30  # 1行 24 字の設定なので折り返す
        chunks = split_unit(text, 3.0, style)
        assert len(chunks) == 1
        lines = chunks[0][0].split("\\N")
        assert len(lines) == 2
        assert "".join(lines) == text

    def test_more_than_two_lines_split(self, style):
        chunks = split_unit("一\n二\n三\n四\n五", 5.0, style)
        assert [c[0] for c in chunks] == ["一\\N二", "三\\N四", "五"]
        assert sum(d for _, d in chunks) == pytest.approx(5.0)
        assert chunks[0][1] == pytest.approx(2.0)


class TestBuildEventsWithSubtitles:
    def test_none_is_same_as_before(self, style):
        scenes = [[("一文目です。", 1.0), ("二文目です。", 2.0)]]
        assert build_events(scenes, None, style, subtitles=[None]) == build_events(scenes, None, style)

    def test_custom_subtitle_spread_by_chars(self, style):
        scenes = [[("一文目です。", 1.0), ("二文目です。", 2.0)]]
        events = build_events(scenes, None, style, subtitles=["あいう\n\nあいうえおかきくけ"])
        assert [e.text for e in events] == ["あいう", "あいうえおかきくけ"]
        span = 1.0 + 2.0 + SENTENCE_GAP
        assert events[0].start == pytest.approx(SCENE_PAD)
        assert events[-1].end == pytest.approx(SCENE_PAD + span)
        assert events[0].end - events[0].start == pytest.approx(span * 3 / 12)

    def test_whitespace_not_counted(self, style):
        scenes = [[("文。", 2.0)]]
        events = build_events(scenes, None, style, subtitles=["あ い\n\nうえ"])
        assert events[0].end - events[0].start == pytest.approx(1.0)

    def test_empty_subtitle_shows_nothing(self, style):
        scenes = [[("一文目です。", 1.0)], [("二文目です。", 1.0)]]
        events = build_events(scenes, None, style, subtitles=["", None])
        assert [e.text for e in events] == ["二文目です。"]

    def test_silent_scene_uses_scene_duration(self, style):
        scenes = [[]]
        events = build_events(scenes, [5.0], style, subtitles=["画像の説明"])
        assert len(events) == 1
        assert events[0].start == pytest.approx(SCENE_PAD)
        assert events[0].end == pytest.approx(5.0 - SCENE_PAD)

    def test_later_scene_offsets(self, style):
        scenes = [[("一。", 1.0)], [("二。", 1.0)]]
        events = build_events(scenes, [4.0, 4.0], style, subtitles=[None, "字幕"])
        assert events[1].start == pytest.approx(4.0 + SCENE_PAD)


# ---- API ----
def _handler(prompt, n):
    # 目標（1 分 = 300 字）に近い長さにして、長さの調整が起きないようにする
    return [
        {
            "title": "はじめに",
            "bullets": ["目的"],
            "narration": "これは最初のシーンです。" + "説明が続きます。" * 16,
        },
        {
            "title": "まとめ",
            "bullets": ["結論"],
            "narration": "最後のシーンです。" + "まとめが続きます。" * 16,
        },
    ]


@pytest.fixture
def api(tmp_path):
    fake = FakeClient(_handler, tts_seconds=0.4)
    settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data")
    app = create_app(settings=settings, client_factory=lambda: fake, run_sync=True)
    return TestClient(app), app


def _create(client) -> str:
    r = client.post(
        "/api/projects",
        data={
            "kind": "text",
            "text": "AI の資料です。" * 5,
            "target_minutes": "1",
            "voice": "Kore",
            "speed": "normal",
        },
    )
    assert r.status_code == 200, r.text
    return r.json()["id"]


def _put(client, pid, subtitles):
    p = client.get(f"/api/projects/{pid}").json()
    scenes = [
        {"index": s["index"], "narration": s["narration"], "card": s["card"], "subtitle": sub}
        for s, sub in zip(p["scenes"], subtitles, strict=True)
    ]
    return client.put(f"/api/projects/{pid}/scenes", json={"scenes": scenes})


class TestSubtitleApi:
    def test_job_started_at_recorded(self, api):
        client, _ = api
        pid = _create(client)
        p = client.get(f"/api/projects/{pid}").json()
        assert isinstance(p["job_started_at"], float)
        assert p["scenes"][0]["subtitle"] is None

    def test_save_subtitle(self, api):
        client, _ = api
        pid = _create(client)
        r = _put(client, pid, ["字幕の一行目\r\n二行目\r\n\r\n次の表示", None])
        assert r.status_code == 200, r.text
        scenes = r.json()["scenes"]
        assert scenes[0]["subtitle"] == "字幕の一行目\n二行目\n\n次の表示"
        assert scenes[1]["subtitle"] is None

    def test_null_relinks_and_blank_is_empty(self, api):
        client, _ = api
        pid = _create(client)
        _put(client, pid, ["直した字幕", "直した字幕2"])
        scenes = _put(client, pid, [None, "  \n "]).json()["scenes"]
        assert scenes[0]["subtitle"] is None
        assert scenes[1]["subtitle"] == ""

    def test_omitted_subtitle_keeps_custom(self, api):
        # subtitle を送らない（古い画面など）ときは、直した字幕を消さない
        client, _ = api
        pid = _create(client)
        _put(client, pid, ["直した字幕", None])
        p = client.get(f"/api/projects/{pid}").json()
        scenes = [{"index": s["index"], "narration": s["narration"], "card": s["card"]} for s in p["scenes"]]
        r = client.put(f"/api/projects/{pid}/scenes", json={"scenes": scenes})
        assert r.json()["scenes"][0]["subtitle"] == "直した字幕"

    def test_subtitle_change_resets_done(self, api):
        client, _ = api
        pid = _create(client)
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        assert client.get(f"/api/projects/{pid}").json()["status"] == "done"
        p = _put(client, pid, ["新しい字幕", None]).json()
        assert p["status"] == "script_ready"
        assert p["output_file"] is None

    def test_custom_subtitle_in_ass(self, api):
        client, app = api
        pid = _create(client)
        _put(client, pid, ["字幕のひとつめ\n\n字幕のふたつめ", None])
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        p = client.get(f"/api/projects/{pid}").json()
        assert p["status"] == "done", p["error"]
        ass = (app.state.store.dir(pid) / "work" / "subtitles.ass").read_text(encoding="utf-8")
        assert "字幕のひとつめ" in ass and "字幕のふたつめ" in ass
        assert "これは最初のシーンです。" not in ass  # 直したシーンは文単位の字幕を出さない
        assert "最後のシーンです。" in ass  # 直していないシーンは今まで通り

    def test_rescript_relinks_generated(self, api):
        client, _ = api
        pid = _create(client)
        _put(client, pid, ["直した字幕", None])
        assert client.post(f"/api/projects/{pid}/script").status_code == 200
        p = client.get(f"/api/projects/{pid}").json()
        assert all(s["subtitle"] is None for s in p["scenes"])

    def test_old_project_json_loads(self, api):
        client, app = api
        pid = _create(client)
        path = app.state.store.dir(pid) / "project.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data.pop("job_started_at", None)
        for s in data["scenes"]:
            s.pop("subtitle", None)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        p = client.get(f"/api/projects/{pid}").json()
        assert p["job_started_at"] is None
        assert p["scenes"][0]["subtitle"] is None


def test_save_retries_when_file_is_briefly_locked(tmp_path, monkeypatch):
    """Windows で他のアプリが一瞬 project.json を開いていても、保存（置き換え）が再試行で通ること。"""
    import os

    from doc2video import fileio as project_mod
    from doc2video.project import Project, ProjectInput, ProjectStore, Voice

    store = ProjectStore(tmp_path)
    p = Project(
        id="abc123",
        title="t",
        created_at="2026-01-01",
        input=ProjectInput(kind="text"),
        voice=Voice(name="Kore"),
    )
    store.create(p)
    real_replace = os.replace
    calls = {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError(5, "アクセスが拒否されました")
        real_replace(src, dst)

    monkeypatch.setattr(project_mod, "REPLACE_WAIT_SEC", 0)
    monkeypatch.setattr(project_mod.os, "replace", flaky)
    p.title = "変更後"
    store.save(p)
    monkeypatch.setattr(project_mod.os, "replace", real_replace)
    assert store.load("abc123").title == "変更後"
    # 1世代前のバックアップ（project.json.bak）の置き換えで 2 回失敗して 3 回目で通り、本体の置き換えが 4 回目
    assert calls["n"] == 4
    assert (tmp_path / "abc123" / "project.json.bak").is_file()
