"""機能の追加 第2弾: 出力ファイル名（1-2・1-3）・情報タブ（5-3）・「開く…」（5-5）。"""

import json
import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import unquote

from test_project_app import _create_text, env  # noqa: F401 - env はフィクスチャ

from doc2video import setup_checks, winapi
from doc2video.ai.script import Card
from doc2video.app import dialog_initial_dir
from doc2video.project import (
    Project,
    ProjectInput,
    ProjectStore,
    Scene,
    Voice,
    output_filename,
    safe_filename_part,
)
from doc2video.settings_store import AppSettings

TODAY = datetime.now().strftime("%Y%m%d")


def _download_name(response) -> str:
    """Content-Disposition のファイル名（日本語は filename*=utf-8'' で送られる）。"""
    disposition = response.headers["content-disposition"]
    if "filename*=utf-8''" in disposition:
        return unquote(disposition.split("filename*=utf-8''")[1])
    return disposition.split('filename="')[1].rstrip('"')


def _project(title="テスト", source_name=None, created_at=None, cover_title=None) -> Project:
    scenes = []
    if cover_title is not None:
        scenes.append(Scene(index=0, source="cover", card=Card(title=cover_title, bullets=[])))
    return Project(
        id="p1",
        title=title,
        created_at=created_at or datetime.now(UTC).isoformat(),
        input=ProjectInput(kind="pdf" if source_name else "text", source_name=source_name),
        voice=Voice(name="Kore"),
        scenes=scenes,
    )


# --- 1-2・1-3 出力ファイル名 ---


class TestOutputFilename:
    def test_typed_text_uses_date(self):
        assert output_filename(_project("AI の基礎")) == f"{TODAY}_AI の基礎.mp4"

    def test_date_is_local_date_of_created_at(self):
        created = datetime(2026, 1, 2, 3, 4, tzinfo=UTC)
        expected = created.astimezone().strftime("%Y%m%d")
        assert output_filename(_project("x", created_at=created.isoformat())) == f"{expected}_x.mp4"

    def test_no_hours_or_minutes(self):
        assert re.fullmatch(r"\d{8}_テスト\.mp4", output_filename(_project()))

    def test_file_input_uses_source_name(self):
        assert output_filename(_project("AI の基礎", source_name="研修資料")) == "研修資料_AI の基礎.mp4"

    def test_cover_title_has_priority(self):
        p = _project("研修資料", source_name="研修資料", cover_title="生成 AI\n入門")
        assert output_filename(p) == "研修資料_生成 AI 入門.mp4"

    def test_title_same_as_source_is_not_repeated(self):
        assert output_filename(_project("研修資料", source_name="研修資料")) == "研修資料.mp4"

    def test_unsafe_characters_replaced(self):
        name = output_filename(_project('a/b:c*d?"e<f>g|h\\i'))
        assert name == f"{TODAY}_a_b_c_d__e_f_g_h_i.mp4"

    def test_long_title_is_cut(self):
        name = output_filename(_project("あ" * 100))
        assert name == f"{TODAY}_{'あ' * 60}.mp4"

    def test_empty_title(self):
        assert output_filename(_project("")) == f"{TODAY}.mp4"
        assert output_filename(_project("  ", source_name="資料")) == "資料.mp4"

    def test_reserved_windows_name(self):
        assert output_filename(_project("CON", source_name="CON")) == "_CON.mp4"

    def test_safe_filename_part(self):
        assert safe_filename_part(" a \n b\t c ") == "a b c"
        assert safe_filename_part("末尾. ") == "末尾"
        assert safe_filename_part(None) == ""
        assert safe_filename_part("😀絵文字") == "😀絵文字"


class TestOutputFileOnDisk:
    def test_render_writes_named_file_and_download_name(self, env, tmp_path):  # noqa: F811
        client, _, _ = env
        pid = _create_text(client)
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        p = client.get(f"/api/projects/{pid}").json()
        assert p["status"] == "done", p["error"]
        expected = f"{TODAY}_{safe_filename_part(p['title'])}.mp4"
        assert (tmp_path / "data" / pid / expected).is_file()
        assert not (tmp_path / "data" / pid / "output.mp4").exists()
        video = client.get(f"/api/projects/{pid}/video")
        assert video.status_code == 200
        assert _download_name(video) == expected

    def test_rename_on_rerender_removes_previous(self, env, tmp_path):  # noqa: F811
        client, _, _ = env
        pid = _create_text(client)
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        pdir = tmp_path / "data" / pid
        first = sorted(x.name for x in pdir.glob("*.mp4"))
        assert len(first) == 1 and first[0].startswith(TODAY)
        # 同じ名前の作り直しでは残る
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        assert sorted(x.name for x in pdir.glob("*.mp4")) == first
        # 名前が変わったら前の動画は消える（利用者が置いた動画には触れない）
        (pdir / "利用者の動画.mp4").write_bytes(b"x")
        store = ProjectStore(tmp_path / "data")
        project = store.load(pid)
        project.title = "別のタイトル"
        store.save(project)
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        names = sorted(x.name for x in pdir.glob("*.mp4"))
        assert names == sorted([f"{TODAY}_別のタイトル.mp4", "利用者の動画.mp4"])
        assert store.load(pid).output_file == f"{TODAY}_別のタイトル.mp4"

    def test_legacy_output_mp4_removed_on_rerender(self, env, tmp_path):  # noqa: F811
        """0.1.0-alpha.18 までに書き出した動画（output.mp4）は、作り直したときに消える。"""
        client, _, _ = env
        pid = _create_text(client)
        pdir = tmp_path / "data" / pid
        # 古い版の project.json（last_output_file が無く、output_file が output.mp4）を再現する
        raw = json.loads((pdir / "project.json").read_text(encoding="utf-8"))
        raw.pop("last_output_file", None)
        raw.update(status="done", output_file="output.mp4")
        (pdir / "project.json").write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        (pdir / "output.mp4").write_bytes(b"old")
        assert ProjectStore(tmp_path / "data").load(pid).last_output_file == "output.mp4"
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        assert not (pdir / "output.mp4").exists()
        assert len(list(pdir.glob(f"{TODAY}_*.mp4"))) == 1

    def test_user_output_mp4_in_new_project_is_kept(self, env, tmp_path):  # noqa: F811
        """今の版で作ったプロジェクトに利用者が置いた output.mp4 は消さない。"""
        client, _, _ = env
        pid = _create_text(client)
        pdir = tmp_path / "data" / pid
        (pdir / "output.mp4").write_bytes(b"mine")
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        assert (pdir / "output.mp4").read_bytes() == b"mine"

    def test_case_only_rename_keeps_new_video(self, env, tmp_path):  # noqa: F811
        """大文字と小文字だけが変わった作り直しで、今書き出した動画を消さない（Windows では同じファイル）。"""
        client, _, _ = env
        pid = _create_text(client)
        store = ProjectStore(tmp_path / "data")
        project = store.load(pid)
        project.title = "doc2video intro"
        store.save(project)
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        project = store.load(pid)
        project.title = "Doc2Video intro"
        store.save(project)
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        p = store.load(pid)
        assert p.status == "done"
        assert (tmp_path / "data" / pid / p.output_file).is_file()
        assert client.get(f"/api/projects/{pid}/video").status_code == 200

    def test_locked_previous_video_is_logged_and_render_continues(self, env, tmp_path, monkeypatch, caplog):  # noqa: F811
        client, _, _ = env
        pid = _create_text(client)
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        store = ProjectStore(tmp_path / "data")
        project = store.load(pid)
        old = project.output_file
        project.title = "新しい名前"
        store.save(project)
        real_unlink = Path.unlink

        def locked(self, *args, **kwargs):
            if self.name == old:
                raise PermissionError(32, "別のプロセスが使用中です")
            return real_unlink(self, *args, **kwargs)

        monkeypatch.setattr(Path, "unlink", locked)
        with caplog.at_level(logging.WARNING):
            assert client.post(f"/api/projects/{pid}/render").status_code == 200
        p = store.load(pid)
        assert p.status == "done" and p.output_file == f"{TODAY}_新しい名前.mp4"
        assert "前の動画を削除できませんでした" in caplog.text

    def test_leftovers_of_previous_name_are_removed(self, env, tmp_path):  # noqa: F811
        client, _, _ = env
        pid = _create_text(client)
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        pdir = tmp_path / "data" / pid
        store = ProjectStore(tmp_path / "data")
        old_stem = Path(store.load(pid).output_file).stem
        (pdir / f"{old_stem}.filter.txt").write_text("x", encoding="utf-8")
        (pdir / f"{old_stem}.tmp.mp4").write_bytes(b"x")
        project = store.load(pid)
        project.title = "別名"
        store.save(project)
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        assert sorted(
            x.name for x in pdir.iterdir() if x.is_file() and x.suffix in (".mp4", ".txt")
        ) == sorted([f"{TODAY}_別名.mp4", "source.txt"])

    def test_copy_keeps_file_and_download_name_has_copy(self, env, tmp_path):  # noqa: F811
        client, _, _ = env
        pid = _create_text(client)
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        original = ProjectStore(tmp_path / "data").load(pid).output_file
        new_id = client.post(f"/api/projects/{pid}/copy").json()["id"]
        copy = ProjectStore(tmp_path / "data").load(new_id)
        assert copy.output_file == original and (tmp_path / "data" / new_id / original).is_file()
        name = _download_name(client.get(f"/api/projects/{new_id}/video"))
        assert name.endswith("（コピー）.mp4")

    def test_legacy_done_project_still_downloads(self, env, tmp_path):  # noqa: F811
        client, _, _ = env
        pid = _create_text(client)
        store = ProjectStore(tmp_path / "data")
        project = store.load(pid)
        (tmp_path / "data" / pid / "output.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
        project.status = "done"
        project.output_file = "output.mp4"
        store.save(project)
        r = client.get(f"/api/projects/{pid}/video")
        assert r.status_code == 200
        assert _download_name(r) == f"{TODAY}_{safe_filename_part(project.title)}.mp4"


class TestSourceName:
    def test_text_with_source_name(self, env):  # noqa: F811
        client, _, _ = env
        r = client.post(
            "/api/projects",
            data={
                "kind": "text",
                "text": "AI についての資料本文です。" * 5,
                "target_minutes": "1",
                "voice": "Kore",
                "speed": "normal",
                "source_name": "社内勉強会.md",
            },
        )
        assert r.status_code == 200, r.text
        p = client.get(f"/api/projects/{r.json()['id']}").json()
        assert p["input"]["source_name"] == "社内勉強会"

    def test_unsafe_source_name_is_sanitized(self, env):  # noqa: F811
        client, _, _ = env
        r = client.post(
            "/api/projects",
            data={
                "kind": "text",
                "text": "AI についての資料本文です。" * 5,
                "target_minutes": "1",
                "voice": "Kore",
                "speed": "normal",
                "source_name": "..\\..\\a:b<c>.txt",
            },
        )
        assert r.status_code == 200, r.text
        name = client.get(f"/api/projects/{r.json()['id']}").json()["input"]["source_name"]
        assert name and not re.search(r'[\\/:*?"<>|]', name)

    def test_typed_text_has_no_source_name(self, env):  # noqa: F811
        client, _, _ = env
        pid = _create_text(client)
        assert client.get(f"/api/projects/{pid}").json()["input"]["source_name"] is None

    def test_pdf_uses_upload_name(self, env, pdf_factory):  # noqa: F811
        client, fake, _ = env
        fake.text_handler = lambda prompt, n: [
            {"page": i + 1, "narration": f"{i + 1}ページ目。"} for i in range(3)
        ]
        r = client.post(
            "/api/projects",
            data={"kind": "pdf", "target_minutes": "1", "voice": "Kore", "speed": "normal"},
            files={"file": ("営業資料 2026.pdf", pdf_factory(3), "application/pdf")},
        )
        assert r.status_code == 200, r.text
        pid = r.json()["id"]
        assert client.get(f"/api/projects/{pid}").json()["input"]["source_name"] == "営業資料 2026"
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        assert _download_name(client.get(f"/api/projects/{pid}/video")) == "営業資料 2026.mp4"


# --- 5-3 情報タブ ---


def test_info_api(env):  # noqa: F811
    client, _, _ = env
    r = client.get("/api/info")
    assert r.status_code == 200
    body = r.json()
    assert re.match(r"^\d+\.\d+\.\d+(-(alpha|beta|rc)\.\d+)?$|^unknown$", body["version"])
    assert body["data_dir"] and body["projects_dir"]
    assert [link["url"] for link in body["links"]] == [x["url"] for x in setup_checks.LINKS.values()]
    assert any("term" in link["url"] for link in body["links"])


def test_info_tab_in_page(env):  # noqa: F811
    client, _, _ = env
    html = client.get("/").text
    assert 'data-tab="info"' in html and 'data-pane="info"' in html


# --- 5-5 「開く…」 ---


class TestDialogKinds:
    def test_voicevox_exe_and_ffmpeg_kinds(self, env, monkeypatch):  # noqa: F811
        client, _, _ = env
        seen = []

        def fake(title, filters, initial_dir=None):
            seen.append((title, filters))
            return "C:\\x\\run.exe"

        monkeypatch.setattr(winapi, "open_file_dialog", fake)
        for kind, pattern in (("voicevox_exe", "run.exe"), ("ffmpeg", "ffmpeg.exe")):
            r = client.post("/api/dialog/open-file", json={"kind": kind})
            assert r.status_code == 200, r.text
            assert any(p == pattern for _, p in seen[-1][1])

    def test_unknown_kind_is_400(self, env):  # noqa: F811
        client, _, _ = env
        assert client.post("/api/dialog/open-file", json={"kind": "exe"}).status_code == 400

    def test_initial_dir(self, tmp_path):
        engine = tmp_path / "engine"
        engine.mkdir()
        (engine / "run.exe").write_bytes(b"")
        st = AppSettings(voicevox_exe=str(engine / "run.exe"), ffmpeg_dir=str(tmp_path))
        assert dialog_initial_dir("voicevox_exe", st) == str(engine)
        assert dialog_initial_dir("ffmpeg", st) == str(tmp_path)
        assert dialog_initial_dir("ffmpeg", AppSettings(ffmpeg_dir=str(tmp_path / "無い"))) is None
        assert dialog_initial_dir("unknown", st) is None

    def test_buttons_in_pages(self, env):  # noqa: F811
        client, _, _ = env
        assert 'id="voicevox-exe-open"' in client.get("/").text
        setup = client.get("/setup").text
        assert 'id="ffmpeg-open"' in setup and 'id="voicevox-open"' in setup
