"""作った動画の保存先の設定。"""

import io
import json
import zipfile

import pytest
from conftest import FakeClient
from fastapi.testclient import TestClient
from test_project_app import _create_text, _script_handler

from doc2video import winapi
from doc2video.app import create_app
from doc2video.config import Settings
from doc2video.errors import InputError
from doc2video.settings_store import SettingsStore, validate_projects_dir


@pytest.fixture
def env(tmp_path):
    fake = FakeClient(_script_handler, tts_seconds=0.4)
    settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data" / "projects")
    app = create_app(settings=settings, client_factory=lambda: fake, run_sync=True)
    return TestClient(app), app, tmp_path


# --- 検査 ---


class TestValidate:
    def test_empty_means_default(self):
        assert validate_projects_dir("") == ""
        assert validate_projects_dir('  ""  ') == ""

    def test_existing_folder(self, tmp_path):
        assert validate_projects_dir(str(tmp_path)) == str(tmp_path.resolve())

    def test_quoted_and_created(self, tmp_path):
        target = tmp_path / "新しい" / "保存先"
        assert validate_projects_dir(f' "{target}" ') == str(target.resolve())
        assert target.is_dir()
        assert list(target.iterdir()) == []  # 書き込みの確認に使ったファイルを残さない

    def test_relative_is_rejected(self):
        with pytest.raises(InputError, match="フォルダーの場所をすべて"):
            validate_projects_dir("videos")

    def test_file_is_rejected(self, tmp_path):
        f = tmp_path / "a.txt"
        f.write_text("x", encoding="utf-8")
        with pytest.raises(InputError, match="ファイル"):
            validate_projects_dir(str(f))

    def test_cannot_create(self, tmp_path):
        f = tmp_path / "a.txt"
        f.write_text("x", encoding="utf-8")
        with pytest.raises(InputError, match="作れないか"):
            validate_projects_dir(str(f / "sub"))


# --- 切り替え ---


class TestSwitch:
    def test_switch_list_and_new_projects(self, env):
        client, app, tmp_path = env
        old_id = _create_text(client)
        old_root = tmp_path / "data" / "projects"
        assert (old_root / old_id / "project.json").is_file()

        new_root = tmp_path / "共有" / "動画"
        r = client.put("/api/settings", json={"projects_dir": str(new_root)})
        assert r.status_code == 200, r.text
        assert r.json()["projects_dir"] == str(new_root.resolve())
        # 一覧は新しい保存先だけ。これまでの動画は元の場所に残る
        assert client.get("/api/projects").json() == []
        assert (old_root / old_id / "project.json").is_file()
        new_id = _create_text(client)
        assert (new_root / new_id / "project.json").is_file()
        assert not (old_root / new_id).exists()
        info = client.get("/api/info").json()
        assert info["projects_dir"] == str(new_root.resolve())
        assert info["projects_dir_is_default"] is False
        assert info["projects_dir_default"] == str(old_root.resolve())

        # 既定に戻すと、元の動画が一覧に戻る
        assert client.put("/api/settings", json={"projects_dir": ""}).status_code == 200
        assert [p["id"] for p in client.get("/api/projects").json()] == [old_id]
        assert client.get("/api/info").json()["projects_dir_is_default"] is True

    def test_startup_uses_saved_setting(self, tmp_path):
        new_root = tmp_path / "保存先"
        settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data" / "projects")
        SettingsStore(tmp_path / "data").update({"projects_dir": str(new_root)})
        app = create_app(settings=settings, client_factory=lambda: FakeClient(_script_handler), run_sync=True)
        client = TestClient(app)
        pid = _create_text(client)
        assert (new_root / pid / "project.json").is_file()

    def test_missing_folder_at_startup_lists_nothing(self, tmp_path):
        gone = tmp_path / "外したUSB"
        settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data" / "projects")
        sstore = SettingsStore(tmp_path / "data")
        sstore.update({"projects_dir": str(gone)})
        gone.rmdir()
        app = create_app(settings=settings, client_factory=lambda: FakeClient(_script_handler), run_sync=True)
        client = TestClient(app)
        assert client.get("/api/projects").json() == []
        pid = _create_text(client)  # 作るときにフォルダーを作り直す
        assert (gone / pid / "project.json").is_file()

    @pytest.mark.parametrize("value", ["relative/dir"])
    def test_bad_value_is_400_and_nothing_changes(self, env, value):
        client, app, tmp_path = env
        before = app.state.store.root
        r = client.put("/api/settings", json={"projects_dir": value})
        assert r.status_code == 400
        assert app.state.store.root == before
        assert client.get("/api/settings").json()["projects_dir"] == ""

    def test_cannot_change_while_job_running(self, env):
        client, app, tmp_path = env
        app.state.jobs.busy_project_id = "running"  # 実行中にする
        try:
            r = client.put("/api/settings", json={"projects_dir": str(tmp_path / "x")})
            assert r.status_code == 409
            # 保存先を変えない保存（ほかの設定）はできる
            assert (
                client.put("/api/settings", json={"subtitle_line_chars": 20, "projects_dir": ""}).status_code
                == 200
            )
            # 復元もしない
            blob = io.BytesIO()
            with zipfile.ZipFile(blob, "w") as zf:
                zf.writestr("settings.json", json.dumps({}))
            r = client.post(
                "/api/settings/restore", files={"file": ("b.zip", blob.getvalue(), "application/zip")}
            )
            assert r.status_code == 409
        finally:
            app.state.jobs.busy_project_id = None

    def test_same_value_while_running_is_allowed(self, env):
        client, app, tmp_path = env
        target = tmp_path / "同じ"
        assert client.put("/api/settings", json={"projects_dir": str(target)}).status_code == 200
        app.state.jobs.busy_project_id = "running"
        try:
            saved = client.get("/api/settings").json()["projects_dir"]
            assert client.put("/api/settings", json={"projects_dir": saved}).status_code == 200
        finally:
            app.state.jobs.busy_project_id = None


# --- 復元 ---


def _backup(data: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("settings.json", json.dumps(data))
    return buf.getvalue()


class TestRestore:
    def test_restore_existing_folder_switches(self, env):
        client, app, tmp_path = env
        target = tmp_path / "復元先"
        target.mkdir()
        r = client.post(
            "/api/settings/restore",
            files={"file": ("b.zip", _backup({"projects_dir": str(target)}), "application/zip")},
        )
        assert r.status_code == 200, r.text
        assert app.state.store.root.resolve() == target.resolve()

    def test_restore_missing_folder_keeps_current(self, env):
        client, app, tmp_path = env
        before = app.state.store.root
        r = client.post(
            "/api/settings/restore",
            files={"file": ("b.zip", _backup({"projects_dir": "Z:/別のPC/動画"}), "application/zip")},
        )
        assert r.status_code == 200, r.text
        assert any("保存先" in w for w in r.json()["warnings"])
        assert app.state.store.root == before
        assert r.json()["settings"]["projects_dir"] == ""


# --- フォルダー選択のダイアログ ---


class TestFolderDialog:
    def test_returns_path(self, env, monkeypatch):
        client, app, tmp_path = env
        seen = {}

        def fake(title, initial_dir=None):
            seen["initial"] = initial_dir
            return "C:\\Users\\me\\Documents\\動画"

        monkeypatch.setattr(winapi, "open_folder_dialog", fake)
        r = client.post("/api/dialog/open-folder", json={})
        assert r.status_code == 200
        assert r.json() == {"path": "C:\\Users\\me\\Documents\\動画"}
        assert seen["initial"] == str(app.state.store.root)

    def test_cancel(self, env, monkeypatch):
        client, _, _ = env
        monkeypatch.setattr(winapi, "open_folder_dialog", lambda *a, **k: None)
        assert client.post("/api/dialog/open-folder", json={}).json() == {"path": None}

    def test_unavailable(self, env, monkeypatch):
        client, _, _ = env

        def fail(*a, **k):
            raise OSError("no shell32")

        monkeypatch.setattr(winapi, "open_folder_dialog", fail)
        r = client.post("/api/dialog/open-folder", json={})
        assert r.status_code == 501 and "入力してください" in r.json()["detail"]

    def test_requires_json(self, env):
        client, _, _ = env
        assert client.post("/api/dialog/open-folder").status_code == 415


def test_page_has_projects_dir_controls(env):
    client, _, _ = env
    html = client.get("/").text
    for marker in (
        'id="set-projects-dir"',
        'id="projects-dir-open"',
        'id="projects-dir-apply"',
        'id="projects-dir-reset"',
        ">保存先・情報<",
    ):
        assert marker in html


# --- レビューで見つかった競合・抜け ---


class TestRaces:
    def test_restore_rechecks_busy_inside_lock(self, env, monkeypatch):
        """ZIP を読んでいる間にジョブが始まったら、復元しない（保存先も設定も変えない）。"""
        client, app, tmp_path = env
        target = tmp_path / "復元先"
        target.mkdir()
        sstore = app.state.settings_store
        real_read = sstore.read_backup

        def read_then_start_job(blob):
            result = real_read(blob)
            app.state.jobs.busy_project_id = "started-meanwhile"  # 読んでいる間に動画生成が始まった
            return result

        monkeypatch.setattr(sstore, "read_backup", read_then_start_job)
        before = app.state.store.root
        try:
            r = client.post(
                "/api/settings/restore",
                files={
                    "file": (
                        "b.zip",
                        _backup({"projects_dir": str(target), "subtitle_line_chars": 33}),
                        "application/zip",
                    )
                },
            )
            assert r.status_code == 409
            assert app.state.store.root == before
            assert client.get("/api/settings").json()["subtitle_line_chars"] != 33
        finally:
            app.state.jobs.busy_project_id = None

    def test_switch_during_create_does_not_split_project(self, env, monkeypatch):
        """資料を書いている間に保存先が変わったら、2つのフォルダーに分けずに 409 で作り直してもらう。"""
        client, app, tmp_path = env
        import doc2video.app as app_module

        new_root = tmp_path / "途中で切り替え"
        new_root.mkdir()
        old_root = app.state.store.root
        real_inspect = app_module.validate_text

        def switch_while_writing(text):
            result = real_inspect(text)
            app.state.store.root = new_root  # 別のタブで保存先を変えた
            return result

        monkeypatch.setattr(app_module, "validate_text", switch_while_writing)
        r = client.post(
            "/api/projects",
            data={
                "kind": "text",
                "text": "AI についての資料本文です。" * 5,
                "target_minutes": "1",
                "voice": "Kore",
                "speed": "normal",
            },
        )
        # 切り替えは store.dir(pid) の前に起きるので、このケースはそのまま新しい保存先にそろって作られる
        assert r.status_code == 200, r.text
        pid = r.json()["id"]
        assert (new_root / pid / "project.json").is_file() and (new_root / pid / "source.txt").is_file()
        assert not (old_root / pid).exists()

    def test_switch_after_files_written_is_conflict(self, env, monkeypatch):
        client, app, tmp_path = env
        new_root = tmp_path / "書いた後で切り替え"
        new_root.mkdir()
        old_root = app.state.store.root
        store = app.state.store
        real_dir = store.dir
        calls = {"n": 0}

        def dir_switching(pid):
            calls["n"] += 1
            path = real_dir(pid)
            if calls["n"] == 1:
                store.root = new_root  # 1回目（資料を書く場所を決めた直後）に切り替わる
            return path

        monkeypatch.setattr(store, "dir", dir_switching)
        r = client.post(
            "/api/projects",
            data={
                "kind": "text",
                "text": "AI についての資料本文です。" * 5,
                "target_minutes": "1",
                "voice": "Kore",
                "speed": "normal",
            },
        )
        assert r.status_code == 409 and "保存先が変わりました" in r.json()["detail"]
        # どちらの保存先にも書きかけを残さない
        assert not old_root.exists() or list(old_root.iterdir()) == []
        assert list(new_root.iterdir()) == []


class TestRestoreValidation:
    def test_relative_restored_folder_keeps_current(self, env, monkeypatch):
        client, app, tmp_path = env
        (tmp_path / "rel").mkdir()
        monkeypatch.chdir(tmp_path)  # 相対パスが「たまたま存在する」状況
        before = app.state.store.root
        r = client.post(
            "/api/settings/restore",
            files={"file": ("b.zip", _backup({"projects_dir": "rel"}), "application/zip")},
        )
        assert r.status_code == 200, r.text
        assert any("保存先" in w for w in r.json()["warnings"])
        assert r.json()["settings"]["projects_dir"] == ""
        assert app.state.store.root == before


def test_nul_character_is_400(env):
    client, _, _ = env
    assert client.put("/api/settings", json={"projects_dir": "C:\a\u0000b"}).status_code == 400


def test_missing_configured_folder_is_logged_at_startup(tmp_path, caplog):
    import logging

    gone = tmp_path / "外したUSB"
    settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data" / "projects")
    SettingsStore(tmp_path / "data").update({"projects_dir": str(gone)})
    gone.rmdir()
    app = create_app(settings=settings, client_factory=lambda: FakeClient(_script_handler), run_sync=True)
    with caplog.at_level(logging.WARNING), TestClient(app):
        pass
    assert "作った動画の保存先が見つかりません" in caplog.text


def test_create_reports_unwritable_root(env, monkeypatch):
    client, app, tmp_path = env
    blocker = tmp_path / "file-not-folder"
    blocker.write_text("x", encoding="utf-8")
    app.state.store.root = blocker  # フォルダーを作れない保存先
    r = client.post(
        "/api/projects",
        data={
            "kind": "text",
            "text": "AI についての資料本文です。" * 5,
            "target_minutes": "1",
            "voice": "Kore",
            "speed": "normal",
        },
    )
    assert r.status_code == 400 and "保存先" in r.json()["detail"]
