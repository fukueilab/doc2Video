"""機能の追加（2026-11-28）: 状態ファイルの1世代バックアップ（4-3）と音声のビットレート（12-7）。"""

import json
import logging
from datetime import UTC, datetime

import pytest
from conftest import FakeClient, make_wav
from fastapi.testclient import TestClient
from PIL import Image

from doc2video.app import create_app
from doc2video.config import Settings
from doc2video.fileio import backup_path, keep_backup
from doc2video.project import Project, ProjectInput, ProjectStore, Voice
from doc2video.render import compose
from doc2video.settings_store import SettingsStore


def _project(pid: str = "p1", title: str = "テスト") -> Project:
    return Project(
        id=pid,
        title=title,
        created_at=datetime.now(UTC).isoformat(),
        input=ProjectInput(kind="text", script_mode=None, target_minutes=3, source_file=None),
        voice=Voice(name="Kore", speed="normal"),
    )


# --- 4-3 状態ファイルのバックアップ ---


class TestKeepBackup:
    def test_no_file_no_backup(self, tmp_path):
        path = tmp_path / "state.json"
        keep_backup(path)
        assert not backup_path(path).exists()

    def test_copies_valid_json(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text('{"a": 1}', encoding="utf-8")
        keep_backup(path)
        assert backup_path(path).read_text(encoding="utf-8") == '{"a": 1}'
        assert backup_path(path).name == "state.json.bak"

    def test_broken_file_does_not_overwrite_good_backup(self, tmp_path, caplog):
        path = tmp_path / "state.json"
        backup_path(path).write_text('{"good": true}', encoding="utf-8")
        path.write_text('{"broken', encoding="utf-8")
        with caplog.at_level(logging.WARNING):
            keep_backup(path)
        assert backup_path(path).read_text(encoding="utf-8") == '{"good": true}'
        assert "バックアップを更新しません" in caplog.text

    def test_no_tmp_left(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text("{}", encoding="utf-8")
        keep_backup(path)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["state.json", "state.json.bak"]


class TestProjectBackup:
    def test_first_save_has_no_backup(self, tmp_path):
        store = ProjectStore(tmp_path)
        store.create(_project())
        assert not (tmp_path / "p1" / "project.json.bak").exists()

    def test_backup_is_previous_generation(self, tmp_path):
        store = ProjectStore(tmp_path)
        p = store.create(_project(title="1回目"))
        p.title = "2回目"
        store.save(p)
        p.title = "3回目"
        store.save(p)
        bak = json.loads((tmp_path / "p1" / "project.json.bak").read_text(encoding="utf-8"))
        assert bak["title"] == "2回目"
        assert store.load("p1").title == "3回目"

    def test_load_falls_back_to_backup_when_broken(self, tmp_path, caplog):
        store = ProjectStore(tmp_path)
        p = store.create(_project(title="1回目"))
        p.title = "2回目"
        store.save(p)
        (tmp_path / "p1" / "project.json").write_text("{壊れた", encoding="utf-8")
        with caplog.at_level(logging.WARNING):
            loaded = store.load("p1")
        assert loaded.title == "1回目"
        assert "バックアップを使います" in caplog.text
        # 一覧にも出る（壊れた1件が消えない）
        assert [x.id for x in store.list()] == ["p1"]
        # 次の保存で本体が直り、壊れた内容でバックアップを上書きしない
        store.save(loaded)
        assert store.load("p1").title == "1回目"
        assert (
            json.loads((tmp_path / "p1" / "project.json.bak").read_text(encoding="utf-8"))["title"] == "1回目"
        )

    def test_load_falls_back_when_cut_inside_multibyte_char(self, tmp_path):
        store = ProjectStore(tmp_path)
        p = store.create(_project(title="一回目"))
        p.title = "二回目"
        store.save(p)
        main = tmp_path / "p1" / "project.json"
        data = main.read_bytes()
        cut = data.index("二".encode()) + 1  # 「二」の UTF-8（3 バイト）の途中で切る
        main.write_bytes(data[:cut])
        assert store.load("p1").title == "一回目"
        assert [x.id for x in store.list()] == ["p1"]

    def test_backup_failure_does_not_block_save(self, tmp_path, monkeypatch, caplog):
        import doc2video.fileio as fileio

        store = ProjectStore(tmp_path)
        p = store.create(_project(title="1回目"))
        real_mkstemp = fileio.tempfile.mkstemp

        def failing_mkstemp(*args, **kwargs):
            if ".bak." in kwargs.get("prefix", ""):
                raise OSError(28, "ディスクの空きがありません")
            return real_mkstemp(*args, **kwargs)

        monkeypatch.setattr(fileio.tempfile, "mkstemp", failing_mkstemp)
        p.title = "2回目"
        with caplog.at_level(logging.WARNING):
            store.save(p)
        assert store.load("p1").title == "2回目"
        assert "バックアップを作れませんでした" in caplog.text
        assert not any(x.name.endswith(".tmp") for x in (tmp_path / "p1").iterdir())

    def test_broken_without_backup_raises(self, tmp_path):
        store = ProjectStore(tmp_path)
        store.create(_project())
        (tmp_path / "p1" / "project.json").write_text("{壊れた", encoding="utf-8")
        try:
            store.load("p1")
        except ValueError:
            pass
        else:
            raise AssertionError("壊れていてバックアップもないなら読み込みに失敗する")
        assert store.list() == []

    def test_backup_of_other_project_is_not_used(self, tmp_path):
        store = ProjectStore(tmp_path)
        store.create(_project())
        (tmp_path / "p1" / "project.json").write_text("{壊れた", encoding="utf-8")
        (tmp_path / "p1" / "project.json.bak").write_text(
            _project("other").model_dump_json(), encoding="utf-8"
        )
        try:
            store.load("p1")
        except ValueError:
            pass
        else:
            raise AssertionError("別のプロジェクトのバックアップは使わない")

    def test_deleted_project_is_not_revived_from_backup(self, tmp_path):
        store = ProjectStore(tmp_path)
        p = store.create(_project())
        store.save(p)
        (tmp_path / "p1" / "project.json").unlink()
        try:
            store.load("p1")
        except KeyError:
            pass
        else:
            raise AssertionError("本体が無いプロジェクトはバックアップから復活させない")


class TestSettingsBackup:
    def test_backup_and_fallback(self, tmp_path, caplog):
        store = SettingsStore(tmp_path)
        store.update({"subtitle_line_chars": 20})
        store.update({"subtitle_line_chars": 30})
        assert (
            json.loads((tmp_path / "settings.json.bak").read_text(encoding="utf-8"))["subtitle_line_chars"]
            == 20
        )
        (tmp_path / "settings.json").write_text("壊れた", encoding="utf-8")
        with caplog.at_level(logging.WARNING):
            assert store.load().subtitle_line_chars == 20
        assert "バックアップを使います" in caplog.text

    def test_both_broken_uses_defaults(self, tmp_path):
        store = SettingsStore(tmp_path)
        default = store.load().subtitle_line_chars
        (tmp_path / "settings.json").write_text("壊れた", encoding="utf-8")
        (tmp_path / "settings.json.bak").write_text("[]", encoding="utf-8")
        assert store.load().subtitle_line_chars == default


@pytest.fixture
def api_env(tmp_path):
    settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data")
    app = create_app(settings=settings, client_factory=lambda: FakeClient(), run_sync=True)
    return TestClient(app), ProjectStore(tmp_path / "data")


def test_copy_project_does_not_copy_backup(api_env):
    client, store = api_env
    p = store.create(_project())
    store.save(p)
    assert (store.dir("p1") / "project.json.bak").is_file()
    res = client.post("/api/projects/p1/copy")
    assert res.status_code == 200
    new_id = res.json()["id"]
    assert not (store.dir(new_id) / "project.json.bak").exists()
    assert store.load(new_id).title == "テスト（コピー）"


# --- 12-7 音声のビットレート ---


def test_audio_bitrate_is_128k(tmp_path, monkeypatch):
    calls = []
    real_run = compose.tools.run

    def spy(cmd, *args, **kwargs):
        calls.append(cmd)
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(compose.tools, "run", spy)
    img = tmp_path / "a.png"
    Image.new("RGB", (1920, 1080), (10, 120, 10)).save(img)
    audio = tmp_path / "a.wav"
    audio.write_bytes(make_wav(1.0))
    out = compose.compose_video([img], [1.0], audio, None, tmp_path / "o.mp4")
    assert out.is_file()
    cmd = next(c for c in calls if "-b:a" in c)
    assert cmd[cmd.index("-b:a") + 1] == "128k"
