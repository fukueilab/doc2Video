"""データの置き場所（paths）・ffmpeg の検索（tools）・VOICEVOX Nemo の検出・バージョン表記の変換のテスト。"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from doc2video import paths, tools, version
from doc2video.ai import voicevox
from doc2video.config import load_settings
from doc2video.errors import InputError


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


# ---- paths ----
class TestPaths:
    def test_dev_uses_repo_data(self):
        """開発時は今までどおり data/ を使う。"""
        assert paths.app_data_dir(env={}, frozen=False) == Path("data")
        assert paths.default_projects_dir(env={}, frozen=False) == Path("data") / "projects"
        assert paths.dotenv_path(env={}, frozen=False) == Path(".env")
        assert paths.default_model_dirs(env={}, frozen=False) == ["data/models"]

    def test_frozen_uses_localappdata(self, tmp_path):
        """インストール版は %LOCALAPPDATA%\\doc2Video の中に置く。"""
        env = {"LOCALAPPDATA": str(tmp_path)}
        root = tmp_path / "doc2Video"
        assert paths.app_data_dir(env=env, frozen=True) == root
        assert paths.default_projects_dir(env=env, frozen=True) == root / "projects"
        assert paths.dotenv_path(env=env, frozen=True) == root / ".env"
        assert paths.logs_dir(env=env, frozen=True) == root / "logs"
        assert paths.models_dir(env=env, frozen=True) == root / "models"
        assert paths.default_model_dirs(env=env, frozen=True) == [str(root / "models")]

    def test_frozen_without_localappdata_falls_back_to_home(self):
        root = paths.app_data_dir(env={}, frozen=True)
        assert root == Path.home() / "AppData" / "Local" / "doc2Video"

    def test_is_frozen_follows_sys(self, monkeypatch):
        import sys

        monkeypatch.setattr(sys, "frozen", True, raising=False)
        assert paths.is_frozen() is True
        monkeypatch.delattr(sys, "frozen")
        assert paths.is_frozen() is False

    def test_load_settings_default_data_dir(self):
        assert load_settings({}).data_dir == paths.default_projects_dir(env={})

    def test_d2v_data_dir_wins(self, tmp_path):
        """D2V_DATA_DIR があればそれを優先する（今の動作を保つ）。"""
        assert load_settings({"D2V_DATA_DIR": str(tmp_path / "x")}).data_dir == tmp_path / "x"

    def test_frozen_load_settings_uses_localappdata(self, tmp_path, monkeypatch):
        import sys

        monkeypatch.setattr(sys, "frozen", True, raising=False)
        env = {"LOCALAPPDATA": str(tmp_path)}
        assert load_settings(env).data_dir == tmp_path / "doc2Video" / "projects"


# ---- tools ----
class TestFindTool:
    @pytest.fixture(autouse=True)
    def _reset(self):
        tools.configure("")
        yield
        tools.configure("")

    def test_ffmpeg_dir_first(self, tmp_path):
        """設定の ffmpeg_dir が PATH より先に使われる。"""
        exe = _touch(tmp_path / "bin" / "ffmpeg.exe")
        found = tools.find_tool("ffmpeg", str(tmp_path / "bin"), env={}, which=lambda n: "C:/path/ffmpeg.exe")
        assert Path(found) == exe

    def test_configured_dir_used_when_argument_omitted(self, tmp_path):
        exe = _touch(tmp_path / "bin" / "ffprobe.exe")
        tools.configure(str(tmp_path / "bin"))
        assert Path(tools.find_tool("ffprobe", env={}, which=lambda n: None)) == exe

    def test_path_second(self, tmp_path):
        found = tools.find_tool("ffmpeg", str(tmp_path / "empty"), env={}, which=lambda n: "/usr/bin/ffmpeg")
        assert found == "/usr/bin/ffmpeg"

    def test_common_dirs_last(self, tmp_path):
        """winget（Gyan.FFmpeg）で入れた直後で PATH に無くても見つける。"""
        bin_dir = tmp_path / "Microsoft" / "WinGet" / "Packages" / "Gyan.FFmpeg_abc" / "ffmpeg-7.1-full" / "bin"
        exe = _touch(bin_dir / "ffmpeg.exe")
        env = {"LOCALAPPDATA": str(tmp_path)}
        assert bin_dir in tools.common_dirs(env)
        assert Path(tools.find_tool("ffmpeg", "", env=env, which=lambda n: None)) == exe

    def test_not_found(self, tmp_path):
        assert tools.find_tool("ffmpeg", "", env={"LOCALAPPDATA": str(tmp_path)}, which=lambda n: None) is None

    def test_no_window_flags(self):
        import os
        import subprocess

        expected = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        assert tools.no_window_flags() == expected


class TestValidateFfmpegDir:
    def test_empty_is_allowed(self):
        assert tools.validate_ffmpeg_dir("") == ""
        assert tools.validate_ffmpeg_dir("   ") == ""

    def test_ok(self, tmp_path):
        _touch(tmp_path / "ffmpeg.exe")
        _touch(tmp_path / "ffprobe.exe")
        assert Path(tools.validate_ffmpeg_dir(str(tmp_path))) == tmp_path.resolve()

    def test_missing_folder(self, tmp_path):
        with pytest.raises(InputError):
            tools.validate_ffmpeg_dir(str(tmp_path / "nope"))

    def test_ffprobe_missing(self, tmp_path):
        """ffmpeg.exe はあるが ffprobe.exe が無い → 両方必要と伝える。"""
        _touch(tmp_path / "ffmpeg.exe")
        with pytest.raises(InputError, match="ffprobe"):
            tools.validate_ffmpeg_dir(str(tmp_path))

    def test_file_instead_of_folder(self, tmp_path):
        f = _touch(tmp_path / "ffmpeg.exe")
        with pytest.raises(InputError):
            tools.validate_ffmpeg_dir(str(f))


# ---- VOICEVOX Nemo ----
class TestVoicevoxCandidates:
    def test_installed_app_data_locations(self, tmp_path):
        env = {"LOCALAPPDATA": str(tmp_path / "la")}
        cands = voicevox.exe_candidates(env=env, frozen=True)
        base = tmp_path / "la" / "doc2Video" / "voicevox_nemo_engine"
        assert base / "run.exe" in cands
        for variant in ("windows-cpu", "windows-directml", "windows-nvidia"):
            assert base / variant / "run.exe" in cands
        # CPU 版を先に使う
        assert cands.index(base / "windows-cpu" / "run.exe") < cands.index(base / "windows-nvidia" / "run.exe")

    def test_dev_candidate_only_in_dev(self, tmp_path):
        env = {"LOCALAPPDATA": str(tmp_path)}
        dev = voicevox.exe_candidates(env=env, frozen=False)
        assert any(c.parent.name == "windows-cpu" and str(tmp_path / "doc2Video") not in str(c) for c in dev)
        frozen = voicevox.exe_candidates(env=env, frozen=True)
        assert all(str(c).startswith(str(tmp_path)) for c in frozen)

    def test_vvpp_engine_with_nemo_in_name(self, tmp_path):
        engines = tmp_path / "ad" / "voicevox" / "vvpp-engines"
        nemo = _touch(engines / "VOICEVOX Nemo+abcd" / "run.exe")
        _touch(engines / "Other Engine+1234" / "run.exe")
        env = {"APPDATA": str(tmp_path / "ad")}
        cands = voicevox.exe_candidates(env=env, frozen=True)
        assert nemo in cands
        assert not [c for c in cands if "Other Engine" in str(c)]

    def test_vvpp_folder_missing_is_ok(self, tmp_path):
        env = {"APPDATA": str(tmp_path / "none")}
        assert voicevox.exe_candidates(env=env, frozen=True) == voicevox._engine_dir_exes(
            Path.home() / "AppData" / "Local" / "doc2Video" / "voicevox_nemo_engine"
        )

    def test_default_exe_picks_existing(self, tmp_path):
        exe = _touch(tmp_path / "la" / "doc2Video" / "voicevox_nemo_engine" / "windows-cpu" / "run.exe")
        env = {"LOCALAPPDATA": str(tmp_path / "la")}
        assert Path(voicevox.default_exe(env=env, frozen=True)) == exe

    def test_default_exe_empty_when_none(self, tmp_path):
        env = {"LOCALAPPDATA": str(tmp_path / "la"), "APPDATA": str(tmp_path / "ad")}
        assert voicevox.default_exe(env=env, frozen=True) == ""


# ---- バージョン表記 ----
@pytest.mark.parametrize(
    ("pep440", "semver", "numeric"),
    [
        ("0.1.0a11", "0.1.0-alpha.11", "0.1.0"),
        ("0.2.0b1", "0.2.0-beta.1", "0.2.0"),
        ("1.0.0rc2", "1.0.0-rc.2", "1.0.0"),
        ("1.0.0", "1.0.0", "1.0.0"),
    ],
)
def test_version_conversion(pep440, semver, numeric):
    assert version.pep440_to_semver(pep440) == semver
    assert version.numeric_version(pep440) == numeric


@pytest.mark.parametrize("bad", ["", "1.0", "abc", "1.0.0x1", "1.0.0a"])
def test_version_conversion_invalid(bad):
    with pytest.raises(ValueError):
        version.pep440_to_semver(bad)


def test_require_tool_ffprobe_message(monkeypatch):
    """ffprobe だけ無いときは「ffmpeg が見つからない」とは言わず、両方必要と伝える。"""
    monkeypatch.setattr(tools, "find_tool", lambda name, *a, **k: None)
    with pytest.raises(RuntimeError) as exc:
        tools.require_tool("ffprobe")
    message = str(exc.value)
    assert message.startswith("ffprobe が見つかりません")
    assert "ffmpeg が見つかりません" not in message
    assert "両方" in message


# ---- インストール版のツール検出----
class TestFindToolDir:
    def test_picks_folder_with_both(self, tmp_path):
        """ffmpeg だけのフォルダーを飛ばして、両方そろったフォルダーを選ぶ。"""
        only = tmp_path / "only"
        both = tmp_path / "both"
        _touch(only / "ffmpeg.exe")
        _touch(both / "ffmpeg.exe")
        _touch(both / "ffprobe.exe")
        env = {"PATH": f"{only}{os.pathsep}{both}"}
        assert tools.find_tool_dir("", env=env, which=lambda n: None) == both

    def test_split_folders_not_found(self, tmp_path):
        _touch(tmp_path / "a" / "ffmpeg.exe")
        _touch(tmp_path / "b" / "ffprobe.exe")
        env = {"PATH": f"{tmp_path / 'a'}{os.pathsep}{tmp_path / 'b'}"}
        assert tools.find_tool_dir("", env=env, which=lambda n: None) is None
        text = tools.diagnose("", env=env, which=lambda n: None)
        assert str(tmp_path / "a") in text and str(tmp_path / "b") in text

    def test_nothing(self, tmp_path):
        env = {"LOCALAPPDATA": str(tmp_path), "USERPROFILE": str(tmp_path), "PATH": ""}
        assert tools.find_tool_dir("", env=env, which=lambda n: None) is None
        assert "見つかりません" in tools.diagnose("", env=env, which=lambda n: None)

    def test_scoop_and_other_winget_package(self, tmp_path):
        scoop = tmp_path / "scoop" / "apps" / "ffmpeg" / "current" / "bin"
        _touch(scoop / "ffmpeg.exe")
        _touch(scoop / "ffprobe.exe")
        env = {"USERPROFILE": str(tmp_path), "PATH": ""}
        assert scoop in tools.common_dirs(env)
        wg = tmp_path / "L" / "Microsoft" / "WinGet" / "Packages" / "yt-dlp.FFmpeg_x" / "ffmpeg-n7" / "bin"
        _touch(wg / "ffmpeg.exe")
        assert wg in tools.common_dirs({"LOCALAPPDATA": str(tmp_path / "L")})

    def test_find_tool_uses_path_entries(self, tmp_path):
        exe = _touch(tmp_path / "x" / "ffprobe.exe")
        env = {"PATH": str(tmp_path / "x")}
        assert Path(tools.find_tool("ffprobe", "", env=env, which=lambda n: None)) == exe


class TestVoicevoxResolve:
    def test_nested_run_exe_found(self, tmp_path):
        exe = _touch(tmp_path / "la" / "doc2Video" / "voicevox_nemo_engine" / "x" / "y" / "run.exe")
        env = {"LOCALAPPDATA": str(tmp_path / "la")}
        assert exe in voicevox.exe_candidates(env=env, frozen=True)

    def test_programs_nemo_engine(self, tmp_path):
        exe = _touch(tmp_path / "la" / "Programs" / "voicevox_engine" / "VOICEVOX Nemo" / "run.exe")
        env = {"LOCALAPPDATA": str(tmp_path / "la")}
        assert voicevox.default_exe(env=env, frozen=True) == str(exe)

    def test_resolve_keeps_valid(self, tmp_path):
        exe = _touch(tmp_path / "run.exe")
        assert voicevox.resolve_exe(str(exe), env={"LOCALAPPDATA": str(tmp_path / "la")}, frozen=True) == str(exe)

    def test_resolve_switches_when_invalid(self, tmp_path):
        found = _touch(tmp_path / "la" / "doc2Video" / "voicevox_nemo_engine" / "windows-cpu" / "run.exe")
        env = {"LOCALAPPDATA": str(tmp_path / "la")}
        assert voicevox.resolve_exe("C:/gone/run.exe", env=env, frozen=True) == str(found)

    def test_resolve_returns_original_when_none(self, tmp_path):
        env = {"LOCALAPPDATA": str(tmp_path / "la"), "APPDATA": str(tmp_path / "ad")}
        assert voicevox.resolve_exe("C:/gone/run.exe", env=env, frozen=True) == "C:/gone/run.exe"

    def test_explain_folder_without_run_exe(self, tmp_path):
        base = tmp_path / "la" / "doc2Video" / "voicevox_nemo_engine" / "windows-cpu"
        _touch(base / "voicevox_core.dll")
        msg = voicevox.explain_missing_exe("", env={"LOCALAPPDATA": str(tmp_path / "la")}, frozen=True)
        assert "削除された可能性" in msg

    def test_explain_not_extracted(self, tmp_path):
        msg = voicevox.explain_missing_exe("", env={"LOCALAPPDATA": str(tmp_path / "la")}, frozen=True)
        assert "未展開" in msg and "voicevox_nemo_engine" in msg


# ---- 信頼されていないマウントポイント（WinError 448）などで OSError になる候補があっても検出を続ける ----
@pytest.fixture
def broken_mount(monkeypatch):
    """名前に speech.cpp を含むパスの stat / iterdir / glob が OSError(448) になる（この PC の PATH にある speech.cpp の current の再現）。"""
    err = OSError(448, "信頼されていないマウントポイントが含まれているため、パスをスキャンできません。")
    real_stat, real_iterdir, real_glob = Path.stat, Path.iterdir, Path.glob

    def stat(self, *a, **k):
        if "speech.cpp" in str(self):
            raise err
        return real_stat(self, *a, **k)

    def iterdir(self):
        if "speech.cpp" in str(self):
            raise err
        return real_iterdir(self)

    def glob(self, *a, **k):
        if "speech.cpp" in str(self):
            raise err
        return real_glob(self, *a, **k)

    monkeypatch.setattr(Path, "stat", stat)
    monkeypatch.setattr(Path, "iterdir", iterdir)
    monkeypatch.setattr(Path, "glob", glob)


class TestBrokenMountPoint:
    def test_find_tool_dir_skips_broken_candidate(self, tmp_path, broken_mount):
        good = tmp_path / "good"
        _touch(good / "ffmpeg.exe")
        _touch(good / "ffprobe.exe")
        env = {"PATH": f"{tmp_path / 'speech.cpp' / 'current'}{os.pathsep}{good}"}
        assert tools.find_tool_dir("", env=env, which=lambda n: None) == good
        assert "ffmpeg" in tools.diagnose("", env=env, which=lambda n: None)

    def test_find_tool_with_broken_configured_dir(self, tmp_path, broken_mount):
        good = _touch(tmp_path / "good" / "ffmpeg.exe")
        env = {"PATH": str(tmp_path / "good")}
        found = tools.find_tool("ffmpeg", str(tmp_path / "speech.cpp" / "current"), env=env, which=lambda n: None)
        assert Path(found) == good

    def test_common_dirs_with_broken_local(self, tmp_path, broken_mount):
        env = {"LOCALAPPDATA": str(tmp_path / "speech.cpp"), "USERPROFILE": str(tmp_path / "speech.cpp")}
        assert isinstance(tools.common_dirs(env), list)

    def test_default_exe_skips_broken_candidate(self, tmp_path, broken_mount):
        exe = _touch(tmp_path / "Programs" / "voicevox_engine" / "VOICEVOX Nemo" / "run.exe")
        env = {
            "LOCALAPPDATA": str(tmp_path),
            "APPDATA": str(tmp_path / "speech.cpp"),
        }
        assert voicevox.default_exe(env=env, frozen=True) == str(exe)
        assert voicevox.explain_missing_exe("", env=env, frozen=True)
        assert voicevox.resolve_exe(str(tmp_path / "speech.cpp" / "run.exe"), env=env, frozen=True) == str(exe)

    def test_setup_detect_api_returns_200(self, tmp_path, monkeypatch, broken_mount):
        from fastapi.testclient import TestClient

        from doc2video.app import create_app

        good = tmp_path / "good"
        _touch(good / "ffmpeg.exe")
        _touch(good / "ffprobe.exe")
        monkeypatch.setenv("PATH", f"{tmp_path / 'speech.cpp' / 'current'}{os.pathsep}{good}")
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "la"))
        res = TestClient(create_app()).get("/api/setup/detect")
        assert res.status_code == 200
        assert Path(res.json()["ffmpeg_dir"]) == good
