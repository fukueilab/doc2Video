"""セットアップウィザードのチェック（setup_checks）のテスト。外部ソフト・ネットワークは SetupContext の注入で差し替える。"""

from __future__ import annotations

import json
from collections import namedtuple
from pathlib import Path

import pytest

from doc2video import setup_checks as sc
from doc2video import tools
from doc2video.errors import InputError
from doc2video.settings_store import AppSettings

GB = 1024**3
Usage = namedtuple("Usage", "total used free")
SECRET = "AIzaSy-very-secret-key-123"


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


@pytest.fixture(autouse=True)
def _reset_tools(monkeypatch):
    # テスト用の空の ffmpeg.exe は実行できないので、-version の取得だけ差し替える
    monkeypatch.setattr(sc, "tool_version", lambda exe: "ffmpeg version test")
    tools.configure("")
    yield
    tools.configure("")


@pytest.fixture
def ffmpeg_dir(tmp_path) -> Path:
    d = tmp_path / "ffbin"
    _touch(d / "ffmpeg.exe")
    _touch(d / "ffprobe.exe")
    return d


def make_ctx(tmp_path: Path, ffmpeg_dir: Path | None = None, **settings) -> sc.SetupContext:
    """すべて OK になる既定の環境（外部依存はすべて差し替え済み）。"""
    font = _touch(tmp_path / "fonts" / "NotoSansJP.ttf")
    appdata = tmp_path / "appdata"
    base = {"script_backend": "vertex", "tts_backend": "vertex", "gcp_project": "my-proj"}
    if ffmpeg_dir is not None:
        base["ffmpeg_dir"] = str(ffmpeg_dir)
    base.update(settings)
    return sc.SetupContext(
        settings=AppSettings.model_validate(base),
        data_root=tmp_path / "data",
        font_path=str(font),
        env={"APPDATA": str(appdata), "LOCALAPPDATA": str(tmp_path / "la")},
        which=lambda name: None,
        disk_usage=lambda p: Usage(100 * GB, 50 * GB, 50 * GB),
        total_memory=lambda: 16 * GB,
        available_memory=lambda: 64 * GB,  # 実機の空きメモリに左右されないようにする
        google_test=lambda backend: None,
        voicevox_alive=lambda: False,
        voicevox_test=lambda: 3,
        llm_load_test=lambda: "gemma.gguf",
        llama_available=lambda: True,
    )


def with_adc(ctx: sc.SetupContext) -> sc.SetupContext:
    _touch(Path(ctx.env["APPDATA"]) / "gcloud" / "application_default_credentials.json")
    return ctx


def by_id(results: list[dict]) -> dict[str, dict]:
    return {r["id"]: r for r in results}


# ---- 結果の形 ----
def test_result_shape(tmp_path, ffmpeg_dir):
    results = sc.run_checks(with_adc(make_ctx(tmp_path, ffmpeg_dir)))
    keys = {"id", "group", "label", "required", "status", "message", "detail", "links", "commands", "fix"}
    for r in results:
        assert keys <= set(r), r["id"]
        assert r["status"] in ("ok", "warn", "ng", "skip")
        assert r["group"] in ("required", "vertex", "aistudio", "local")
        for link in r["links"]:
            assert link["url"].startswith("https://")


def test_default_list_excludes_optional_load_test(tmp_path, ffmpeg_dir):
    ids = [r["id"] for r in sc.run_checks(with_adc(make_ctx(tmp_path, ffmpeg_dir)))]
    assert "local_model_load" not in ids
    assert ids == [i for i in sc.CHECK_IDS if i != "local_model_load"]


def test_vertex_all_ok(tmp_path, ffmpeg_dir):
    """Vertex AI だけを選び、すべてそろっていれば完了できる。"""
    results = by_id(sc.run_checks(with_adc(make_ctx(tmp_path, ffmpeg_dir))))
    for cid in ("ffmpeg", "font", "data_dir", "disk", "adc", "vertex"):
        assert results[cid]["status"] == "ok", (cid, results[cid])
    for cid in ("aistudio", "local_model", "memory", "voicevox"):
        assert results[cid]["status"] == "skip", cid
    assert sc.can_complete(list(results.values()))


# ---- 必須 ----
class TestRequired:
    def test_ffmpeg_ng_with_links(self, tmp_path):
        """ffmpeg が PATH に無ければ NG と入手先・winget のコマンドを出す。"""
        r = sc.check_ffmpeg(make_ctx(tmp_path))
        assert r["status"] == "ng"
        assert r["required"] is True
        assert any("gyan.dev" in link["url"] for link in r["links"])
        assert "winget install Gyan.FFmpeg" in r["commands"]

    def test_ffmpeg_without_ffprobe(self, tmp_path):
        d = tmp_path / "only"
        _touch(d / "ffmpeg.exe")
        r = sc.check_ffmpeg(make_ctx(tmp_path, d))
        assert r["status"] == "ng"
        assert "ffprobe" in r["message"] + r["detail"]

    def test_ffmpeg_ok_shows_version(self, tmp_path, ffmpeg_dir, monkeypatch):
        monkeypatch.setattr(sc, "tool_version", lambda exe: "ffmpeg version 7.1-test")
        r = sc.check_ffmpeg(make_ctx(tmp_path, ffmpeg_dir))
        assert r["status"] == "ok"
        assert "7.1-test" in r["message"] + r["detail"]

    def test_font_ng(self, tmp_path):
        ctx = make_ctx(tmp_path)
        ctx.font_path = str(tmp_path / "missing.ttf")
        r = sc.check_font(ctx)
        assert r["status"] == "ng"
        assert r["links"]

    def test_data_dir_not_writable(self, tmp_path):
        ctx = make_ctx(tmp_path)
        blocker = _touch(tmp_path / "file")
        ctx.data_root = blocker / "sub"  # ファイルの下にはフォルダーを作れない
        r = sc.check_data_dir(ctx)
        assert r["status"] == "ng"
        assert r["required"] is True

    def test_data_dir_ok_creates_folder(self, tmp_path):
        ctx = make_ctx(tmp_path)
        assert sc.check_data_dir(ctx)["status"] == "ok"
        assert ctx.data_root.is_dir()

    def test_disk_low_is_warn(self, tmp_path):
        ctx = make_ctx(tmp_path)
        ctx.disk_usage = lambda p: Usage(100 * GB, 99.5 * GB, int(0.5 * GB))
        r = sc.check_disk(ctx)
        assert r["status"] == "warn"
        assert r["required"] is False


# ---- Vertex AI ----
class TestVertex:
    def test_adc_missing(self, tmp_path):
        r = sc.check_adc(make_ctx(tmp_path))
        assert r["status"] == "ng"
        assert "gcloud auth application-default login" in r["commands"]

    def test_gcloud_missing_is_warn(self, tmp_path):
        r = sc.check_gcloud(make_ctx(tmp_path))
        assert r["status"] == "warn"
        assert r["required"] is False
        assert any("cloud.google.com/sdk" in link["url"] for link in r["links"])

    def test_gcloud_found_on_path(self, tmp_path):
        ctx = make_ctx(tmp_path)
        ctx.which = lambda name: "C:/gcloud/gcloud.cmd" if name.startswith("gcloud") else None
        assert sc.check_gcloud(ctx)["status"] == "ok"

    def test_adc_but_empty_project(self, tmp_path):
        """ADC はあるがプロジェクト ID が空 → 接続テストの前に NG。"""
        called = []
        ctx = with_adc(make_ctx(tmp_path, gcp_project=""))
        ctx.google_test = lambda backend: called.append(backend)
        assert sc.check_adc(ctx)["status"] == "ok"
        r = sc.check_vertex(ctx)
        assert r["status"] == "ng"
        assert "プロジェクト" in r["message"]
        assert called == []

    def test_offline(self, tmp_path):
        ctx = with_adc(make_ctx(tmp_path))

        def offline(backend):
            raise OSError("getaddrinfo failed")

        ctx.google_test = offline
        r = sc.check_vertex(ctx)
        assert r["status"] == "ng"
        assert not sc.can_complete([r])

    def test_api_disabled_shows_console_link(self, tmp_path):
        ctx = with_adc(make_ctx(tmp_path))

        def disabled(backend):
            raise RuntimeError("403 PERMISSION_DENIED: Vertex AI API has not been used in project my-proj")

        ctx.google_test = disabled
        r = sc.check_vertex(ctx)
        assert r["status"] == "ng"
        urls = [link["url"] for link in r["links"]]
        assert "https://console.cloud.google.com/apis/library/aiplatform.googleapis.com?project=my-proj" in urls


# ---- AI Studio ----
class TestAIStudio:
    def test_no_key(self, tmp_path):
        ctx = make_ctx(tmp_path, script_backend="aistudio", tts_backend="aistudio")
        r = sc.check_aistudio(ctx)
        assert r["status"] == "ng"
        assert any("aistudio.google.com" in link["url"] for link in r["links"])

    def test_key_never_in_results(self, tmp_path, ffmpeg_dir):
        """API キーはチェックの結果のどこにも出さない（失敗のメッセージにキーが入っていても）。"""
        ctx = make_ctx(
            tmp_path, ffmpeg_dir, script_backend="aistudio", tts_backend="aistudio", aistudio_api_key=SECRET
        )

        def fail(backend):
            raise RuntimeError(f"400 API key not valid: {SECRET}")

        ctx.google_test = fail
        results = sc.run_checks(ctx)
        assert SECRET not in json.dumps(results, ensure_ascii=False)
        assert by_id(results)["aistudio"]["status"] == "ng"

    def test_ok_has_free_tier_note(self, tmp_path):
        ctx = make_ctx(tmp_path, script_backend="aistudio", tts_backend="aistudio", aistudio_api_key=SECRET)
        r = sc.check_aistudio(ctx)
        assert r["status"] in ("ok", "warn")
        assert "学習" in r["message"] + r["detail"]


# ---- この PC の中 ----
class TestLocal:
    def test_vertex_skipped_when_local_only(self, tmp_path, ffmpeg_dir):
        ctx = make_ctx(tmp_path, ffmpeg_dir, script_backend="local", tts_backend="local")
        results = by_id(sc.run_checks(ctx))
        for cid in ("gcloud", "adc", "vertex", "aistudio"):
            assert results[cid]["status"] == "skip", cid

    def test_model_found(self, tmp_path, ffmpeg_dir):
        models = tmp_path / "models"
        _touch(models / "gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf")
        ctx = make_ctx(
            tmp_path, ffmpeg_dir, script_backend="local", tts_backend="local", local_model_dirs=[str(models)]
        )
        results = by_id(sc.run_checks(ctx))
        assert results["local_model"]["status"] == "ok"
        assert results["voicevox"]["status"] == "ok"
        assert "3" in results["voicevox"]["message"]
        assert sc.can_complete(list(results.values()))

    def test_model_missing(self, tmp_path):
        ctx = make_ctx(tmp_path, script_backend="local", local_model_dirs=[str(tmp_path / "empty")])
        r = sc.check_local_model(ctx)
        assert r["status"] == "ng"
        assert any("huggingface.co" in link["url"] for link in r["links"])

    def test_low_memory_warn(self, tmp_path):
        ctx = make_ctx(tmp_path, script_backend="local")
        ctx.total_memory = lambda: 4 * GB
        assert sc.check_memory(ctx)["status"] == "warn"
        ctx.total_memory = lambda: None
        assert sc.check_memory(ctx)["status"] in ("ok", "warn")

    def test_load_test_only_on_request_and_failure_is_warn(self, tmp_path):
        """読み込みテストは任意。失敗しても注意（warn）で、完了は止めない。"""
        ctx = make_ctx(tmp_path, script_backend="local")

        def broken():
            raise RuntimeError("GGUF が壊れています")

        ctx.llm_load_test = broken
        [r] = sc.run_checks(ctx, only="local_model_load")
        assert r["status"] == "warn"
        assert r["required"] is False

    def test_voicevox_running_engine_used(self, tmp_path):
        """すでに動いているエンジン（公式アプリの起動中）があれば起動テストはしない。"""
        called = []
        ctx = make_ctx(tmp_path, tts_backend="local")
        ctx.voicevox_alive = lambda: True
        ctx.voicevox_test = lambda: called.append(1) or 1
        r = sc.check_voicevox(ctx)
        assert r["status"] == "ok"
        assert called == []

    def test_voicevox_start_fails(self, tmp_path, monkeypatch):
        monkeypatch.setattr(sc, "resolve_exe", lambda exe, **k: exe)  # この PC の自動検出に左右されない
        ctx = make_ctx(tmp_path, tts_backend="local")

        def timeout():
            raise RuntimeError("VOICEVOX Nemo Engine が 120 秒以内に起動しませんでした。")

        ctx.voicevox_test = timeout
        r = sc.check_voicevox(ctx)
        assert r["status"] == "ng"
        assert "120" in r["message"] + r["detail"]
        assert r["links"]
        assert "展開" in r["fix"]  # run.exe が未設定なら、入手と展開を案内する

    def test_voicevox_start_fails_with_exe(self, tmp_path):
        exe = tmp_path / "run.exe"
        exe.write_bytes(b"")
        ctx = make_ctx(tmp_path, tts_backend="local")
        ctx.settings.voicevox_exe = str(exe)

        def fail():
            raise RuntimeError("VOICEVOX Nemo Engine がすぐに終了しました（終了コード 1）。")

        ctx.voicevox_test = fail
        r = sc.check_voicevox(ctx)
        assert r["status"] == "ng"
        assert "手動で起動" in r["fix"]


# ---- 一覧・完了判定 ----
def test_only_filters(tmp_path, ffmpeg_dir):
    results = sc.run_checks(make_ctx(tmp_path, ffmpeg_dir), only="ffmpeg")
    assert [r["id"] for r in results] == ["ffmpeg"]


def test_unknown_only(tmp_path):
    with pytest.raises(InputError):
        sc.run_checks(make_ctx(tmp_path), only="nope")


def test_can_complete_rules():
    def r(status, required=True):
        return {"id": "x", "status": status, "required": required}

    assert sc.can_complete([r("ok"), r("skip"), r("warn", False), r("ng", False)])
    assert not sc.can_complete([r("ok"), r("ng")])
    assert not sc.can_complete([r("warn")])


def test_unexpected_exception_becomes_ng(tmp_path, ffmpeg_dir):
    """チェックの中の予期しない例外は NG の結果にする（API を 500 にしない）。"""
    ctx = make_ctx(tmp_path, ffmpeg_dir)

    def boom(p):
        raise ZeroDivisionError("boom")

    ctx.disk_usage = boom
    results = by_id(sc.run_checks(ctx))
    assert results["disk"]["status"] == "ng"
