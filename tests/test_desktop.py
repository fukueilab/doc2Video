"""インストール版の入口（desktop）のテスト。pystray は使わない。"""

from __future__ import annotations

import json
import logging
import re
import socket
import sys
from pathlib import Path

import pytest

from doc2video import desktop


def test_is_doc2video():
    assert desktop.is_doc2video({"app": "doc2Video", "status": "ok"})
    assert not desktop.is_doc2video({"status": "ok"})
    assert not desktop.is_doc2video(None)


class TestProbeHealth:
    def test_json(self):
        seen = []

        def http_get(url, timeout):
            seen.append(url)
            return json.dumps({"app": "doc2Video"}).encode()

        assert desktop.probe_health(8003, http_get=http_get) == {"app": "doc2Video"}
        assert seen == ["http://127.0.0.1:8003/api/health"]

    def test_connection_error(self):
        def http_get(url, timeout):
            raise OSError("refused")

        assert desktop.probe_health(8000, http_get=http_get) is None

    def test_not_json(self):
        assert desktop.probe_health(8000, http_get=lambda u, t: b"<html>other app</html>") is None


def test_find_running_skips_other_apps():
    """他のアプリが 8000 を使っていても、8002 で動いている doc2Video を見つける。"""
    answers = {8000: {"status": "ok"}, 8001: None, 8002: {"app": "doc2Video"}}
    assert desktop.find_running(range(8000, 8005), probe=lambda p: answers.get(p)) == 8002
    assert desktop.find_running(range(8000, 8002), probe=lambda p: answers.get(p)) is None


def test_choose_port():
    assert desktop.choose_port(range(8000, 8011), is_free=lambda p: p >= 8003) == 8003
    assert desktop.choose_port(range(8000, 8011), is_free=lambda p: False) is None


def test_port_free_detects_used_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        port = s.getsockname()[1]
        assert desktop.port_free(port) is False


def test_decide_startup():
    assert desktop.decide_startup(8001, 8002) == ("open_existing", 8001)
    assert desktop.decide_startup(None, 8002) == ("start", 8002)
    assert desktop.decide_startup(None, None) == ("error", None)


def test_start_url():
    assert desktop.start_url(8000, setup_completed=False) == "http://127.0.0.1:8000/setup"
    assert desktop.start_url(8004, setup_completed=True) == "http://127.0.0.1:8004/"


class TestConfirmQuit:
    def test_not_busy_does_not_ask(self):
        asked = []
        assert desktop.confirm_quit(False, lambda m: asked.append(m) or False) is True
        assert asked == []

    @pytest.mark.parametrize("answer", [True, False])
    def test_busy_asks(self, answer):
        asked = []
        assert desktop.confirm_quit(True, lambda m: asked.append(m) or answer) is answer
        assert asked and "生成中" in asked[0]


class TestLogging:
    @pytest.fixture(autouse=True)
    def _cleanup(self):
        yield
        for name in ("", "doc2video", "uvicorn"):
            lg = logging.getLogger(name)
            for h in list(lg.handlers):
                if getattr(h, "_d2v_desktop", False):
                    lg.removeHandler(h)
                    h.close()

    def test_writes_log_file(self, tmp_path):
        path = desktop.setup_file_logging(tmp_path / "logs")
        # 起動日時の名前
        assert path.parent == tmp_path / "logs"
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}\.log", path.name)
        logging.getLogger("doc2video").warning("テストのログ")
        for h in logging.getLogger().handlers:
            h.flush()
        assert "テストのログ" in path.read_text(encoding="utf-8")

    def test_unwritable_returns_none(self, tmp_path):
        """ログフォルダーに書けなくても例外を出さず None を返す（起動は続ける）。"""
        blocker = tmp_path / "file"
        blocker.write_text("x")
        assert desktop.setup_file_logging(blocker / "logs") is None


def test_ensure_std_streams(monkeypatch):
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    desktop.ensure_std_streams()
    assert sys.stdout is not None and sys.stderr is not None
    print("落ちない")
    sys.stderr.write("落ちない\n")


def test_menu_labels():
    assert desktop.MENU_LABELS == ["開く", "セットアップウィザード", "データフォルダーを開く", "ログを開く", "終了"]


def test_desktop_does_not_import_pystray_at_module_level():
    src = Path(desktop.__file__).read_text(encoding="utf-8")
    assert "\nimport pystray" not in src


def test_find_running_does_not_probe_free_ports():
    """誰も待ち受けていないポートには問い合わせない（起動を待たせない）。"""
    probed = []

    def probe(p):
        probed.append(p)
        return {"app": "doc2Video"} if p == 8003 else None

    assert desktop.find_running(range(8000, 8005), probe=probe, is_free=lambda p: p in (8000, 8001)) == 8003
    assert probed == [8002, 8003]


def test_ports_from_env():
    """D2V_PORT で最初に試すポートを変えられる（8000〜8010 が使えない環境・確認用）。"""
    assert desktop.ports_from_env({}) == range(8000, 8011)
    assert desktop.ports_from_env({"D2V_PORT": "8100"}) == range(8100, 8111)
    assert desktop.ports_from_env({"D2V_PORT": "abc"}) == range(8000, 8011)
    assert desktop.ports_from_env({"D2V_PORT": "80"}) == range(8000, 8011)


class TestRestoreDllSearchPath:
    """インストール版では、起動するほかのプログラムに同梱の DLL の検索先を引き継がせない。"""

    class FakeKernel32:
        def __init__(self, ok=1):
            self.calls = []
            self.ok = ok

        def SetDllDirectoryW(self, value):  # noqa: N802 - Windows API の名前
            self.calls.append(value)
            return self.ok

    def test_frozen_resets_with_null(self):
        k32 = self.FakeKernel32()
        assert desktop.restore_dll_search_path(frozen=True, kernel32=k32) is True
        assert k32.calls == [None]

    def test_dev_does_nothing(self):
        k32 = self.FakeKernel32()
        assert desktop.restore_dll_search_path(frozen=False, kernel32=k32) is False
        assert k32.calls == []

    def test_failure_does_not_raise(self):
        class Broken:
            def SetDllDirectoryW(self, value):  # noqa: N802
                raise OSError("denied")

        assert desktop.restore_dll_search_path(frozen=True, kernel32=Broken()) is False

    def test_main_calls_it_before_anything_else(self):
        src = Path(desktop.__file__).read_text(encoding="utf-8")
        body = src[src.index("def main("):]
        assert body.index("restore_dll_search_path()") < body.index("find_running(")


# ---- 専用ウィンドウ（pywebview は偽物に差し替える）----
class FakeEvent:
    def __init__(self):
        self.handlers = []

    def __iadd__(self, fn):
        self.handlers.append(fn)
        return self

    def fire(self):
        return [fn() for fn in self.handlers]


class FakeWindow:
    def __init__(self, calls):
        self.calls = calls
        self.events = type("E", (), {"loaded": FakeEvent(), "closing": FakeEvent()})()
        self.width, self.height, self.x, self.y = 1000, 700, 20, 30

    def destroy(self):
        self.calls.append("destroy")

    def restore(self):
        self.calls.append("restore")

    def show(self):
        self.calls.append("show")

    def load_url(self, url):
        self.calls.append(("load_url", url))


class FakeWebview:
    def __init__(self, fail=None, on_start=None):
        self.calls = []
        self.settings = {"ALLOW_DOWNLOADS": False}
        self.window = None
        self.fail = fail
        self.on_start = on_start
        self.start_kwargs = None

    def create_window(self, title, url, **kw):
        self.calls.append(("create_window", title, url, kw))
        self.window = FakeWindow(self.calls)
        return self.window

    def start(self, **kw):
        self.calls.append("start")
        self.start_kwargs = kw
        if self.on_start:
            self.on_start(self.window)
        if self.fail:
            raise self.fail


class FakeJobs:
    def __init__(self, busy=False):
        self._busy = busy

    def busy(self):
        return self._busy


def make_app(tmp_path, busy=False):
    d = desktop.DesktopApp(8000, None)
    state = type("S", (), {"jobs": FakeJobs(busy), "desktop_show": None})()
    d.app = type("A", (), {"state": state})()
    d.data_dir = lambda: tmp_path  # type: ignore[method-assign]
    return d


class TestRunWindow:
    def test_order_splash_closes_on_loaded_and_server_stays(self, tmp_path, monkeypatch):
        splash = []
        monkeypatch.setattr(desktop, "splash_close", lambda module=None: splash.append("closed"))
        d = make_app(tmp_path)

        def on_start(window):
            assert splash == []  # 読み込み前はスプラッシュを閉じない
            assert d.app.state.desktop_show is not None  # 2つ目の起動から前面に出せる
            window.events.loaded.fire()
            window.events.loaded.fire()  # 2回目は無視

        wv = FakeWebview(on_start=on_start)
        d.run_window("http://127.0.0.1:8000/", wv)
        assert [c if isinstance(c, str) else c[0] for c in wv.calls] == ["create_window", "start"]
        assert wv.calls[0][1:3] == ("doc2Video", "http://127.0.0.1:8000/")
        assert wv.settings["ALLOW_DOWNLOADS"] is True
        assert wv.start_kwargs["gui"] == "edgechromium"
        assert wv.start_kwargs["private_mode"] is False
        assert splash == ["closed"]
        assert d.app.state.desktop_show is None

    def test_prepare_no_runtime_raises(self, tmp_path):
        with pytest.raises(desktop.WindowUnavailable):
            make_app(tmp_path).prepare_window(FakeWebview(), runtime=lambda: None)

    def test_prepare_webview_not_importable_raises(self, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "webview", None)
        with pytest.raises(desktop.WindowUnavailable):
            make_app(tmp_path).prepare_window(None, runtime=lambda: "1.0")

    def test_prepare_returns_module(self, tmp_path):
        wv = FakeWebview()
        assert make_app(tmp_path).prepare_window(wv, runtime=lambda: "1.0") is wv

    def test_splash_safety_timer_does_not_count_as_loaded(self, tmp_path, monkeypatch):
        closed = []
        monkeypatch.setattr(desktop, "splash_close", lambda module=None: closed.append(1))
        d = make_app(tmp_path)
        d._close_splash()
        d._close_splash()
        assert closed == [1] and d.loaded is False

    def test_start_failure_after_splash_timer_still_falls_back(self, tmp_path):
        d = make_app(tmp_path)
        wv = FakeWebview(fail=RuntimeError("slow"), on_start=lambda w: d._close_splash())
        with pytest.raises(desktop.WindowUnavailable):
            d.run_window("u", wv)

    def test_start_failure_before_load_falls_back(self, tmp_path):
        d = make_app(tmp_path)
        with pytest.raises(desktop.WindowUnavailable, match="boom"):
            d.run_window("u", FakeWebview(fail=RuntimeError("boom")))
        assert d.window is None

    def test_failure_after_load_does_not_fall_back(self, tmp_path):
        d = make_app(tmp_path)
        wv = FakeWebview(fail=RuntimeError("late"), on_start=lambda w: w.events.loaded.fire())
        d.run_window("u", wv)  # 例外にならない

    def test_restores_saved_geometry(self, tmp_path, monkeypatch):
        monkeypatch.setattr(desktop.winapi, "virtual_screen", lambda: (0, 0, 3840, 2160))  # 実機の画面の大きさに左右されない
        desktop.save_geometry(tmp_path / desktop.WINDOW_FILE, desktop.WindowGeometry(1100, 800, 50, 60))
        wv = FakeWebview()
        make_app(tmp_path).run_window("u", wv)
        kw = wv.calls[0][3]
        assert (kw["width"], kw["height"], kw["x"], kw["y"]) == (1100, 800, 50, 60)


class TestClosing:
    def test_close_when_idle_saves_geometry(self, tmp_path):
        d = make_app(tmp_path)
        d.window = FakeWindow([])
        assert d._on_closing() is True
        assert d.quitting is True
        data = json.loads((tmp_path / desktop.WINDOW_FILE).read_text(encoding="utf-8"))
        assert data == {"width": 1000, "height": 700, "x": 20, "y": 30}
        assert d._on_closing() is True  # 終了処理中は二重に確認しない

    @pytest.mark.parametrize("answer", [True, False])
    def test_busy_asks(self, tmp_path, monkeypatch, answer):
        asked = []
        monkeypatch.setattr(desktop, "ask_yes_no", lambda m: asked.append(m) or answer)
        d = make_app(tmp_path, busy=True)
        d.window = FakeWindow([])
        assert d._on_closing() is answer
        assert asked == [desktop.QUIT_WHILE_BUSY]
        assert d.quitting is answer


class TestRequestQuit:
    def test_tray_quit_destroys_window(self, tmp_path):
        d = make_app(tmp_path)
        d.window = FakeWindow(calls := [])
        d.request_quit()
        assert "destroy" in calls and d.quitting

    def test_tray_quit_declined_while_busy(self, tmp_path, monkeypatch):
        monkeypatch.setattr(desktop, "ask_yes_no", lambda m: False)
        d = make_app(tmp_path, busy=True)
        d.window = FakeWindow(calls := [])
        d.request_quit()
        assert calls == [] and not d.quitting

    def test_without_window_shuts_down_server_and_tray(self, tmp_path):
        d = make_app(tmp_path)
        stopped = []
        d.server = type("S", (), {"should_exit": False})()
        d.icon = type("I", (), {"stop": lambda self: stopped.append(1)})()
        d.request_quit()
        assert d.server.should_exit is True and stopped == [1]


class TestShowWindow:
    def test_no_window(self, tmp_path):
        assert make_app(tmp_path).show_window() is False

    def test_expected_but_not_yet_shown_counts_as_shown(self, tmp_path):
        d = make_app(tmp_path)
        d.expect_window()
        assert d.app.state.desktop_show() is True  # 二重起動の側にブラウザを開かせない

    def test_restores_and_shows(self, tmp_path, monkeypatch):
        monkeypatch.setattr(desktop.winapi, "bring_window_to_front", lambda h: True)
        d = make_app(tmp_path)
        d.window = FakeWindow(calls := [])
        assert d.show_window() is True
        assert calls == ["restore", "show"]

    def test_open_page_setup_loads_in_window(self, tmp_path, monkeypatch):
        monkeypatch.setattr(desktop.winapi, "bring_window_to_front", lambda h: True)
        d = make_app(tmp_path)
        d.window = FakeWindow(calls := [])
        d.open_page("/setup")
        assert ("load_url", "http://127.0.0.1:8000/setup") in calls

    def test_open_page_without_window_uses_browser(self, tmp_path, monkeypatch):
        opened = []
        monkeypatch.setattr(desktop.webbrowser, "open", opened.append)
        make_app(tmp_path).open_page("/")
        assert opened == ["http://127.0.0.1:8000/"]


class TestShowExisting:
    URL = "http://127.0.0.1:8001/"

    def test_shown_does_not_open_browser(self):
        opened, seen = [], []

        def post(url, timeout):
            seen.append(url)
            return b'{"shown": true}'

        assert desktop.show_existing(self.URL, post=post, open_browser=opened.append) is True
        assert seen == ["http://127.0.0.1:8001/api/_desktop/show"] and opened == []

    @pytest.mark.parametrize("body", [b'{"shown": false}', b"not json", b"[]"])
    def test_not_shown_opens_browser(self, body):
        opened = []
        assert desktop.show_existing(self.URL, post=lambda u, t: body, open_browser=opened.append) is False
        assert opened == [self.URL]

    def test_connection_error_opens_browser(self):
        def post(url, timeout):
            raise OSError("refused")

        opened = []
        assert desktop.show_existing(self.URL, post=post, open_browser=opened.append) is False
        assert opened == [self.URL]


class TestGeometry:
    SCREEN = (0, 0, 1920, 1080)

    def test_roundtrip(self, tmp_path):
        p = tmp_path / "sub" / "w.json"
        assert desktop.save_geometry(p, desktop.WindowGeometry(1200, 800, 10, 20))
        assert desktop.load_geometry(p, self.SCREEN) == desktop.WindowGeometry(1200, 800, 10, 20)

    def test_missing_or_broken_is_default(self, tmp_path):
        assert desktop.load_geometry(tmp_path / "none.json") == desktop.WindowGeometry()
        (tmp_path / "w.json").write_text("{broken", encoding="utf-8")
        assert desktop.load_geometry(tmp_path / "w.json") == desktop.WindowGeometry()
        (tmp_path / "w.json").write_text('{"width": "a", "height": 1}', encoding="utf-8")
        assert desktop.load_geometry(tmp_path / "w.json") == desktop.WindowGeometry()

    def test_extreme_size_is_default(self, tmp_path):
        p = tmp_path / "w.json"
        for w, h in ((100, 100), (5000, 3000)):
            p.write_text(json.dumps({"width": w, "height": h, "x": 0, "y": 0}), encoding="utf-8")
            assert desktop.load_geometry(p, self.SCREEN) == desktop.WindowGeometry()

    def test_offscreen_position_dropped_size_kept(self, tmp_path):
        p = tmp_path / "w.json"
        p.write_text(json.dumps({"width": 1200, "height": 800, "x": 4000, "y": 100}), encoding="utf-8")
        assert desktop.load_geometry(p, self.SCREEN) == desktop.WindowGeometry(1200, 800, None, None)

    def test_save_failure_returns_false(self, tmp_path):
        (tmp_path / "file").write_text("x", encoding="utf-8")
        assert desktop.save_geometry(tmp_path / "file" / "w.json", desktop.WindowGeometry()) is False


class TestMain:
    """main() の分岐。サーバー・トレイ・ブラウザは差し替える。"""

    @pytest.fixture
    def env(self, monkeypatch, tmp_path):
        log = []
        monkeypatch.setattr(desktop, "ensure_std_streams", lambda: None)
        monkeypatch.setattr(desktop, "restore_dll_search_path", lambda: False)
        monkeypatch.setattr(desktop, "setup_file_logging", lambda d: None)
        monkeypatch.setattr(desktop.winapi, "acquire_mutex", lambda n: (None, True))
        monkeypatch.setattr(desktop, "find_running", lambda *a, **k: None)
        monkeypatch.setattr(desktop, "choose_port", lambda *a, **k: 8000)
        monkeypatch.setattr(desktop, "splash_close", lambda module=None: log.append("splash_close"))
        monkeypatch.setattr(desktop, "splash_update", lambda t, module=None: True)
        monkeypatch.setattr(desktop, "show_info", lambda m: log.append(("info", m)))
        monkeypatch.setattr(desktop.webbrowser, "open", lambda u: log.append(("browser", u)))
        monkeypatch.setattr(desktop.DesktopApp, "start_server", lambda self: log.append("server"))
        monkeypatch.setattr(desktop.DesktopApp, "setup_completed", lambda self: True)
        monkeypatch.setattr(desktop.DesktopApp, "prepare_window", lambda self, *a, **k: object())
        monkeypatch.setattr(desktop.DesktopApp, "expect_window", lambda self: log.append("expect"))
        monkeypatch.setattr(desktop.DesktopApp, "run_tray", lambda self, detached=False: log.append(("tray", detached)))
        monkeypatch.setattr(desktop.DesktopApp, "shutdown", lambda self, icon=None: log.append("shutdown"))
        return log

    def test_window_mode_order(self, env, monkeypatch):
        monkeypatch.setattr(
            desktop.DesktopApp, "run_window", lambda self, url, *a, **k: env.append(("window", url))
        )
        assert desktop.main([]) == 0
        assert env == ["server", "expect", ("tray", True), ("window", "http://127.0.0.1:8000/"), "shutdown"]

    def test_browser_flag_skips_window(self, env, monkeypatch):
        def boom(*a, **k):
            raise AssertionError("ウィンドウを開いてはいけない")

        monkeypatch.setattr(desktop.DesktopApp, "run_window", boom)
        assert desktop.main(["--browser"]) == 0
        assert env == ["server", ("browser", "http://127.0.0.1:8000/"), "splash_close", ("tray", False)]

    def test_runtime_missing_goes_straight_to_browser_without_tray_first(self, env, monkeypatch):
        def unavailable(self, *a, **k):
            raise desktop.WindowUnavailable("no runtime")

        monkeypatch.setattr(desktop.DesktopApp, "prepare_window", unavailable)
        assert desktop.main([]) == 0
        kinds = [e if isinstance(e, str) else e[0] for e in env]
        assert kinds == ["server", "info", "browser", "splash_close", "tray"]
        assert "no runtime" in env[1][1]
        assert env[-1] == ("tray", False)

    def test_start_failure_reuses_running_tray(self, env, monkeypatch):
        """ウィンドウの起動に失敗しても、トレイのアイコンを重ねて作らない（終了までそのトレイを使う）。"""

        def fail(self, url, *a, **k):
            self.icon = object()
            self.done.set()  # 待たずに戻れるようにする
            raise desktop.WindowUnavailable("late")

        monkeypatch.setattr(desktop.DesktopApp, "run_window", fail)
        assert desktop.main([]) == 0
        trays = [e for e in env if isinstance(e, tuple) and e[0] == "tray"]
        assert trays == [("tray", True)]
        assert any(isinstance(e, tuple) and e[0] == "browser" for e in env)

    def test_tray_failure_is_not_fatal(self, env, monkeypatch):
        def broken(self, detached=False):
            raise RuntimeError("no pystray")

        monkeypatch.setattr(desktop.DesktopApp, "run_tray", broken)
        monkeypatch.setattr(desktop.DesktopApp, "run_window", lambda self, url, *a, **k: env.append("window"))
        assert desktop.main([]) == 0
        assert "window" in env

    def test_second_instance_shows_existing_window(self, env, monkeypatch):
        monkeypatch.setattr(desktop.winapi, "acquire_mutex", lambda n: (None, False))
        shown = []
        monkeypatch.setattr(desktop, "find_running", lambda *a, **k: 8003)
        monkeypatch.setattr(desktop, "show_existing", lambda url, **k: shown.append(url))
        assert desktop.main([]) == 0
        assert shown == ["http://127.0.0.1:8003/"] and "server" not in env


def test_desktop_does_not_import_webview_at_module_level():
    src = Path(desktop.__file__).read_text(encoding="utf-8")
    assert not re.search(r"^(import|from) webview", src, re.M)


class TestWebview2Version:
    def test_found_in_second_key(self):
        from doc2video import winapi

        seen = []

        def reader(root, key):
            seen.append(root)
            return "120.0.1" if root == "HKCU" else None

        assert winapi.webview2_version(reader) == "120.0.1"
        assert seen == ["HKLM", "HKLM", "HKCU"]

    def test_zero_or_missing_is_none(self):
        from doc2video import winapi

        assert winapi.webview2_version(lambda r, k: "0.0.0.0") is None
        assert winapi.webview2_version(lambda r, k: None) is None
