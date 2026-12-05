"""インストール版の入口。サーバーを裏で動かし、専用ウィンドウ（pywebview の WebView2）に画面を出す。

- 起動直後にスプラッシュ画面（PyInstaller の Splash）を出し、ウィンドウの画面が読み込まれた時点で閉じる
- 「×」でアプリを終了する（生成中は確認する）。タスクトレイは補助（開く・終了など）
- 名前付きミューテックスで二重起動を防ぐ。2つ目は、先に起動した側の準備ができるのを待って、
  その側のウィンドウを前面に出して終わる（ウィンドウが無い動作のときはブラウザで開く）
- WebView2 が無い・ウィンドウを開けないときは、理由を知らせて既定のブラウザで開く（トレイは残る）。
  `--browser` を付けると最初からブラウザで開く（開発用）
- 127.0.0.1 の 8000 番から 8010 番のうち空いているポートで待ち受ける
- ログは `%LOCALAPPDATA%\\doc2Video\\logs\\<起動日時>.log`（開発時は data/logs）に出す（logfile.py）
- 初回（セットアップ未完了）は /setup、それ以降は / を開く
- ウィンドウの大きさ・位置は `<データ>/window.json` に覚える

開発時も `python -m doc2video.desktop` で試せる（`pip install -e .[desktop]` で pystray・pywebview が入る）。
"""

from __future__ import annotations

import json
import logging
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from doc2video import paths, winapi
from doc2video.logfile import setup_file_logging

logger = logging.getLogger("doc2video.desktop")

HOST = "127.0.0.1"
PORTS = range(8000, 8011)
APP_TITLE = "doc2Video"
MENU_LABELS = ["開く", "セットアップウィザード", "データフォルダーを開く", "ログを開く", "終了"]
QUIT_WHILE_BUSY = (
    "動画の生成中です。終了すると、生成中のプロジェクトは次回の起動時に「失敗」になります。\n"
    "doc2Video を終了しますか？"
)
STARTUP_TIMEOUT_SEC = 60
# 同じユーザーのセッションの中で1つだけ動かすためのミューテックスの名前
MUTEX_NAME = "Local\\doc2Video.SingleInstance"
WAIT_EXISTING_SEC = 60
SPLASH_MAX_SEC = 20
# 先の側のウィンドウがまだ出ていないとき、pywebview が表示を最大 20 秒待つので、それより長く待つ
SHOW_TIMEOUT_SEC = 30.0
WINDOW_FILE = "window.json"
DEFAULT_SIZE = (1280, 860)
MIN_SIZE = (900, 600)
WINDOW_FALLBACK = (
    "専用のウィンドウを開けなかったため、既定のブラウザで開きます。\n"
    "（専用のウィンドウには Microsoft Edge WebView2 ランタイムが必要です。{reason}）"
)
STARTING_SLOW = (
    "doc2Video の起動に時間がかかっています。しばらく待ってから、もう一度アイコンを押してください。"
)


# ---- スプラッシュ画面（インストール版のみ。開発時は pyi_splash が無いので何もしない）----
def _splash_module(module: Any = None) -> Any:
    if module is not None:
        return module
    try:
        import pyi_splash  # type: ignore[import-not-found]  # noqa: PLC0415 - PyInstaller の Splash があるときだけ
    except ImportError:
        return None
    return pyi_splash


def splash_update(text: str, module: Any = None) -> bool:
    """スプラッシュ画面の文言を変える。出していなければ False。"""
    mod = _splash_module(module)
    if mod is None:
        return False
    try:
        mod.update_text(text)
        return True
    except Exception:  # noqa: BLE001 - 閉じた後などは無視する
        return False


def splash_close(module: Any = None) -> bool:
    """スプラッシュ画面を閉じる。出していなければ False。"""
    mod = _splash_module(module)
    if mod is None:
        return False
    try:
        mod.close()
        return True
    except Exception:  # noqa: BLE001
        return False


# ---- 2つ目に起動されたとき ----
def wait_for_existing(
    find: Callable[[], int | None],
    timeout: float = WAIT_EXISTING_SEC,
    *,
    sleep: Callable[[float], Any] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    interval: float = 0.5,
) -> int | None:
    """先に起動した doc2Video の準備ができる（/api/health が応答する）まで待つ。ポート、時間切れなら None。"""
    deadline = clock() + timeout
    while True:
        port = find()
        if port is not None:
            return port
        if clock() >= deadline:
            return None
        sleep(interval)


def run_secondary(
    find: Callable[[], int | None],
    open_browser: Callable[[str], Any],
    notify: Callable[[str], Any],
    *,
    timeout: float = WAIT_EXISTING_SEC,
    sleep: Callable[[float], Any] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """すでに起動中（または起動の途中）の doc2Video がある場合の処理。新しいサーバーは立てない。"""
    port = wait_for_existing(find, timeout, sleep=sleep, clock=clock)
    if port is None:
        notify(STARTING_SLOW)
        return 1
    logger.info("doc2Video はすでに動いています（ポート %d）。画面を開きます", port)
    open_browser(f"http://{HOST}:{port}/")
    return 0


def _http_post_json(url: str, timeout: float) -> bytes:
    req = urllib.request.Request(  # noqa: S310 - 127.0.0.1 のみ
        url, data=b"{}", method="POST", headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as res:  # noqa: S310
        return res.read()


def show_existing(
    url: str,
    *,
    post: Callable[[str, float], bytes] | None = None,
    open_browser: Callable[[str], Any] = webbrowser.open,
) -> bool:
    """先に起動した doc2Video のウィンドウを前面に出す。出せたら True。

    先の側がウィンドウを持たない（ブラウザ動作）・つながらないときは、ブラウザで url を開く。
    """
    try:
        body = json.loads((post or _http_post_json)(url.rstrip("/") + "/api/_desktop/show", SHOW_TIMEOUT_SEC))
        shown = isinstance(body, dict) and body.get("shown") is True
    except (OSError, ValueError):
        shown = False
    if not shown:
        open_browser(url)
    return shown


# ---- ウィンドウの大きさ・位置 ----
@dataclass
class WindowGeometry:
    width: int = DEFAULT_SIZE[0]
    height: int = DEFAULT_SIZE[1]
    x: int | None = None
    y: int | None = None


def load_geometry(path: Path, bounds: tuple[int, int, int, int] | None = None) -> WindowGeometry:
    """前回のウィンドウの大きさ・位置。読めない・おかしいときは既定値（位置は pywebview 任せ）。

    bounds は全画面の範囲（左・上・右・下）。位置が画面の外なら位置だけ捨てる。
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        width, height = int(data["width"]), int(data["height"])
    except (OSError, ValueError, KeyError, TypeError):
        return WindowGeometry()
    max_w = (bounds[2] - bounds[0]) if bounds else 10000
    max_h = (bounds[3] - bounds[1]) if bounds else 10000
    if not (MIN_SIZE[0] <= width <= max_w and MIN_SIZE[1] <= height <= max_h):
        return WindowGeometry()
    geo = WindowGeometry(width, height)
    try:
        x, y = int(data["x"]), int(data["y"])
    except (KeyError, ValueError, TypeError):
        return geo
    if bounds is None or (bounds[0] - width + 100 <= x <= bounds[2] - 100 and bounds[1] <= y <= bounds[3] - 100):
        geo.x, geo.y = x, y
    return geo


def save_geometry(path: Path, geo: WindowGeometry) -> bool:
    """ウィンドウの大きさ・位置を保存する。書けなければ False（終了は止めない）。"""
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(
            json.dumps({"width": geo.width, "height": geo.height, "x": geo.x, "y": geo.y}), encoding="utf-8"
        )
        return True
    except OSError:
        logger.warning("ウィンドウの大きさを保存できませんでした", exc_info=True)
        return False


class WindowUnavailable(Exception):
    """専用ウィンドウを開けない（WebView2 が無い・pywebview が使えない）。ブラウザで開く合図。"""


# ---- 起動の判定 ----
def is_doc2video(health: dict | None) -> bool:
    return isinstance(health, dict) and health.get("app") == "doc2Video"


def _http_get(url: str, timeout: float) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as res:  # noqa: S310 - 127.0.0.1 のみ
        return res.read()


def probe_health(port: int, *, http_get: Callable[[str, float], bytes] | None = None) -> dict | None:
    """`/api/health` の JSON。つながらない・JSON でなければ None。"""
    try:
        data = (http_get or _http_get)(f"http://{HOST}:{port}/api/health", 1.5)
        body = json.loads(data)
    except (OSError, ValueError):
        return None
    return body if isinstance(body, dict) else None


def find_running(
    ports: Iterable[int] = PORTS,
    probe: Callable[[int], dict | None] = probe_health,
    is_free: Callable[[int], bool] | None = None,
) -> int | None:
    """doc2Video が動いているポート（なければ None）。他のアプリが使っているポートは飛ばす。"""
    for port in ports:
        if is_free is not None and is_free(port):
            continue  # 誰も待ち受けていないポートは問い合わせない（起動を待たせない）
        if is_doc2video(probe(port)):
            return port
    return None


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((HOST, port))
        except OSError:
            return False
    return True


def ports_from_env(env: Mapping[str, str]) -> range:
    """使うポートの範囲。環境変数 D2V_PORT（最初に試すポート）があれば、そこから 11 個。なければ 8000〜8010。"""
    value = (env.get("D2V_PORT") or "").strip()
    if value.isdigit() and 1024 <= int(value) <= 65525:
        return range(int(value), int(value) + len(PORTS))
    if value:
        logger.warning("D2V_PORT の値が正しくないため 8000 番から使います: %s", value)
    return PORTS


def choose_port(ports: Iterable[int] = PORTS, is_free: Callable[[int], bool] = port_free) -> int | None:
    return next((p for p in ports if is_free(p)), None)


def decide_startup(running: int | None, free: int | None) -> tuple[str, int | None]:
    if running is not None:
        return "open_existing", running
    if free is not None:
        return "start", free
    return "error", None


def start_url(port: int, setup_completed: bool) -> str:
    return f"http://{HOST}:{port}/" if setup_completed else f"http://{HOST}:{port}/setup"


def confirm_quit(busy: bool, ask: Callable[[str], bool]) -> bool:
    """生成中なら確認する。終了してよければ True。"""
    return True if not busy else bool(ask(QUIT_WHILE_BUSY))


# ---- ログ ----
def ensure_std_streams() -> None:
    """コンソールのないインストール版では sys.stdout / sys.stderr が None になるため、捨て先を入れる。"""
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))  # noqa: SIM115 - 終了まで開いたまま


def restore_dll_search_path(frozen: bool | None = None, kernel32: Any = None) -> bool:
    """DLL の検索先を Windows の標準に戻す。戻したら True。

    PyInstaller のブートローダーは `SetDllDirectoryW(_internal)` で同梱の DLL を優先させるが、この設定は
    doc2Video が起動するほかのプログラム（ブラウザ・ffmpeg・VOICEVOX Nemo Engine）に引き継がれる。そのままだと、
    たとえば既定のブラウザ（Chrome）が同梱の古い VC++ ランタイムを読み込み、doc2Video を終了した後もインストール先の
    ファイルをつかんだままになって、更新やアンインストールが失敗する。PyInstaller の説明どおり NULL で呼んで元に戻す
    （Python の拡張モジュールは自分のフォルダーと os.add_dll_directory から DLL を探すので影響しない）。
    """
    frozen = paths.is_frozen() if frozen is None else frozen
    if not frozen or (sys.platform != "win32" and kernel32 is None):
        return False
    try:
        import ctypes

        k32 = kernel32 or ctypes.windll.kernel32
        return bool(k32.SetDllDirectoryW(None))
    except Exception:  # noqa: BLE001 - 戻せなくても起動は続ける
        logger.warning("DLL の検索先を元に戻せませんでした", exc_info=True)
        return False



# ---- Windows のダイアログ ----
def show_error(message: str) -> None:
    logger.error(message)
    splash_close()  # ダイアログがスプラッシュ画面の後ろに隠れないようにする
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, message, APP_TITLE, 0x10)  # MB_ICONERROR
    except Exception:  # noqa: BLE001 - Windows 以外・ダイアログを出せない環境
        pass


def ask_yes_no(message: str) -> bool:
    try:
        import ctypes

        # MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2 | MB_TOPMOST。IDYES = 6
        return ctypes.windll.user32.MessageBoxW(None, message, APP_TITLE, 0x4 | 0x30 | 0x100 | 0x40000) == 6
    except Exception:  # noqa: BLE001
        return True


def _open_path(path: Path) -> None:
    try:
        os.startfile(str(path))  # type: ignore[attr-defined]  # noqa: S606 - Windows のみ
    except (OSError, AttributeError):
        logger.warning("開けませんでした: %s", path)


def _icon_image() -> Any:
    from PIL import Image

    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    for candidate in (base / "assets" / "doc2video.png", base / "assets" / "doc2video.ico"):
        if candidate.is_file():
            return Image.open(candidate)
    return Image.new("RGB", (64, 64), (59, 130, 246))


# ---- 本体 ----
class DesktopApp:
    def __init__(self, port: int, log_path: Path | None) -> None:
        self.port = port
        self.log_path = log_path
        self.server: Any = None
        self.thread: threading.Thread | None = None
        self.app: Any = None
        self.icon: Any = None
        self.window: Any = None
        self.quitting = False
        self.loaded = False  # 画面を読み込んだ
        self.splash_closed = False
        self.expecting_window = False  # ウィンドウを開く予定（まだ出ていなくても、二重起動の側はブラウザを開かない）
        self.done = threading.Event()  # shutdown が終わった

    def start_server(self) -> None:
        import uvicorn

        from doc2video.app import app

        self.app = app
        # log_config=None: uvicorn にコンソール向けのログ設定をさせず、ルートのファイルのログに流す
        # timeout_graceful_shutdown: 終了時に長い処理（VOICEVOX Nemo の起動テストなど）を待ち続けず、
        # lifespan の終了処理（アプリが起動した VOICEVOX Nemo Engine を止める）まで必ず進めるようにする
        config = uvicorn.Config(
            app, host=HOST, port=self.port, log_config=None, access_log=False, timeout_graceful_shutdown=10
        )
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, name="uvicorn", daemon=True)
        self.thread.start()
        deadline = time.monotonic() + STARTUP_TIMEOUT_SEC
        while not self.server.started:
            if not self.thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("サーバーを起動できませんでした。ログを確認してください。")
            time.sleep(0.1)
        logger.info("doc2Video を起動しました: http://%s:%d/", HOST, self.port)

    def setup_completed(self) -> bool:
        try:
            return bool(self.app.state.settings_store.load().setup_completed)
        except Exception:  # noqa: BLE001
            return False

    def busy(self) -> bool:
        return bool(self.app is not None and self.app.state.jobs.busy())

    def open_page(self, path: str = "/") -> None:
        """画面を開く。ウィンドウがあればその中で開いて前面に出し、なければブラウザで開く。"""
        url = f"http://{HOST}:{self.port}{path}"
        if self.window is None:
            webbrowser.open(url)
            return
        try:
            if path != "/":
                self.window.load_url(url)
        except Exception:  # noqa: BLE001
            logger.warning("ウィンドウで画面を開けませんでした", exc_info=True)
        self.show_window()

    def show_window(self) -> bool:
        """ウィンドウを前面に出す（最小化なら戻す）。ウィンドウが無ければ False。"""
        window = self.window
        if window is None:
            return self.expecting_window  # 開く準備中。出来上がれば前面に出るので、ブラウザは開かせない
        try:
            window.restore()
            window.show()
        except Exception:  # noqa: BLE001
            logger.warning("ウィンドウを表示できませんでした", exc_info=True)
        try:
            winapi.bring_window_to_front(int(window.native.Handle.ToInt64()))
        except Exception:  # noqa: BLE001 - 前面にできなくても表示はできている
            logger.debug("ウィンドウのハンドルを取れませんでした", exc_info=True)
        return True

    def _geometry_path(self) -> Path:
        return self.data_dir() / WINDOW_FILE

    def _save_geometry(self) -> None:
        w = self.window
        try:
            geo = WindowGeometry(int(w.width), int(w.height), int(w.x), int(w.y))
        except Exception:  # noqa: BLE001
            return
        if geo.width >= MIN_SIZE[0] and geo.height >= MIN_SIZE[1]:  # 最小化中の極端な値は覚えない
            save_geometry(self._geometry_path(), geo)

    def _on_loaded(self) -> None:
        self.loaded = True
        self._close_splash()

    def _close_splash(self) -> None:
        if not self.splash_closed:
            self.splash_closed = True
            splash_close()

    def _on_closing(self) -> bool:
        """「×」が押されたとき。False を返すと閉じない。"""
        if self.quitting:
            return True
        if not confirm_quit(self.busy(), ask_yes_no):
            return False
        self.quitting = True
        self._save_geometry()
        return True

    def prepare_window(self, webview_module: Any = None, runtime: Callable[[], str | None] | None = None) -> Any:
        """専用ウィンドウを開けるか確かめ、pywebview のモジュールを返す。開けなければ WindowUnavailable。

        サーバーやトレイを起動する前に呼ぶ（開けないと分かってから、ブラウザ用の動作に切り替えるため）。
        """
        if (runtime or winapi.webview2_version)() is None:
            raise WindowUnavailable("WebView2 ランタイムが見つかりません。")
        try:
            return webview_module or __import__("webview")
        except ImportError as exc:
            raise WindowUnavailable(f"pywebview を読み込めません（{exc}）。") from exc

    def expect_window(self) -> None:
        """これからウィンドウを開く。二重起動の側が、ウィンドウの表示前でも前面化を頼めるようにする。"""
        self.expecting_window = True
        self.app.state.desktop_show = self.show_window

    def run_window(self, url: str, wv: Any) -> None:
        """専用ウィンドウを開き、閉じられるまで待つ（メインスレッドで呼ぶ）。

        ウィンドウが出る前に失敗したときは WindowUnavailable。表示された後の例外は、そのまま終了扱いにする。
        """
        geo = load_geometry(self._geometry_path(), winapi.virtual_screen())
        try:
            wv.settings["ALLOW_DOWNLOADS"] = True  # 動画・ZIP の保存ダイアログ
            self.window = wv.create_window(
                APP_TITLE, url, width=geo.width, height=geo.height, x=geo.x, y=geo.y, min_size=MIN_SIZE
            )
            self.window.events.loaded += self._on_loaded
            self.window.events.closing += self._on_closing
            self.app.state.desktop_show = self.show_window
            # 画面が読み込まれない場合でも、スプラッシュが出たままにならないようにする
            safety = threading.Timer(SPLASH_MAX_SEC, self._close_splash)
            safety.daemon = True
            safety.start()
            storage = self.data_dir() / "webview"  # 画面の設定（localStorage）を覚えさせる
            wv.start(gui="edgechromium", private_mode=False, storage_path=str(storage))
        except Exception as exc:  # noqa: BLE001
            if not self.loaded:
                self.window = None
                raise WindowUnavailable(str(exc) or exc.__class__.__name__) from exc
            logger.exception("ウィンドウの実行中にエラーが起きました")
        finally:
            self.expecting_window = False
            if self.app is not None:
                self.app.state.desktop_show = None

    def data_dir(self) -> Path:
        try:
            return Path(self.app.state.settings_store.root).resolve()
        except Exception:  # noqa: BLE001
            return paths.app_data_dir().resolve()

    def request_quit(self, icon: Any = None, _item: Any = None) -> None:
        """トレイの「終了」。「×」と同じく、生成中は確認する。"""
        if self.quitting:
            return
        if not confirm_quit(self.busy(), ask_yes_no):
            return
        self.quitting = True
        if self.window is not None:
            self._save_geometry()
            self.window.destroy()  # run_window が戻り、main が shutdown する
            return
        self.shutdown(icon)

    def shutdown(self, icon: Any = None) -> None:
        logger.info("doc2Video を終了します")
        if self.server is not None:
            # lifespan の終了処理で、アプリが起動した VOICEVOX Nemo Engine も止まる
            self.server.should_exit = True
            if self.thread is not None:
                self.thread.join(60)
        target = icon or self.icon
        if target is not None:
            target.stop()
        self.done.set()

    def run_tray(self, detached: bool = False) -> None:
        import pystray

        log_ok = self.log_path is not None
        handlers = [
            lambda icon, item: self.open_page("/"),
            lambda icon, item: self.open_page("/setup"),
            lambda icon, item: _open_path(self.data_dir()),
            lambda icon, item: _open_path(self.log_path) if self.log_path else None,
            self.request_quit,
        ]
        items = []
        for i, (label, handler) in enumerate(zip(MENU_LABELS, handlers, strict=True)):
            if label == "終了":
                items.append(pystray.Menu.SEPARATOR)
            enabled = log_ok if label == "ログを開く" else True
            items.append(pystray.MenuItem(label, handler, default=(i == 0), enabled=enabled))
        self.icon = pystray.Icon("doc2Video", _icon_image(), f"doc2Video（ポート {self.port}）", pystray.Menu(*items))
        if detached:
            self.icon.run_detached()  # ウィンドウがメインスレッドを使うので、トレイは別スレッド
        else:
            self.icon.run()


def show_info(message: str) -> None:
    logger.warning(message)
    splash_close()
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, message, APP_TITLE, 0x40 | 0x40000)  # MB_ICONINFORMATION | MB_TOPMOST
    except Exception:  # noqa: BLE001
        pass


def start_in_browser(desktop: DesktopApp, url: str) -> None:
    """ブラウザで画面を開き、終了までここで待つ。トレイがすでに動いていれば、それを使う（アイコンを重ねない）。"""
    webbrowser.open(url)
    splash_close()
    if desktop.icon is None:
        desktop.run_tray()
    else:
        desktop.done.wait()


def main(argv: list[str] | None = None) -> int:
    use_browser = "--browser" in (sys.argv[1:] if argv is None else argv)
    ensure_std_streams()
    # ブラウザ・ffmpeg などを起動する前に、DLL の検索先を元に戻す（同梱の DLL を引き継がせない）
    restore_dll_search_path()
    log_path = setup_file_logging(paths.logs_dir())
    try:
        ports = ports_from_env(os.environ)
        # 最初にミューテックスを取る。取れなければ、先に起動した側（起動の途中を含む）の準備を待って前面に出す
        _mutex, first = winapi.acquire_mutex(MUTEX_NAME)
        if not first:
            splash_update("起動中の doc2Video を待っています…")
            code = run_secondary(
                lambda: find_running(ports, is_free=port_free), show_existing, show_info
            )
            splash_close()
            return code
        action, port = decide_startup(find_running(ports, is_free=port_free), None)
        if action != "open_existing":
            action, port = decide_startup(None, choose_port(ports))
        if action == "open_existing":
            logger.info("doc2Video はすでに動いています（ポート %d）。画面を出します", port)
            show_existing(f"http://{HOST}:{port}/")
            splash_close()
            return 0
        if action == "error":
            show_error(
                f"doc2Video を起動できません。ポート {ports.start}〜{ports.stop - 1} がすべて他のアプリに使われています。"
                "使っていないアプリを終了してから、もう一度起動してください。"
            )
            return 1
        desktop = DesktopApp(port, log_path)
        wv: Any = None
        reason: WindowUnavailable | None = None
        if not use_browser:
            try:
                wv = desktop.prepare_window()
            except WindowUnavailable as exc:
                reason = exc
        splash_update("サーバーを起動しています…")
        desktop.start_server()
        if wv is not None:
            desktop.expect_window()
        splash_update("画面を開いています…")
        url = start_url(port, desktop.setup_completed())
        if wv is None:
            if reason is not None:
                logger.warning("専用ウィンドウを開けません: %s", reason)
                show_info(WINDOW_FALLBACK.format(reason=reason))
            start_in_browser(desktop, url)
            return 0
        try:
            desktop.run_tray(detached=True)
        except Exception:  # noqa: BLE001 - トレイは補助なので、出せなくてもウィンドウは開く
            logger.warning("トレイのアイコンを出せませんでした", exc_info=True)
        try:
            desktop.run_window(url, wv)
        except WindowUnavailable as exc:
            logger.warning("専用ウィンドウを開けません: %s", exc)
            show_info(WINDOW_FALLBACK.format(reason=exc))
            start_in_browser(desktop, url)
            return 0
        desktop.shutdown()
        return 0
    except Exception as exc:  # noqa: BLE001 - コンソールがないので、ダイアログで知らせる
        logger.exception("起動に失敗しました")
        show_error(f"doc2Video の起動に失敗しました: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
