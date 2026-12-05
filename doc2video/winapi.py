"""Windows の API（ctypes）をまとめたもの: 二重起動の防止（ミューテックス）・空きメモリ・ファイル選択ダイアログ・フォルダーを開く。

Windows 以外や呼び出しに失敗したときは、起動や画面の動作を止めない値を返す（それぞれの関数の説明を参照）。
テストでは kernel32 などを差し替えるか、関数ごと monkeypatch する。
"""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ERROR_ALREADY_EXISTS = 183


def _kernel32() -> Any:
    return ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]


# ---- 二重起動の防止 ----
def acquire_mutex(name: str, kernel32: Any = None) -> tuple[Any, bool]:
    """名前付きミューテックスを作る。(ハンドル, 自分が最初か) を返す。

    すでに同じ名前のミューテックスがある（別の doc2Video が起動中・起動の途中）なら False。
    判定できない（Windows 以外・作成に失敗）ときは (None, True) で、普通に起動させる。
    ハンドルはプロセスの終了まで持っておく（閉じると、後から起動したものが最初とみなされる）。
    """
    try:
        if kernel32 is not None:
            handle = kernel32.CreateMutexW(None, False, name)
            if not handle:
                return None, True
            return handle, kernel32.GetLastError() != ERROR_ALREADY_EXISTS
        if sys.platform != "win32":
            return None, True
        k32 = _kernel32()
        k32.CreateMutexW.restype = wintypes.HANDLE
        k32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
        handle = k32.CreateMutexW(None, False, name)
        # use_last_error=True の WinDLL は、呼び出しの直後のエラー番号を保存しておく（別の Win32 呼び出しで上書きされない）
        last_error = ctypes.get_last_error()  # type: ignore[attr-defined]
        if not handle:
            return None, True
        return handle, last_error != ERROR_ALREADY_EXISTS
    except Exception:  # noqa: BLE001 - 判定できなければ普通に起動する
        logger.warning("二重起動の判定（ミューテックス）ができませんでした", exc_info=True)
        return None, True


# ---- メモリ ----
class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def available_memory_bytes(kernel32: Any = None) -> int | None:
    """空いている物理メモリ（バイト）。取れなければ None。"""
    try:
        if kernel32 is None:
            if sys.platform != "win32":
                return None
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        stat = _MemoryStatusEx()
        stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if not kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return None
        return int(stat.ullAvailPhys)
    except Exception:  # noqa: BLE001 - 取れなければ判定しない
        logger.warning("空きメモリを取得できませんでした", exc_info=True)
        return None


# ---- ファイル選択ダイアログ ----
class _OpenFileNameW(ctypes.Structure):
    _fields_ = [
        ("lStructSize", wintypes.DWORD),
        ("hwndOwner", wintypes.HWND),
        ("hInstance", wintypes.HINSTANCE),
        ("lpstrFilter", wintypes.LPCWSTR),
        ("lpstrCustomFilter", wintypes.LPWSTR),
        ("nMaxCustFilter", wintypes.DWORD),
        ("nFilterIndex", wintypes.DWORD),
        ("lpstrFile", wintypes.LPWSTR),
        ("nMaxFile", wintypes.DWORD),
        ("lpstrFileTitle", wintypes.LPWSTR),
        ("nMaxFileTitle", wintypes.DWORD),
        ("lpstrInitialDir", wintypes.LPCWSTR),
        ("lpstrTitle", wintypes.LPCWSTR),
        ("Flags", wintypes.DWORD),
        ("nFileOffset", wintypes.WORD),
        ("nFileExtension", wintypes.WORD),
        ("lpstrDefExt", wintypes.LPCWSTR),
        ("lCustData", wintypes.LPARAM),
        ("lpfnHook", wintypes.LPVOID),
        ("lpTemplateName", wintypes.LPCWSTR),
        ("pvReserved", wintypes.LPVOID),
        ("dwReserved", wintypes.DWORD),
        ("FlagsEx", wintypes.DWORD),
    ]


OFN_NOCHANGEDIR = 0x00000008
OFN_PATHMUSTEXIST = 0x00000800
OFN_FILEMUSTEXIST = 0x00001000
OFN_EXPLORER = 0x00080000
WS_EX_TOPMOST = 0x00000008
WS_EX_TOOLWINDOW = 0x00000080
WS_POPUP = 0x80000000
MAX_PATH_CHARS = 32768


def _filter_string(filters: list[tuple[str, str]]) -> str:
    """[("GGUF 形式 AI モデル", "*.gguf")] → "GGUF 形式 AI モデル (*.gguf)\\0*.gguf\\0\\0"。"""
    parts = []
    for label, pattern in filters:
        parts += [f"{label} ({pattern})", pattern]
    return "\0".join(parts) + "\0\0"


def _open_dialog_in_this_thread(
    title: str, filters: list[tuple[str, str]], initial_dir: str | None
) -> str | None:
    # 型（argtypes）を付けるので、アプリ全体で共有する ctypes.windll.user32 ではなく専用に読み込む
    user32 = ctypes.WinDLL("user32")  # type: ignore[attr-defined]
    comdlg32 = ctypes.windll.comdlg32  # type: ignore[attr-defined]
    ole32 = ctypes.windll.ole32  # type: ignore[attr-defined]
    user32.CreateWindowExW.restype = wintypes.HWND
    user32.CreateWindowExW.argtypes = [
        wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
    ]  # fmt: skip
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.DestroyWindow.argtypes = [wintypes.HWND]
    ole32.CoInitializeEx(None, 0x2)  # COINIT_APARTMENTTHREADED（Explorer 形式のダイアログは COM を使う）
    # ブラウザの後ろに隠れないよう、最前面の見えない窓を持ち主にする（持ち主より手前に出る）
    owner = user32.CreateWindowExW(
        WS_EX_TOPMOST | WS_EX_TOOLWINDOW, "STATIC", "doc2Video", WS_POPUP, 0, 0, 0, 0, None, None, None, None
    )
    try:
        if owner:
            user32.SetForegroundWindow(owner)
        buffer = ctypes.create_unicode_buffer(MAX_PATH_CHARS)
        ofn = _OpenFileNameW()
        ofn.lStructSize = ctypes.sizeof(_OpenFileNameW)
        ofn.hwndOwner = owner
        ofn.lpstrFilter = _filter_string(filters)
        ofn.nFilterIndex = 1
        ofn.lpstrFile = ctypes.cast(buffer, wintypes.LPWSTR)
        ofn.nMaxFile = MAX_PATH_CHARS
        ofn.lpstrInitialDir = initial_dir if initial_dir and Path(initial_dir).is_dir() else None
        ofn.lpstrTitle = title
        ofn.Flags = OFN_EXPLORER | OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR
        if not comdlg32.GetOpenFileNameW(ctypes.byref(ofn)):
            error = comdlg32.CommDlgExtendedError()
            if error:
                raise OSError(f"ファイル選択ダイアログを開けませんでした（エラー {error:#x}）")
            return None  # キャンセル
        return buffer.value or None
    finally:
        if owner:
            user32.DestroyWindow(owner)
        ole32.CoUninitialize()


def open_file_dialog(
    title: str, filters: list[tuple[str, str]], initial_dir: str | None = None
) -> str | None:
    """Windows のファイル選択ダイアログを開き、選んだファイルのパスを返す。キャンセルは None。

    ダイアログは専用のスレッド（COM の STA）で開き、閉じるまで待つ。使えない環境では OSError。
    """
    if sys.platform != "win32":
        raise OSError("この環境ではファイル選択ダイアログを開けません")
    result: dict[str, Any] = {}

    def run() -> None:
        try:
            result["path"] = _open_dialog_in_this_thread(title, filters, initial_dir)
        except BaseException as exc:  # noqa: BLE001 - 呼び出し元のスレッドで投げ直す
            result["error"] = exc

    thread = threading.Thread(target=run, name="file-dialog", daemon=True)
    thread.start()
    thread.join()
    if "error" in result:
        error = result["error"]
        raise error if isinstance(error, OSError) else OSError(str(error))
    return result.get("path")


# ---- フォルダー選択ダイアログ----
BIF_RETURNONLYFSDIRS = 0x0001
BIF_EDITBOX = 0x0010
BIF_NEWDIALOGSTYLE = 0x0040  # 大きさを変えられ、「新しいフォルダーの作成」ボタンがある
BFFM_INITIALIZED = 1
BFFM_SETSELECTIONW = 0x0400 + 103  # WM_USER + 103


class _BrowseInfoW(ctypes.Structure):
    _fields_ = [
        ("hwndOwner", wintypes.HWND),
        ("pidlRoot", ctypes.c_void_p),
        ("pszDisplayName", wintypes.LPWSTR),
        ("lpszTitle", wintypes.LPCWSTR),
        ("ulFlags", wintypes.UINT),
        ("lpfn", ctypes.c_void_p),
        ("lParam", wintypes.LPARAM),
        ("iImage", ctypes.c_int),
    ]


def _open_folder_dialog_in_this_thread(title: str, initial_dir: str | None) -> str | None:
    user32 = ctypes.WinDLL("user32")  # type: ignore[attr-defined]
    shell32 = ctypes.WinDLL("shell32")  # type: ignore[attr-defined]
    ole32 = ctypes.WinDLL("ole32")  # type: ignore[attr-defined]
    user32.CreateWindowExW.restype = wintypes.HWND
    user32.CreateWindowExW.argtypes = [
        wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
    ]  # fmt: skip
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.DestroyWindow.argtypes = [wintypes.HWND]
    user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    user32.SendMessageW.restype = wintypes.LPARAM
    shell32.SHBrowseForFolderW.argtypes = [ctypes.POINTER(_BrowseInfoW)]
    shell32.SHBrowseForFolderW.restype = ctypes.c_void_p
    shell32.SHGetPathFromIDListW.argtypes = [ctypes.c_void_p, wintypes.LPWSTR]
    shell32.SHGetPathFromIDListW.restype = wintypes.BOOL
    ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    ole32.CoInitializeEx(None, 0x2)  # COINIT_APARTMENTTHREADED（新しい形式のダイアログは COM の STA が必要）

    start = initial_dir if initial_dir and Path(initial_dir).is_dir() else None
    start_buffer = ctypes.create_unicode_buffer(start) if start else None
    callback_type = ctypes.WINFUNCTYPE(ctypes.c_int, wintypes.HWND, wintypes.UINT, wintypes.LPARAM, wintypes.LPARAM)

    def on_event(hwnd: Any, message: int, _lparam: int, data: int) -> int:
        # 開いた直後に、最初に選んでおくフォルダーを指定する
        if message == BFFM_INITIALIZED and data:
            user32.SendMessageW(hwnd, BFFM_SETSELECTIONW, 1, data)
        return 0

    callback = callback_type(on_event)  # ダイアログが閉じるまで参照を持つ
    owner = user32.CreateWindowExW(
        WS_EX_TOPMOST | WS_EX_TOOLWINDOW, "STATIC", "doc2Video", WS_POPUP, 0, 0, 0, 0, None, None, None, None
    )
    try:
        if owner:
            user32.SetForegroundWindow(owner)
        display = ctypes.create_unicode_buffer(MAX_PATH_CHARS)
        info = _BrowseInfoW()
        info.hwndOwner = owner
        info.pszDisplayName = ctypes.cast(display, wintypes.LPWSTR)
        info.lpszTitle = title
        info.ulFlags = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE | BIF_EDITBOX
        info.lpfn = ctypes.cast(callback, ctypes.c_void_p).value
        info.lParam = ctypes.cast(start_buffer, ctypes.c_void_p).value if start_buffer is not None else 0
        pidl = shell32.SHBrowseForFolderW(ctypes.byref(info))
        if not pidl:
            return None  # キャンセル
        try:
            path = ctypes.create_unicode_buffer(MAX_PATH_CHARS)
            if not shell32.SHGetPathFromIDListW(pidl, path):
                raise OSError("選んだ場所はフォルダーではありません（「PC」や「ネットワーク」そのものは選べません）")
            return path.value or None
        finally:
            ole32.CoTaskMemFree(pidl)
    finally:
        if owner:
            user32.DestroyWindow(owner)
        ole32.CoUninitialize()


def open_folder_dialog(title: str, initial_dir: str | None = None) -> str | None:
    """Windows のフォルダー選択ダイアログを開き、選んだフォルダーのパスを返す。キャンセルは None。

    ファイル選択と同じく専用のスレッド（COM の STA）で開き、閉じるまで待つ。使えない環境では OSError。
    """
    if sys.platform != "win32":
        raise OSError("この環境ではフォルダー選択ダイアログを開けません")
    result: dict[str, Any] = {}

    def run() -> None:
        try:
            result["path"] = _open_folder_dialog_in_this_thread(title, initial_dir)
        except BaseException as exc:  # noqa: BLE001 - 呼び出し元のスレッドで投げ直す
            result["error"] = exc

    thread = threading.Thread(target=run, name="folder-dialog", daemon=True)
    thread.start()
    thread.join()
    if "error" in result:
        error = result["error"]
        raise error if isinstance(error, OSError) else OSError(str(error))
    return result.get("path")


# ---- フォルダーを開く ----
# os.startfile でもエクスプローラーは開くが、トレイに常駐する doc2Video は前面のアプリではないので、
# Windows の制限（前面に出せるのは前面のアプリが許したときだけ）でブラウザの裏に開いてしまう。
# そこで、だれでも前面に出てよいと許してからエクスプローラーを起動し、開いた窓を前面に出す。
ASFW_ANY = 0xFFFFFFFF  # AllowSetForegroundWindow(ASFW_ANY): どのプロセスにも前面化を許す
EXPLORER_CLASS = "CabinetWClass"
SW_RESTORE = 9
VK_MENU = 0x12
KEYEVENTF_KEYUP = 0x0002
FOCUS_WAIT_SEC = 3.0
FOCUS_POLL_SEC = 0.1


def explorer_path() -> str:
    """エクスプローラーの実行ファイル（PATH から探さず、Windows のフォルダーのものを使う）。"""
    return os.path.join(os.environ.get("SystemRoot") or r"C:\Windows", "explorer.exe")


def _user32() -> Any:
    user32 = ctypes.WinDLL("user32", use_last_error=True)  # type: ignore[attr-defined]
    user32.AllowSetForegroundWindow.argtypes = [wintypes.DWORD]
    user32.FindWindowExW.restype = wintypes.HWND
    user32.FindWindowExW.argtypes = [wintypes.HWND, wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR]
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.BringWindowToTop.argtypes = [wintypes.HWND]
    user32.keybd_event.argtypes = [wintypes.BYTE, wintypes.BYTE, wintypes.DWORD, ctypes.c_size_t]
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, wintypes.LPVOID]
    user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
    return user32


def _allow_foreground() -> None:
    if sys.platform == "win32":
        _user32().AllowSetForegroundWindow(ASFW_ANY)


def _explorer_windows(user32: Any) -> dict[int, str]:
    """開いているエクスプローラーの窓（ハンドル → タイトル）。"""
    found: dict[int, str] = {}
    hwnd = None
    buffer = ctypes.create_unicode_buffer(512)
    while True:
        hwnd = user32.FindWindowExW(None, hwnd, EXPLORER_CLASS, None)
        if not hwnd:
            return found
        user32.GetWindowTextW(hwnd, buffer, len(buffer))
        found[int(hwnd)] = buffer.value


def _list_explorer_windows() -> dict[int, str]:
    if sys.platform != "win32":
        return {}
    return _explorer_windows(_user32())


def _title_matches(title: str, name: str) -> bool:
    """エクスプローラーの窓のタイトル（「<フォルダー名> - エクスプローラー」）がフォルダー名と合うか。"""
    return title == name or title.startswith(name + " - ")


def _bring_to_front(user32: Any, hwnd: int, press_alt: bool = True) -> bool:
    """窓を前面に出す。前面になったら True。"""
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, SW_RESTORE)
    if press_alt:
        # Alt キーを押したことにすると、前面のアプリでなくても SetForegroundWindow が効く（Windows の決まり）。
        # 前面のアプリのメニューが開くことがあるので、最初の1回だけにする
        user32.keybd_event(VK_MENU, 0, 0, 0)
        user32.keybd_event(VK_MENU, 0, KEYEVENTF_KEYUP, 0)
    user32.SetForegroundWindow(hwnd)
    user32.BringWindowToTop(hwnd)
    if int(user32.GetForegroundWindow() or 0) == hwnd:
        return True
    # だめなら、今の前面の窓の入力スレッドにつないでから前面にする
    fg = user32.GetForegroundWindow()
    fg_thread = user32.GetWindowThreadProcessId(fg, None) if fg else 0
    me = _kernel32().GetCurrentThreadId()
    attached = bool(fg_thread) and fg_thread != me and bool(user32.AttachThreadInput(me, fg_thread, True))
    try:
        user32.SetForegroundWindow(hwnd)
        user32.BringWindowToTop(hwnd)
    finally:
        if attached:
            user32.AttachThreadInput(me, fg_thread, False)
    return int(user32.GetForegroundWindow() or 0) == hwnd


def _focus_folder_window(path: Path, before: dict[int, str]) -> None:
    """起動したエクスプローラーの窓を前面に出す。新しい窓が出なければ、同じフォルダー名の窓を前面にする。"""
    if sys.platform != "win32":
        return
    user32 = _user32()
    name = Path(path).name
    deadline = time.monotonic() + FOCUS_WAIT_SEC
    while True:
        windows = _explorer_windows(user32)
        new = [h for h in windows if h not in before]
        # 新しい窓のタイトルがまだ付いていないことがあるので、名前が合う新しい窓を優先する
        target = next((h for h in new if _title_matches(windows[h], name)), None) or (new[0] if new else None)
        if target is None and time.monotonic() >= deadline:
            target = next((h for h, title in windows.items() if _title_matches(title, name)), None)
            if target is None:
                logger.info("前面に出すエクスプローラーの窓が見つかりませんでした: %s", path)
                return
        if target is not None:
            # 開いた直後はエクスプローラー自身が前面を取り直すことがあるので、少し待って確かめ直す
            ok = False
            for attempt in range(5):
                _bring_to_front(user32, target, press_alt=attempt == 0)
                time.sleep(0.2)
                ok = int(user32.GetForegroundWindow() or 0) == target
                if ok:
                    break
            logger.info(
                "エクスプローラーの窓を%s: %s", "前面に出しました" if ok else "前面に出せませんでした", path
            )
            return
        time.sleep(FOCUS_POLL_SEC)


def open_folder(path: Path) -> None:
    """エクスプローラーでフォルダーを開いて前面に出す。起動できなければ OSError。"""
    path = Path(path).resolve()  # 開発時のデータの場所は相対パスのことがある
    try:
        _allow_foreground()
        before = _list_explorer_windows()
    except Exception:  # noqa: BLE001 - 前面に出せなくても開くことはできる
        logger.warning("エクスプローラーを前面に出す準備ができませんでした", exc_info=True)
        before = {}
    # 起動時に DLL の検索先は Windows の標準に戻してある（desktop.restore_dll_search_path）ので、そのまま起動してよい
    subprocess.Popen(  # noqa: S603 - 引数はリストで、パスはプロジェクトのフォルダー
        [explorer_path(), str(path)],
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        close_fds=True,
    )
    try:
        _focus_folder_window(path, before)
    except Exception:  # noqa: BLE001 - 開いてはいるので、前面にできなくてもエラーにしない
        logger.warning("エクスプローラーの窓を前面に出せませんでした", exc_info=True)


def registry_path_dirs() -> list[Path]:
    """レジストリの Path（ユーザー・システム）のフォルダー。起動時の PATH が古いトレイ常駐でも、後から入れた ffmpeg を探せる。"""
    if os.name != "nt":
        return []
    try:
        import winreg
    except ImportError:  # pragma: no cover
        return []
    keys = [
        (winreg.HKEY_CURRENT_USER, "Environment"),
        (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
    ]
    found: list[Path] = []
    for root, sub in keys:
        try:
            with winreg.OpenKey(root, sub) as key:
                value, _ = winreg.QueryValueEx(key, "Path")
        except OSError:
            continue
        for part in str(value).split(os.pathsep):
            part = os.path.expandvars(part.strip().strip('"'))
            if part:
                found.append(Path(part))
    return found


def bring_window_to_front(hwnd: int) -> bool:
    """指定した窓（ハンドル）を前面に出す。出せたら True。Windows 以外・失敗時は False。"""
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        _allow_foreground()
        return _bring_to_front(_user32(), int(hwnd))
    except Exception:  # noqa: BLE001 - 前面にできなくても動作は止めない
        logger.warning("窓を前面に出せませんでした", exc_info=True)
        return False


def virtual_screen() -> tuple[int, int, int, int] | None:
    """すべての画面を合わせた範囲（左・上・右・下）。取れなければ None。"""
    if sys.platform != "win32":
        return None
    try:
        user32 = ctypes.WinDLL("user32")  # type: ignore[attr-defined]
        left, top = user32.GetSystemMetrics(76), user32.GetSystemMetrics(77)  # SM_X/YVIRTUALSCREEN
        width, height = user32.GetSystemMetrics(78), user32.GetSystemMetrics(79)  # SM_CX/CYVIRTUALSCREEN
    except Exception:  # noqa: BLE001
        return None
    return (left, top, left + width, top + height) if width > 0 and height > 0 else None


# Microsoft Edge WebView2 ランタイムの登録場所（Evergreen の製品コード）
_WEBVIEW2_KEYS = (
    ("HKLM", r"SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"),
    ("HKLM", r"SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"),
    ("HKCU", r"Software\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"),
)


def webview2_version(reader: Any = None) -> str | None:
    """インストール済みの WebView2 ランタイムの版。無ければ None。reader(root, key) は版の文字列か None を返す。"""

    def read(root: str, key: str) -> str | None:
        import winreg

        hive = winreg.HKEY_LOCAL_MACHINE if root == "HKLM" else winreg.HKEY_CURRENT_USER
        try:
            with winreg.OpenKey(hive, key) as handle:
                value, _ = winreg.QueryValueEx(handle, "pv")
        except OSError:
            return None
        return str(value) if value else None

    if reader is None and sys.platform != "win32":
        return None
    for root, key in _WEBVIEW2_KEYS:
        try:
            version = (reader or read)(root, key)
        except Exception:  # noqa: BLE001
            version = None
        if version and version != "0.0.0.0":
            return version
    return None
