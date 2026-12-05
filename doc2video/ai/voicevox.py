"""この PC の中で動かす音声合成（VOICEVOX Nemo Engine）。止まっていれば run.exe を起動して使う。"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from doc2video import paths, tools
from doc2video.errors import AIError

logger = logging.getLogger(__name__)

DEFAULT_URL = "http://127.0.0.1:50121"
SPEED_SCALE = {"slow": 0.85, "normal": 1.0, "fast": 1.15}
STARTUP_TIMEOUT_SEC = 120
OUTPUT_RATE = 24_000
REQUEST_TIMEOUT_SEC = 120
SINGING_STYLE_TYPES = frozenset({"sing", "singing_teacher", "frame_decode"})
_REPO_ROOT = Path(__file__).resolve().parents[2]


ENGINE_DIR_NAME = "voicevox_nemo_engine"
# GitHub Releases の Windows 版（.7z.001 / .vvpp）を展開したときのフォルダー名。CPU 版を先に使う
RELEASE_VARIANTS = ("windows-cpu", "windows-directml", "windows-nvidia")


def _engine_dir_exes(base: Path) -> list[Path]:
    """voicevox_nemo_engine フォルダーの中で run.exe がありうる場所（直下 → 版ごとのフォルダー）。"""
    return [base / "run.exe", *(base / v / "run.exe" for v in RELEASE_VARIANTS)]


def _nested_exes(base: Path, depth: int = 3) -> list[Path]:
    """base の下（depth 階層まで）にある run.exe。展開のしかたで階層が深くなっていても見つける。"""
    found: list[Path] = []
    for child in tools.list_dir(base):
        if tools.is_file(child) and child.name.lower() == "run.exe":
            found.append(child)
        elif depth > 0 and tools.is_dir(child):
            found += _nested_exes(child, depth - 1)
    return found


def _programs_engine_exes(local: Path) -> list[Path]:
    r"""%LOCALAPPDATA%\Programs\voicevox_engine・VOICEVOX の下にある、名前に Nemo を含むエンジンの run.exe。"""
    found: list[Path] = []
    for root in (local / "Programs" / "voicevox_engine", local / "Programs" / "VOICEVOX"):
        dirs = [d for d in tools.list_dir(root) if "nemo" in d.name.lower() and tools.is_dir(d)]
        for d in dirs:
            found += [d / "run.exe", *_nested_exes(d, 1)]
    return found


def _vvpp_engine_exes(appdata: Path) -> list[Path]:
    """VOICEVOX エディターに .vvpp で追加した VOICEVOX Nemo Engine（%APPDATA%\\voicevox\\vvpp-engines）。"""
    root = appdata / "voicevox" / "vvpp-engines"
    dirs = [d for d in tools.list_dir(root) if "nemo" in d.name.lower() and tools.is_dir(d)]
    return [d / "run.exe" for d in dirs]


def exe_candidates(env: Mapping[str, str] | None = None, frozen: bool | None = None) -> list[Path]:
    r"""VOICEVOX Nemo Engine の run.exe を探す場所（上から順に使う）。

    1. 開発時のみ: 同じ作業フォルダーの voicevox_nemo_engine（GitHub Releases のエンジンを展開したもの）
    2. インストール版のみ: %LOCALAPPDATA%\doc2Video\voicevox_nemo_engine（同じく展開したもの）
    3. VOICEVOX エディターに .vvpp で追加したエンジン（%APPDATA%\voicevox\vvpp-engines\<名前に Nemo を含むフォルダー>）
    どちらのフォルダーも、直下の run.exe か windows-cpu / windows-directml / windows-nvidia の中の run.exe を探す。
    """
    env = os.environ if env is None else env
    frozen = paths.is_frozen() if frozen is None else frozen
    found: list[Path] = []
    base = engine_base_dir(env, frozen)
    found += _engine_dir_exes(base)
    found += [p for p in _nested_exes(base) if p not in found]
    if env.get("APPDATA"):
        found += _vvpp_engine_exes(Path(env["APPDATA"]))
    if env.get("LOCALAPPDATA"):
        found += _programs_engine_exes(Path(env["LOCALAPPDATA"]))
    return found


def engine_base_dir(env: Mapping[str, str] | None = None, frozen: bool | None = None) -> Path:
    """展開した VOICEVOX Nemo Engine を置くフォルダー（開発時は作業フォルダーの隣・インストール版はデータフォルダー）。"""
    env = os.environ if env is None else env
    frozen = paths.is_frozen() if frozen is None else frozen
    if not frozen:
        return _REPO_ROOT.parent / ENGINE_DIR_NAME
    return paths.app_data_dir(env, frozen) / ENGINE_DIR_NAME


RELEASES_URL = "https://github.com/VOICEVOX/voicevox_nemo_engine/releases"


def explain_missing_exe(exe: str, env: Mapping[str, str] | None = None, frozen: bool | None = None) -> str:
    """run.exe が見つからない原因を、原因別に日本語で説明する（フォルダーはあるが run.exe だけ無い／未展開）。"""
    folder: Path | None = None
    base = engine_base_dir(env, frozen)
    if tools.is_dir(base) and tools.list_dir(base):
        folder = base
    if folder is None and exe and tools.is_dir(Path(exe).parent) and Path(exe).parent != Path("."):
        folder = Path(exe).parent
    if folder is not None:
        return (
            f"エンジンのフォルダー（{folder}）はありますが、run.exe がありません。"
            "run.exe が削除された可能性があります（ウイルス対策ソフトの隔離を確認し、除外に追加してから、"
            "エンジンを展開し直してください）。"
        )
    return (
        f"VOICEVOX Nemo Engine が未展開です。GitHub Releases（{RELEASES_URL}）の Windows 版を取得して、"
        f"次のフォルダーに展開してください: {base}"
    )


def resolve_exe(exe: str, env: Mapping[str, str] | None = None, frozen: bool | None = None) -> str:
    """設定の run.exe が有効ならそのまま、無効なら自動検出した run.exe（設定は書き換えない。なければ元の値）。"""
    if exe and tools.is_file(Path(exe)):
        return exe
    found = default_exe(env, frozen)
    if found:
        logger.warning("設定の run.exe が見つからないため、自動検出した場所を使います: %s（設定: %s）", found, exe or "未設定")
        return found
    return exe


def default_exe(env: Mapping[str, str] | None = None, frozen: bool | None = None) -> str:
    """見つかった VOICEVOX Nemo Engine の run.exe（なければ空文字）。"""
    return next((str(p) for p in exe_candidates(env, frozen) if tools.is_file(p)), "")


def _urllib_http(
    method: str,
    url: str,
    params: dict[str, Any] | None = None,
    body: bytes | None = None,
    timeout: float = 10,
) -> bytes:
    if params:
        url += "?" + urllib.parse.urlencode(params)
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=body, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as res:  # noqa: S310 - 設定した URL のみ
        return res.read()


def _default_popen(args: list[str], cwd: str) -> Any:
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.Popen(  # noqa: S603 - 設定画面で指定した run.exe のみ
        args, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags
    )


class VoicevoxEngine:
    """VOICEVOX Nemo Engine への接続。必要なときに起動し、自分で起動したものだけを stop で止める。"""

    def __init__(
        self,
        url: str,
        exe: str,
        *,
        http: Callable[..., bytes] | None = None,
        popen: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        resolve: Callable[[str], str] = resolve_exe,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.url = (url or DEFAULT_URL).rstrip("/")
        self.exe = exe or ""
        self._http = http or _urllib_http
        self._popen = popen or _default_popen
        self._sleep = sleep
        self._resolve = resolve
        self._clock = clock
        self._proc: Any = None
        self._lock = threading.Lock()

    def _call(self, method: str, path: str, params: dict[str, Any] | None = None, body: bytes | None = None,
              timeout: float = REQUEST_TIMEOUT_SEC) -> bytes:  # fmt: skip
        return self._http(method, self.url + path, params=params, body=body, timeout=timeout)

    def alive(self) -> bool:
        try:
            self._call("GET", "/version", timeout=2)
            return True
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def ensure_running(self) -> None:
        with self._lock:
            if self.alive():
                return
            resolved = self._resolve(self.exe)
            exe = Path(resolved) if resolved else None
            if exe is None or not tools.is_file(exe):
                raise AIError(
                    f"VOICEVOX Nemo Engine（{self.url}）に接続できず、起動する run.exe も見つかりません"
                    f"（{self.exe or '未設定'}）。{explain_missing_exe(self.exe)}"
                    "AI 設定で run.exe の場所を指定するか、エンジンを起動してください。"
                )
            parsed = urllib.parse.urlparse(self.url)
            host = parsed.hostname or "127.0.0.1"
            port = str(parsed.port or 50121)
            logger.info("VOICEVOX Nemo Engine を起動します: %s", exe)
            proc = self._popen([str(exe), "--host", host, "--port", port], cwd=str(exe.parent))
            self._proc = proc
            start = self._clock()
            while self._clock() - start < STARTUP_TIMEOUT_SEC:
                code = proc.poll()
                if code is not None:
                    self._proc = None
                    raise AIError(
                        f"VOICEVOX Nemo Engine がすぐに終了しました（終了コード {code}）。"
                        f"ポート {port} を他のアプリが使っていないか確認してください。"
                    )
                if self.alive():
                    logger.info("VOICEVOX Nemo Engine が起動しました（%.1f 秒）", self._clock() - start)
                    return
                self._sleep(1.0)
            self._terminate(proc)
            self._proc = None
            raise AIError(
                f"VOICEVOX Nemo Engine が {STARTUP_TIMEOUT_SEC} 秒以内に起動しませんでした。"
                "VOICEVOX Nemo のログを確認するか、手動で起動してからもう一度お試しください。"
            )

    def list_styles(self) -> list[dict[str, Any]]:
        self.ensure_running()
        try:
            speakers = json.loads(self._call("GET", "/speakers", timeout=30))
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise AIError(f"VOICEVOX Nemo Engine から声の一覧を取得できませんでした: {exc}") from exc
        styles = []
        for sp in speakers or []:
            for st in sp.get("styles") or []:
                # 歌声（sing / singing_teacher / frame_decode）は audio_query で読み上げに使えないので除く。
                # 読み上げは talk のほか、VOICEVOX Nemo では streaming_talk と返る
                if "id" in st and st.get("type", "talk") not in SINGING_STYLE_TYPES:
                    styles.append(
                        {"id": int(st["id"]), "speaker": sp.get("name", ""), "style": st.get("name", "")}
                    )
        return styles

    def synthesize(self, text: str, style_id: int, speed: str) -> bytes:
        if speed not in SPEED_SCALE:
            raise AIError(f"未対応の話す速さです: {speed}")
        self.ensure_running()
        try:
            query = json.loads(self._call("POST", "/audio_query", params={"text": text, "speaker": style_id}))
            query["speedScale"] = SPEED_SCALE[speed]
            query["outputSamplingRate"] = OUTPUT_RATE
            query["outputStereo"] = False
            return self._call(
                "POST", "/synthesis", params={"speaker": style_id}, body=json.dumps(query).encode("utf-8")
            )
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:200]
            except Exception:  # noqa: BLE001
                pass
            raise AIError(f"VOICEVOX Nemo Engine での音声合成に失敗しました（{exc.code} {detail}）") from exc
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise AIError(f"VOICEVOX Nemo Engine での音声合成に失敗しました: {exc}") from exc

    @staticmethod
    def _terminate(proc: Any) -> None:
        try:
            proc.terminate()
            proc.wait(10)
        except Exception:  # noqa: BLE001
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass

    def stop(self) -> None:
        """自分で起動したエンジンだけを止める。"""
        with self._lock:
            if self._proc is not None:
                logger.info("起動した VOICEVOX Nemo Engine を止めます")
                self._terminate(self._proc)
                self._proc = None
