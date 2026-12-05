"""ffmpeg / ffprobe を探して実行する。

探す順: 設定の ffmpeg のフォルダー（ffmpeg_dir）→ PATH → レジストリの Path → よくある場所（winget・scoop・Chocolatey・C:\\ffmpeg\\bin）。
winget で入れた直後は、起動中のアプリの PATH に反映されていないため、よくある場所も探す。
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from doc2video import cancel
from doc2video.errors import InputError

TOOLS = ("ffmpeg", "ffprobe")
MISSING_HELP = (
    "ffmpeg が見つかりません。ffmpeg をインストールして PATH を通すか、"
    "セットアップウィザード（/setup）で ffmpeg の bin フォルダーを指定してください。"
)

_configured_dir = ""


def configure(ffmpeg_dir: str | None) -> None:
    """設定の ffmpeg のフォルダーを覚える（設定の読み込み時・保存時に呼ぶ）。"""
    global _configured_dir
    _configured_dir = (ffmpeg_dir or "").strip()


def is_dir(path: Path) -> bool:
    """フォルダーか（信頼されていないマウントポイント・権限・壊れたリンクなどで OSError になっても「無い」とする）。"""
    try:
        return path.is_dir()
    except OSError:
        return False


def is_file(path: Path) -> bool:
    """ファイルか（OSError はすべて「無い」とする）。"""
    try:
        return path.is_file()
    except OSError:
        return False


def list_dir(path: Path) -> list[Path]:
    """フォルダーの中身（読めないときは空）。"""
    try:
        return sorted(path.iterdir())
    except OSError:
        return []


def _in_dir(folder: Path, name: str) -> Path | None:
    for candidate in (folder / f"{name}.exe", folder / name):
        if is_file(candidate):
            return candidate
    return None


def common_dirs(env: Mapping[str, str] | None = None) -> list[Path]:
    r"""ffmpeg がよく置かれる場所のうち、存在するフォルダー。

    winget（名前に ffmpeg を含む全パッケージの bin・Links）・scoop（shims・apps\ffmpeg\current\bin）・
    Chocolatey の bin・C:\ffmpeg\bin・Program Files\ffmpeg*\bin。
    """
    env = os.environ if env is None else env
    found: list[Path] = []
    local = env.get("LOCALAPPDATA")
    if local:
        winget = Path(local) / "Microsoft" / "WinGet"
        packages = winget / "Packages"
        for pkg in (p for p in list_dir(packages) if "ffmpeg" in p.name.lower()):
            try:
                found.extend(sorted(p for p in pkg.glob("**/bin") if is_dir(p)))
            except OSError:
                continue
        found.append(winget / "Links")
    home = env.get("USERPROFILE")
    scoop = Path(env["SCOOP"]) if env.get("SCOOP") else (Path(home) / "scoop" if home else None)
    if scoop is not None:
        found += [scoop / "shims", scoop / "apps" / "ffmpeg" / "current" / "bin"]
    # Windows の環境変数（ProgramData・SystemDrive）から作る。env を渡したテストなどで、実機の場所を拾わないようにする
    choco = env.get("ChocolateyInstall") or (f"{env['ProgramData']}/chocolatey" if env.get("ProgramData") else None)
    if choco:
        found.append(Path(choco) / "bin")
    if env.get("SystemDrive"):
        found.append(Path(env["SystemDrive"] + "/") / "ffmpeg" / "bin")
    for key in ("ProgramFiles", "ProgramFiles(x86)"):
        base = env.get(key)
        if base:
            found += [p / "bin" for p in list_dir(Path(base)) if p.name.lower().startswith("ffmpeg")]
    return [p for p in found if is_dir(p)]


def search_dirs(
    ffmpeg_dir: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
) -> list[Path]:
    """ffmpeg / ffprobe を探すフォルダー（存在するものだけ・重複なし・優先順）。

    設定のフォルダー → PATH で見つかった場所 → PATH の各要素 → レジストリの Path（env を渡さない本番のみ）→ よくある場所。
    """
    folder = _configured_dir if ffmpeg_dir is None else ffmpeg_dir.strip()
    dirs: list[Path] = []
    if folder:
        dirs.append(Path(folder))
    for name in TOOLS:
        hit = which(name)
        if hit:
            dirs.append(Path(hit).parent)
    path_env = (os.environ if env is None else env).get("PATH", "")
    dirs += [Path(p.strip('"')) for p in path_env.split(os.pathsep) if p.strip()]
    if env is None or env is os.environ:
        from doc2video import winapi

        dirs += winapi.registry_path_dirs()
    dirs += common_dirs(env)
    seen: set[str] = set()
    result: list[Path] = []
    for d in dirs:
        key = os.path.normcase(str(d))
        if key not in seen and is_dir(d):
            seen.add(key)
            result.append(d)
    return result


def find_tool_dir(
    ffmpeg_dir: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
) -> Path | None:
    """ffmpeg と ffprobe の両方があるフォルダー（最初に見つかったもの）。"""
    for d in search_dirs(ffmpeg_dir, env=env, which=which):
        if all(_in_dir(d, t) is not None for t in TOOLS):
            return d
    return None


def diagnose(
    ffmpeg_dir: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
) -> str:
    """見つからなかった理由（どちらがどこにあったか・探した場所）を日本語で返す。"""
    dirs = search_dirs(ffmpeg_dir, env=env, which=which)
    lines: list[str] = []
    for t in TOOLS:
        hits = [str(d) for d in dirs if _in_dir(d, t) is not None]
        lines.append(f"{t}: {hits[0] if hits else '見つかりません'}" + (" ほか" if len(hits) > 1 else ""))
    lines.append("探した場所: " + (" / ".join(str(d) for d in dirs[:12]) or "（該当なし）") + (" ほか" if len(dirs) > 12 else ""))
    return "\n".join(lines)


def find_tool(
    name: str,
    ffmpeg_dir: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
) -> str | None:
    folder = _configured_dir if ffmpeg_dir is None else ffmpeg_dir.strip()
    if folder:
        hit = _in_dir(Path(folder), name)
        if hit is not None:
            return str(hit)
    on_path = which(name)
    if on_path:
        return on_path
    for d in search_dirs("", env=env, which=lambda _n: None):
        hit = _in_dir(d, name)
        if hit is not None:
            return str(hit)
    return None


def require_tool(name: str) -> str:
    exe = find_tool(name)
    if exe is None:
        if name == "ffmpeg":
            raise RuntimeError(MISSING_HELP)
        raise RuntimeError(
            f"{name} が見つかりません。ffmpeg と ffprobe の両方が必要です。ffmpeg（ffprobe を含む）をインストールして"
            "PATH を通すか、セットアップウィザード（/setup）で ffmpeg の bin フォルダーを指定してください。"
        )
    return exe


def ffmpeg_available() -> bool:
    return all(find_tool(t) is not None for t in TOOLS)


def no_window_flags() -> int:
    """インストール版（コンソールなし）で ffmpeg を起動したときに黒い窓が出ないようにする。"""
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


CANCEL_POLL_SEC = 0.2


def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
    """ffmpeg / ffprobe を見つけた場所から実行する（subprocess.run と同じ引数のうち、使っているもの）。

    ジョブ（原稿作成・動画生成）の中で動かしているときは、中止を頼まれたらプロセスを終了して JobCancelled を出す。
    """
    cmd = list(cmd)
    if cmd and cmd[0] in TOOLS:
        cmd[0] = require_tool(cmd[0])
    kwargs.setdefault("creationflags", no_window_flags())
    timeout = kwargs.pop("timeout", None)
    if kwargs.pop("capture_output", False):
        kwargs["stdout"] = subprocess.PIPE
        kwargs["stderr"] = subprocess.PIPE
    deadline = time.monotonic() + timeout if timeout is not None else None
    with subprocess.Popen(cmd, **kwargs) as proc:  # noqa: S603 - ffmpeg / ffprobe のみ
        while True:
            try:
                out, err = proc.communicate(timeout=CANCEL_POLL_SEC)
                break
            except subprocess.TimeoutExpired:
                if cancel.requested():
                    _stop(proc)
                    raise cancel.JobCancelled() from None
                if deadline is not None and time.monotonic() > deadline:
                    _stop(proc)
                    raise subprocess.TimeoutExpired(cmd, timeout) from None
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


def _stop(proc: subprocess.Popen) -> None:
    if os.name == "nt":
        # Chocolatey の shim のように、起動したプロセスの先に本体の ffmpeg がいる場合も止めるため、子プロセスごと終了する
        try:
            subprocess.run(  # noqa: S603, S607
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                timeout=10,
                creationflags=no_window_flags(),
            )
        except (OSError, subprocess.SubprocessError):
            pass
    proc.kill()
    try:
        proc.communicate(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def validate_ffmpeg_dir(path: str) -> str:
    """設定する ffmpeg のフォルダーを確かめる。空なら ""（指定なし）。正しくなければ InputError。"""
    value = (path or "").strip().strip('"')
    if not value:
        return ""
    folder = Path(value)
    if not is_dir(folder):
        raise InputError(f"ffmpeg のフォルダーが見つかりません: {value}")
    missing = [t for t in TOOLS if _in_dir(folder, t) is None]
    if missing:
        raise InputError(
            f"指定したフォルダーに {' と '.join(f'{m}.exe' for m in missing)} がありません。"
            "ffmpeg と ffprobe の両方が必要です（ffmpeg の bin フォルダーを指定してください）。"
        )
    return str(folder.resolve())


def tool_version(exe: str) -> str:
    """`<exe> -version` の1行目。"""
    proc = subprocess.run(  # noqa: S603
        [exe, "-version"], capture_output=True, timeout=20, creationflags=no_window_flags()
    )
    out = proc.stdout.decode("utf-8", errors="replace").strip()
    return out.splitlines()[0] if out else ""
