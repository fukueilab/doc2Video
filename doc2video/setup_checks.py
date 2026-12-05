"""セットアップウィザード（/setup）の前提条件のチェック。

1項目 = 1関数（`check_<id>(ctx)`）。結果は
`{id, group, label, required, status: ok|warn|ng|skip, message, detail, links[{label,url}], commands[], fix}`。
外部ソフト・ネットワーク・OS の情報は SetupContext から受け取り、テストで差し替えられるようにする。
案内とチェックだけを行い、ダウンロードや gcloud の実行はしない。
"""

from __future__ import annotations

import os
import shutil
import sys
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from doc2video import tools, winapi
from doc2video.ai.voicevox import explain_missing_exe, resolve_exe
from doc2video.errors import InputError
from doc2video.settings_store import AppSettings

# ---- 入手先の URL とコマンド（ここ1か所にまとめる）----
LINKS: dict[str, dict[str, str]] = {
    "ffmpeg_builds": {"label": "ffmpeg（gyan.dev の release essentials の zip）", "url": "https://www.gyan.dev/ffmpeg/builds/"},
    "noto_sans_jp": {"label": "Noto Sans JP（Google Fonts）", "url": "https://fonts.google.com/noto/specimen/Noto+Sans+JP"},
    "gcloud_install": {"label": "Google Cloud CLI のインストール", "url": "https://cloud.google.com/sdk/docs/install"},
    "adc_docs": {
        "label": "アプリケーションのデフォルト認証情報（ADC）の説明",
        "url": "https://cloud.google.com/docs/authentication/set-up-adc-local-dev-environment",
    },
    "aistudio_apikey": {"label": "Google AI Studio の API キー", "url": "https://aistudio.google.com/apikey"},
    "gemma_gguf": {
        "label": "GGUF 形式 AI モデル（Hugging Face: unsloth/gemma-4-E4B-it-qat-GGUF）",
        "url": "https://huggingface.co/unsloth/gemma-4-E4B-it-qat-GGUF",
    },
    "voicevox_site": {"label": "VOICEVOX Nemo 公式サイト", "url": "https://voicevox.hiroshiba.jp/nemo/"},
    "voicevox_releases": {
        "label": "VOICEVOX Nemo Engine（GitHub Releases）",
        "url": "https://github.com/VOICEVOX/voicevox_nemo_engine/releases",
    },
    "voicevox_term": {
        "label": "VOICEVOX の利用規約（動画を公開するときはクレジット表記が必要）",
        "url": "https://voicevox.hiroshiba.jp/term/",
    },
}
COMMANDS: dict[str, str] = {
    "winget_ffmpeg": "winget install Gyan.FFmpeg",
    "adc_login": "gcloud auth application-default login",
}
VERTEX_API_URL = "https://console.cloud.google.com/apis/library/aiplatform.googleapis.com?project={project}"
MIN_FREE_BYTES = 1024**3  # 1GB
MIN_MEMORY_BYTES = 8 * 1024**3  # 8GB

GROUP_LABELS = {
    "required": "必須",
    "vertex": "Google Cloud（Vertex AI）",
    "aistudio": "Google AI Studio",
    "local": "この PC の中",
}


def total_memory_bytes() -> int | None:
    """この PC の物理メモリ（バイト）。取れなければ None。"""
    if sys.platform != "win32":
        try:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (ValueError, OSError, AttributeError):
            return None
    import ctypes

    class MemoryStatusEx(ctypes.Structure):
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

    stat = MemoryStatusEx()
    stat.dwLength = ctypes.sizeof(MemoryStatusEx)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
        return None
    return int(stat.ullTotalPhys)


@dataclass
class SetupContext:
    settings: AppSettings
    data_root: Path
    font_path: str | None = None
    env: Mapping[str, str] = field(default_factory=lambda: os.environ)
    which: Callable[[str], str | None] = shutil.which
    disk_usage: Callable[[Any], Any] = shutil.disk_usage
    total_memory: Callable[[], int | None] = total_memory_bytes
    # 空いている物理メモリ（バイト）。取れなければ None（モデルの重さの判定をしない）
    available_memory: Callable[[], int | None] = winapi.available_memory_bytes
    # 接続先（"vertex" / "aistudio"）にモデル一覧を1回取りに行く。失敗なら例外
    google_test: Callable[[str], None] | None = None
    # VOICEVOX Nemo Engine がすでに動いているか / 起動して声の数を返す（失敗なら例外）
    voicevox_alive: Callable[[], bool] | None = None
    voicevox_test: Callable[[], int] | None = None
    # GGUF を読み込んでモデル名を返す（失敗なら例外）
    llm_load_test: Callable[[], str] | None = None
    # llama-cpp-python を入れてあるか（テストで差し替える）
    llama_available: Callable[[], bool] | None = None


def _result(
    cid: str,
    status: str,
    message: str,
    *,
    detail: str = "",
    links: list[str | dict[str, str]] | None = None,
    commands: list[str] | None = None,
    fix: str = "",
) -> dict[str, Any]:
    group, label, required = _META[cid]
    return {
        "id": cid,
        "group": group,
        "label": label,
        "required": required,
        "status": status,
        "message": message,
        "detail": detail,
        "links": [LINKS[x] if isinstance(x, str) else x for x in (links or [])],
        "commands": [COMMANDS.get(c, c) for c in (commands or [])],
        "fix": fix,
    }


def _selected(ctx: SetupContext) -> set[str]:
    return {ctx.settings.script_backend, ctx.settings.tts_backend}


def _skip(cid: str, why: str) -> dict[str, Any]:
    return _result(cid, "skip", why)


NOT_SELECTED = "使い方で選んでいないため、チェックしません。"


# ---- 必須 ----
def tool_version(exe: str) -> str:
    """`ffmpeg -version` の1行目（テストで差し替えられるよう、この名前を通して呼ぶ）。"""
    return tools.tool_version(exe)


def check_ffmpeg(ctx: SetupContext) -> dict[str, Any]:
    links, commands = ["ffmpeg_builds"], ["winget_ffmpeg"]
    fix = (
        "ffmpeg を入手して zip を展開し、中の bin フォルダーの場所を下の欄に入れて「保存して再チェック」を押してください。"
        "winget で入れた場合は、自動検出を押すか doc2Video を再起動してください。"
    )
    folder = ctx.settings.ffmpeg_dir
    found = {
        name: tools.find_tool(name, folder, env=ctx.env, which=ctx.which) for name in tools.TOOLS
    }
    missing = [name for name, exe in found.items() if exe is None]
    if missing:
        if len(missing) == 1:
            message = f"{missing[0]} が見つかりません。ffmpeg と ffprobe の両方が必要です。"
        else:
            message = "ffmpeg が見つかりません。動画の合成に必要です。"
        detail = tools.diagnose(folder, env=ctx.env, which=ctx.which)
        if folder:
            detail = f"指定したフォルダー: {folder}\n{detail}"
        return _result("ffmpeg", "ng", message, detail=detail, links=links, commands=commands, fix=fix)
    try:
        version = tool_version(found["ffmpeg"]) or "（バージョン不明）"
    except Exception as exc:  # noqa: BLE001 - 実行できない ffmpeg
        return _result(
            "ffmpeg", "ng", f"ffmpeg を実行できませんでした: {exc}", detail=found["ffmpeg"], links=links, fix=fix
        )
    return _result("ffmpeg", "ok", version, detail=f"ffmpeg: {found['ffmpeg']}\nffprobe: {found['ffprobe']}")


def check_font(ctx: SetupContext) -> dict[str, Any]:
    from doc2video.render.card import find_font

    try:
        path = find_font(ctx.font_path)
    except FileNotFoundError as exc:
        return _result(
            "font",
            "ng",
            "日本語フォントが見つかりません。",
            detail=str(exc),
            links=["noto_sans_jp"],
            fix="Noto Sans JP をダウンロードしてフォントをインストールし、doc2Video を再起動してください。",
        )
    return _result("font", "ok", f"日本語フォント: {path.name}", detail=str(path))


def check_data_dir(ctx: SetupContext) -> dict[str, Any]:
    root = Path(ctx.data_root)
    try:
        root.mkdir(parents=True, exist_ok=True)
        probe = root / f".write-test-{uuid.uuid4().hex[:8]}"
        probe.write_bytes(b"ok")
        probe.unlink()
    except OSError as exc:
        return _result(
            "data_dir",
            "ng",
            "データフォルダーに書き込めません。",
            detail=f"{root.resolve()}: {exc}",
            fix="フォルダーの権限を確認するか、別のフォルダーを環境変数 D2V_DATA_DIR で指定してください。",
        )
    return _result("data_dir", "ok", "データフォルダーに書き込めます。", detail=str(root.resolve()))


def check_disk(ctx: SetupContext) -> dict[str, Any]:
    root = Path(ctx.data_root)
    target = root if root.exists() else next((p for p in root.resolve().parents if p.exists()), root)
    usage = ctx.disk_usage(target)
    free_gb = usage.free / 1024**3
    if usage.free < MIN_FREE_BYTES:
        return _result(
            "disk",
            "warn",
            f"空きディスクが少なくなっています（{free_gb:.1f}GB）。",
            fix="動画の作成には 1GB 以上の空きをおすすめします。不要なファイルを削除してください。",
        )
    return _result("disk", "ok", f"空きディスク: {free_gb:.1f}GB")


# ---- Google Cloud（Vertex AI）----
def _gcloud_default_paths(env: Mapping[str, str]) -> list[Path]:
    paths: list[Path] = []
    for key in ("LOCALAPPDATA", "ProgramFiles(x86)", "ProgramFiles"):
        if env.get(key):
            paths.append(Path(env[key]) / "Google" / "Cloud SDK" / "google-cloud-sdk" / "bin" / "gcloud.cmd")
    return paths


def check_gcloud(ctx: SetupContext) -> dict[str, Any]:
    if "vertex" not in _selected(ctx):
        return _skip("gcloud", NOT_SELECTED)
    exe = ctx.which("gcloud") or next((str(p) for p in _gcloud_default_paths(ctx.env) if p.is_file()), None)
    if exe:
        return _result("gcloud", "ok", "Google Cloud CLI（gcloud）があります。", detail=exe)
    return _result(
        "gcloud",
        "warn",
        "Google Cloud CLI（gcloud）が見つかりません。",
        detail="ADC（認証情報）を作るのに使います。すでに ADC があれば無くても動きます。",
        links=["gcloud_install"],
        fix="Google Cloud CLI をインストールしてから、下の ADC の手順を行ってください。",
    )


def _adc_path(env: Mapping[str, str]) -> Path | None:
    explicit = env.get("GOOGLE_APPLICATION_CREDENTIALS")
    if explicit:
        return Path(explicit)
    appdata = env.get("APPDATA")
    if appdata:
        return Path(appdata) / "gcloud" / "application_default_credentials.json"
    return None


def check_adc(ctx: SetupContext) -> dict[str, Any]:
    if "vertex" not in _selected(ctx):
        return _skip("adc", NOT_SELECTED)
    path = _adc_path(ctx.env)
    if path is not None and path.is_file():
        return _result("adc", "ok", "Google Cloud の認証情報（ADC）があります。", detail=str(path))
    return _result(
        "adc",
        "ng",
        "Google Cloud の認証情報（ADC）がありません。",
        detail=f"探した場所: {path}" if path else "",
        links=["adc_docs", "gcloud_install"],
        commands=["adc_login"],
        fix="コマンドプロンプトで下のコマンドを実行し、ブラウザで Google アカウントにログインしてください。"
        "終わったら「再チェック」を押してください（doc2Video からは gcloud を実行しません）。",
    )


def _redact(text: str, secret: str) -> str:
    return text.replace(secret, "（API キー）") if secret else text


def _connection_error(ctx: SetupContext, cid: str, backend: str, exc: BaseException) -> dict[str, Any]:
    from doc2video.ai.client import describe_error

    secret = ctx.settings.aistudio_api_key
    message = _redact(describe_error(exc), secret)
    raw = _redact(str(exc), secret).lower()
    links: list[str | dict[str, str]] = []
    fix = "インターネットに接続できているか、入力した値が正しいかを確認して、もう一度テストしてください。"
    if backend == "vertex":
        if any(w in raw for w in ("403", "permission", "has not been used", "disabled", "service_disabled")):
            links.append(
                {
                    "label": "Vertex AI API を有効にする（Google Cloud コンソール）",
                    "url": VERTEX_API_URL.format(project=ctx.settings.gcp_project),
                }
            )
            fix = "プロジェクトで Vertex AI API を有効にし、使うアカウントに Vertex AI ユーザーの権限があるか確認してください。"
    else:
        links.append("aistudio_apikey")
    return _result(cid, "ng", "接続テストに失敗しました。", detail=message, links=links, fix=fix)


def check_vertex(ctx: SetupContext) -> dict[str, Any]:
    if "vertex" not in _selected(ctx):
        return _skip("vertex", NOT_SELECTED)
    if not ctx.settings.gcp_project:
        return _result(
            "vertex",
            "ng",
            "Google Cloud のプロジェクト ID が入っていません。",
            fix="プロジェクト ID を入れて保存してから、接続テストをしてください。",
        )
    if ctx.google_test is None:
        return _result("vertex", "warn", "接続テストを実行できませんでした。")
    try:
        ctx.google_test("vertex")
    except Exception as exc:  # noqa: BLE001 - 理由を画面に出す
        return _connection_error(ctx, "vertex", "vertex", exc)
    return _result(
        "vertex",
        "ok",
        f"Vertex AI に接続できました（プロジェクト {ctx.settings.gcp_project}・リージョン {ctx.settings.gcp_location}）。",
    )


# ---- Google AI Studio ----
FREE_TIER_NOTE = "無料枠では、入力した内容が Google のサービス改善（学習）に使われることがあります。社外秘の資料には注意してください。"


def check_aistudio(ctx: SetupContext) -> dict[str, Any]:
    if "aistudio" not in _selected(ctx):
        return _skip("aistudio", NOT_SELECTED)
    if not ctx.settings.aistudio_api_key:
        return _result(
            "aistudio",
            "ng",
            "Google AI Studio の API キーが入っていません。",
            detail=FREE_TIER_NOTE,
            links=["aistudio_apikey"],
            fix="Google AI Studio で API キーを作り、入力して保存してください。",
        )
    if ctx.google_test is None:
        return _result("aistudio", "warn", "接続テストを実行できませんでした。", detail=FREE_TIER_NOTE)
    try:
        ctx.google_test("aistudio")
    except Exception as exc:  # noqa: BLE001
        return _connection_error(ctx, "aistudio", "aistudio", exc)
    return _result("aistudio", "ok", "Google AI Studio に接続できました。", detail=FREE_TIER_NOTE)


# ---- この PC の中 ----
def check_llama_cpp(ctx: SetupContext) -> dict[str, Any]:
    if ctx.settings.script_backend != "local":
        return _skip("llama_cpp", NOT_SELECTED)
    from doc2video.ai.local_llm import install_help, llama_cpp_available

    if (ctx.llama_available or llama_cpp_available)():
        return _result("llama_cpp", "ok", "llama-cpp-python（この PC の中で台本を作る AI エンジン）が入っています。")
    return _result(
        "llama_cpp",
        "ng",
        "llama-cpp-python が入っていません。この PC の中での台本作成に必要です。",
        fix=install_help(),
    )


def check_local_model(ctx: SetupContext) -> dict[str, Any]:
    if ctx.settings.script_backend != "local":
        return _skip("local_model", NOT_SELECTED)
    from doc2video.ai.local_llm import DEFAULT_MODEL_FILE, LIGHT_MODEL_FILE, list_gguf, resolve_model

    dirs = ctx.settings.local_model_dirs
    model = resolve_model(dirs, ctx.settings.local_model_file)
    folders = "、".join(dirs) or "（未登録）"
    if model is None:
        return _result(
            "local_model",
            "ng",
            "台本作成の GGUF 形式 AI モデルが見つかりません。",
            detail=f"探したフォルダー: {folders}",
            links=["gemma_gguf"],
            fix=(
                f"標準のモデル {DEFAULT_MODEL_FILE}（PC のメモリが少ないときは {LIGHT_MODEL_FILE}）を、"
                "このページの「ダウンロード」（Hugging Face の unsloth）で取得するか、手元のファイルを「モデル」で指定してから"
                "再チェックしてください。"
            ),
        )
    count = len(list_gguf(dirs))
    return _result(
        "local_model", "ok", f"使うモデル: {model.name}（見つかったモデル {count} 件）", detail=str(model)
    )


def _model_memory_warning(ctx: SetupContext) -> str | None:
    """選んだモデルに対して空きメモリが足りなそうなら注意の文言。"""
    from doc2video.ai.local_llm import effective_n_ctx, memory_warning, resolve_model

    model = resolve_model(ctx.settings.local_model_dirs, ctx.settings.local_model_file)
    if model is None:
        return None
    try:
        size = model.stat().st_size
    except OSError:
        return None
    return memory_warning(size, ctx.available_memory(), effective_n_ctx(model))


def check_memory(ctx: SetupContext) -> dict[str, Any]:
    if ctx.settings.script_backend != "local":
        return _skip("memory", NOT_SELECTED)
    heavy = _model_memory_warning(ctx)
    if heavy:
        return _result(
            "memory",
            "warn",
            heavy,
            fix="読み込みは止めませんが、遅い・止まる場合は小さいモデルを選ぶか、ほかのアプリを閉じてください。",
        )
    total = ctx.total_memory()
    if total is None:
        return _result("memory", "warn", "メモリの量を確認できませんでした。8GB 以上をおすすめします。")
    gb = total / 1024**3
    if total < MIN_MEMORY_BYTES:
        return _result(
            "memory",
            "warn",
            f"メモリが少なめです（{gb:.1f}GB）。",
            fix="この PC の中での台本作成は 8GB 以上をおすすめします。遅い・止まる場合は Google の接続先を使ってください。",
        )
    return _result("memory", "ok", f"メモリ: {gb:.1f}GB")


def check_local_model_load(ctx: SetupContext) -> dict[str, Any]:
    if ctx.settings.script_backend != "local":
        return _skip("local_model_load", NOT_SELECTED)
    if ctx.llm_load_test is None:
        return _result("local_model_load", "warn", "読み込みテストを実行できませんでした。")
    try:
        name = ctx.llm_load_test()
    except Exception as exc:  # noqa: BLE001
        return _result(
            "local_model_load",
            "warn",
            "モデルを読み込めませんでした。",
            detail=str(exc)[:300],
            links=["gemma_gguf"],
            fix="ファイルが壊れていないか、GGUF 形式 AI モデルかを確認してください。",
        )
    return _result("local_model_load", "ok", f"モデルを読み込めました: {name}")


def check_voicevox(ctx: SetupContext) -> dict[str, Any]:
    if ctx.settings.tts_backend != "local":
        return _skip("voicevox", NOT_SELECTED)
    links = ["voicevox_site", "voicevox_releases"]
    if ctx.voicevox_alive is not None and ctx.voicevox_alive():
        return _result(
            "voicevox", "ok", "起動中の VOICEVOX Nemo Engine を使います。", detail=ctx.settings.voicevox_url
        )
    configured = ctx.settings.voicevox_exe
    exe = resolve_exe(configured, env=ctx.env)  # 実行時と同じく、無効なら自動検出した run.exe を使う
    # 起動テストは run.exe が無ければ「見つからない」と返す（VoicevoxEngine.ensure_running）。テストが無いときだけここで見る
    if ctx.voicevox_test is None and (not exe or not tools.is_file(Path(exe))):
        return _result(
            "voicevox",
            "ng",
            "VOICEVOX Nemo Engine の run.exe が見つかりません。",
            detail=(f"指定: {configured}\n" if configured else "") + explain_missing_exe(configured, env=ctx.env),
            links=links,
            fix="展開し直したら、自動検出を押すか run.exe の場所を入れて保存してください。"
            "エンジンを起動しておけば、そのエンジンを使います。",
        )
    if ctx.voicevox_test is None:
        return _result("voicevox", "warn", "起動テストを実行できませんでした。", detail=exe)
    try:
        count = ctx.voicevox_test()
    except Exception as exc:  # noqa: BLE001
        if not exe or not tools.is_file(Path(exe)):
            fix = (
                "展開し直したら、自動検出を押すか run.exe の場所を入れて保存してください。"
                "エンジンを起動しておけば、そのエンジンを使います。"
            )
        else:
            fix = (
                "run.exe を一度手動で起動して、エラーが出ないか・ポートが他のアプリと重なっていないかを確認してから、"
                "もう一度テストしてください。"
            )
        return _result(
            "voicevox", "ng", "VOICEVOX Nemo Engine を起動できませんでした。",
            detail=str(exc)[:300], links=links, fix=fix,
        )  # fmt: skip
    return _result("voicevox", "ok", f"VOICEVOX Nemo Engine に接続できました。声は {count} 件です。", detail=exe)


# ---- 一覧 ----
_META: dict[str, tuple[str, str, bool]] = {
    "ffmpeg": ("required", "ffmpeg / ffprobe", True),
    "font": ("required", "日本語フォント", True),
    "data_dir": ("required", "データフォルダー", True),
    "disk": ("required", "空きディスク", False),
    "gcloud": ("vertex", "Google Cloud CLI（gcloud）", False),
    "adc": ("vertex", "認証情報（ADC）", True),
    "vertex": ("vertex", "Vertex AI の接続テスト", True),
    "aistudio": ("aistudio", "AI Studio の接続テスト", True),
    "llama_cpp": ("local", "AI エンジン（llama-cpp-python）", True),
    "local_model": ("local", "台本作成の GGUF 形式 AI モデル", True),
    "memory": ("local", "メモリ", False),
    "local_model_load": ("local", "モデルの読み込みテスト（任意）", False),
    "voicevox": ("local", "音声合成（VOICEVOX Nemo Engine）", True),
}
CHECKS: dict[str, Callable[[SetupContext], dict[str, Any]]] = {
    "ffmpeg": check_ffmpeg,
    "font": check_font,
    "data_dir": check_data_dir,
    "disk": check_disk,
    "gcloud": check_gcloud,
    "adc": check_adc,
    "vertex": check_vertex,
    "aistudio": check_aistudio,
    "llama_cpp": check_llama_cpp,
    "local_model": check_local_model,
    "memory": check_memory,
    "local_model_load": check_local_model_load,
    "voicevox": check_voicevox,
}
CHECK_IDS = list(CHECKS)
OPTIONAL_IDS = {"local_model_load"}  # 時間がかかるため、ボタンを押したときだけ行う


def _run_one(ctx: SetupContext, cid: str) -> dict[str, Any]:
    try:
        result = CHECKS[cid](ctx)
    except Exception as exc:  # noqa: BLE001 - API を 500 にしない
        result = _result(cid, "ng", "チェック中にエラーが起きました。", detail=f"{type(exc).__name__}: {exc}"[:300])
    # API キーは結果のどこにも出さない
    secret = ctx.settings.aistudio_api_key
    if secret:
        for key in ("message", "detail", "fix"):
            result[key] = _redact(result[key], secret)
    return result


def run_checks(ctx: SetupContext, only: str | None = None) -> list[dict[str, Any]]:
    if only is not None:
        if only not in CHECKS:
            raise InputError(f"チェックの項目が正しくありません: {only}")
        return [_run_one(ctx, only)]
    return [_run_one(ctx, cid) for cid in CHECK_IDS if cid not in OPTIONAL_IDS]


def can_complete(results: list[dict[str, Any]]) -> bool:
    """必須の項目がすべて OK（選んでいない接続先は skip）なら完了できる。"""
    return all(r["status"] in ("ok", "skip") for r in results if r.get("required"))
