"""FastAPI アプリ（API と画面）。起動: `uvicorn doc2video.app:app`"""

from __future__ import annotations

import io
import logging
import math
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

from doc2video import logfile, paths, setup_checks, tools, winapi
from doc2video import settings_store as settings_store_module
from doc2video.ai.client import describe_error, list_models
from doc2video.ai.local_llm import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_N_CTX,
    effective_n_ctx,
    install_help,
    list_gguf,
    llama_cpp_available,
    memory_warning,
    required_memory_bytes,
    resolve_model,
)
from doc2video.ai.providers import BACKEND_LABELS, Providers
from doc2video.ai.script import (
    CHAPTER_TITLE_CHARS,
    LOCAL_PROMPT_OVERHEAD_TOKENS,
    LOCAL_TOKENS_PER_CHAR,
    Card,
    auto_max_minutes,
    one_line,
)
from doc2video.ai.tts import SAMPLE_TEXT, SPEEDS
from doc2video.ai.voicevox import default_exe, explain_missing_exe
from doc2video.config import Settings, load_settings
from doc2video.errors import AIError, ConflictError, InputError
from doc2video.formatting import format_elapsed, format_length
from doc2video.ingest.pdf import MAX_PDF_BYTES, inspect_pdf
from doc2video.ingest.text import (
    MARKDOWN_SUFFIXES,
    MAX_TEXT_CHARS,
    MAX_TEXT_FILE_BYTES,
    TEXT_FILE_SUFFIXES,
    decode_text_file,
    markdown_to_plain,
    narration_from_subtitle,
    validate_text,
)
from doc2video.jobs import JobRunner
from doc2video.media import (
    AUDIO_SUFFIXES,
    IMAGE_SUFFIXES,
    MAX_AUDIO_BYTES,
    MAX_IMAGE_BYTES,
    MAX_VIDEO_BYTES,
    media_kind,
    probe_audio,
    probe_video,
    validate_image,
    video_thumbnail,
)
from doc2video.model_download import MODEL_CATALOG, ModelDownloader
from doc2video.model_download import find_entry as find_model_entry
from doc2video.pipeline import (
    DERIVED_SOURCES,
    SCRIPT_FORMATS,
    auto_toc_narration,
    length_warning,
    plan_tts,
    project_view,
    reindex,
    remove_unreferenced_files,
    render_cover_scene,
    render_scene_card,
    render_toc_scene,
    run_rendering,
    run_scripting,
    scene_image_name,
    script_document,
    settings_store_for,
)
from doc2video.project import (
    DEFAULT_SILENT_SEC,
    EDITABLE_STATUSES,
    MAX_SILENT_SEC,
    MIN_SILENT_SEC,
    RUNNING_STATUSES,
    Progress,
    Project,
    ProjectInput,
    ProjectStore,
    Scene,
    Voice,
    new_id,
    output_filename,
    safe_filename_part,
    tts_cache_key,
)
from doc2video.render.card import (
    find_font,
    fit_image,
    list_japanese_fonts,
    normalize_cover_text,
    render_cover,
)
from doc2video.render.compose import ffmpeg_available, render_subtitle_preview
from doc2video.settings_store import BACKUP_MAX_BYTES, SCENE_GAP_MAX_SEC, AppSettings, public_settings
from doc2video.version import app_version, pep440_to_semver

logger = logging.getLogger("doc2video")


def _setup_logging() -> None:
    """doc2video のログ（INFO 以上）をサーバーの画面に出す。uvicorn は自分のログしか設定しないため。"""
    if logger.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


_setup_logging()

STATIC_DIR = Path(__file__).resolve().parent / "static"
BRAND_ASSETS = frozenset({"fukuei-logo-128.png", "fukuei-logo-256.png"})  # /assets/ で配信してよい画像


def _assets_dir() -> Path:
    """画像の置き場所（インストール版は PyInstaller の展開先、開発時はリポジトリの assets/）。"""
    return paths.bundled_assets_dir()


KINDS = ("text", "script", "pdf")
SCRIPT_MODES = ("verbatim", "rewrite")
MIN_MINUTES, MAX_MINUTES = 1, 10
UPLOAD_CHUNK_BYTES = 1024 * 1024
AUTO_MINUTES = "auto"  # 目標の尺の「おまかせ」
MINUTES_ERROR = "目標の尺は 1〜10 分の整数か「おまかせ」で指定してください。"
# 設定の BGM の Content-Type（Windows のレジストリの関連付けに左右されないよう、拡張子から決める）
AUDIO_MEDIA_TYPES = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
}
# 「開く…」のファイル選択ダイアログで選べるファイルの種類
DIALOG_KINDS = {
    "gguf": ("GGUF 形式 AI モデルを選ぶ", [("GGUF 形式 AI モデル", "*.gguf")]),
    "voicevox_exe": ("VOICEVOX Nemo Engine の run.exe を選ぶ", [("run.exe", "run.exe"), ("プログラム", "*.exe")]),
    # フォルダーを選ぶダイアログの代わりに ffmpeg.exe を選んでもらい、画面がそのフォルダーを入れる
    "ffmpeg": ("ffmpeg の bin フォルダーにある ffmpeg.exe を選ぶ", [("ffmpeg.exe", "ffmpeg.exe"), ("プログラム", "*.exe")]),
}
STARTED_AT = time.time()  # サーバーを起動した時刻（UNIX 時刻）


class SceneEdit(BaseModel):
    index: int
    narration: str
    card: Card | None = None
    silent_sec: float | None = None
    # 字幕表示用原稿。None（省略を含む）はアナウンス原稿と連動、文字列は別々に保つ（空なら字幕なし）
    subtitle: str | None = None
    # アナウンス原稿を字幕表示用原稿に連動させるか。省略は今のまま（古い画面）。連動中の narration は無視して字幕から作る
    narration_linked: bool | None = None
    # ナレーションの前・読み終わった後の間（秒）。null は設定の既定。項目を送らなければ今の値のまま
    lead_sec: float | None = None
    tail_sec: float | None = None
    # 目次・章の始めのシーンの章の名前（全シーンで同じ。数は変えられない）。省略は今のまま
    chapters: list[str] | None = None


def _normalize_subtitle(text: str | None) -> str | None:
    if text is None:
        return None
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return "\n".join(lines).strip("\n") if any(line.strip() for line in lines) else ""


class ScenesUpdate(BaseModel):
    scenes: list[SceneEdit]
    voice: str | None = None  # 声を選び直すとき（今の音声合成の接続先の声）
    speed: str | None = None
    bgm: bool | None = None  # BGM を入れるか（送らなければ今のまま）


class TTSPlanScene(BaseModel):
    index: int
    narration: str


class TTSPlanRequest(BaseModel):
    scenes: list[TTSPlanScene] | None = None
    voice: str | None = None
    speed: str | None = None


class ScenesDelete(BaseModel):
    indices: list[int]


class SceneDuplicate(BaseModel):
    index: int


class SceneMove(BaseModel):
    index: int
    to: int  # 移動後の番号（0 〜 シーン数 - 1）


class ModelDownloadRequest(BaseModel):
    key: str


class RescriptRequest(BaseModel):
    # 整数（分）か "auto"（おまかせ）。省略すると今の尺のまま。値の検査は parse_minutes（日本語の 400）に任せる
    target_minutes: Any = None


class OpenFileRequest(BaseModel):
    kind: str = "gguf"


def dialog_initial_dir(kind: str, st: AppSettings) -> str | None:
    """ファイル選択ダイアログを最初に開くフォルダー。今の設定の場所（なければ既定の場所）。見つからなければ None。"""
    if kind == "gguf":
        if st.local_model_file:
            return str(Path(st.local_model_file).parent)
        return st.local_model_dirs[0] if st.local_model_dirs else None
    if kind == "voicevox_exe":
        exe = st.voicevox_exe or default_exe()
        candidate = Path(exe).parent if exe else None
    elif kind == "ffmpeg":
        candidate = Path(st.ffmpeg_dir) if st.ffmpeg_dir else None
    else:
        return None
    return str(candidate) if candidate is not None and tools.is_dir(candidate) else None


def require_json(request: Request) -> None:
    """OS の画面（ダイアログ・エクスプローラー）を開く API は、JSON の要求だけを受け付ける。

    JSON の POST はブラウザがほかのサイトから送るときに事前確認（CORS のプリフライト）が必要になり、
    許可していないので、ほかのサイトのページから勝手にダイアログを開かれない。
    """
    if not request.headers.get("content-type", "").lower().startswith("application/json"):
        raise HTTPException(status_code=415, detail="Content-Type: application/json で送ってください。")


def clear_render_timings(project: Project) -> None:
    """動画が使えなくなった（原稿を直した）ときは、動画生成にかかった時間の記録も消す。"""
    project.timings.render_started_at = None
    project.timings.render_finished_at = None


def parse_minutes(value: Any) -> int | None:
    """目標の尺。"auto" はおまかせ（None）。1〜10 の整数でなければ InputError。"""
    if isinstance(value, str):
        value = value.strip()
        if value.lower() == AUTO_MINUTES:
            return None
    if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
        raise InputError(MINUTES_ERROR)
    try:
        minutes = int(value)
    except (TypeError, ValueError):
        raise InputError(MINUTES_ERROR) from None
    if not MIN_MINUTES <= minutes <= MAX_MINUTES:
        raise InputError(MINUTES_ERROR)
    return minutes


def _check_scene_gap(value: float | None) -> float | None:
    """シーンの前後の間（秒）。None は設定の既定。0〜10 秒・0.1 秒単位に丸める。"""
    if value is None:
        return None
    if not math.isfinite(value) or not 0 <= value <= SCENE_GAP_MAX_SEC:
        raise InputError(f"ナレーションの前・読み終わった後の間は 0〜{SCENE_GAP_MAX_SEC:g} 秒で指定してください。")
    return round(value, 1)


def _check_silent_sec(value: float) -> float:
    if not MIN_SILENT_SEC <= value <= MAX_SILENT_SEC:
        raise InputError(
            f"原稿が空のときの秒数は {MIN_SILENT_SEC:g}〜{MAX_SILENT_SEC:g} 秒で指定してください。"
        )
    return float(value)


def _copy_scene_file(pdir: Path, source_rel: str, dest_rel: str) -> Path:
    """シーンの画像・素材を別名でコピーする（複製したシーンが元のファイルの削除に巻き込まれないように）。"""
    root = pdir.resolve()
    source = (pdir / source_rel).resolve()
    dest = (pdir / dest_rel).resolve()
    if not (source.is_relative_to(root) and dest.is_relative_to(root)) or not source.is_file():
        raise ConflictError("シーンのファイルが見つかりません。画面を再読み込みしてください。")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)
    return dest


def _font_ok(settings: Settings) -> tuple[bool, str | None]:
    try:
        return True, str(find_font(settings.font_path))
    except FileNotFoundError as exc:
        return False, str(exc)


MAX_ILLUSTRATION_PIXELS = 50_000_000  # 表紙のイラストの画素数の上限（展開で大量のメモリを使わないため）


def create_app(
    settings: Settings | None = None,
    client_factory: Callable[[], Any] | None = None,
    run_sync: bool = False,
    providers: Providers | None = None,
    file_logging: bool | None = None,
    model_downloader: ModelDownloader | None = None,
) -> FastAPI:
    """アプリを作る。client_factory（テスト用）を渡すと、Google のどの接続先でもそのクライアントを使う。

    file_logging: 起動時に動作ログのファイル（logs/<起動日時>.log）を用意するか。省略すると、設定を渡さずに作ったとき
    （＝ `uvicorn doc2video.app:app` で動かす実際のサーバー）だけ用意する。テストの create_app(settings=...) では書かない。
    """
    if file_logging is None:
        file_logging = settings is None
    settings = settings or load_settings()
    settings_store = settings_store_for(settings)

    def projects_root(app_settings: AppSettings) -> Path:
        """作った動画の保存先。設定の projects_dir、空なら既定（settings.data_dir。D2V_DATA_DIR で変更可）。"""
        return Path(app_settings.projects_dir) if app_settings.projects_dir else Path(settings.data_dir)

    store = ProjectStore(projects_root(settings_store.load()))
    jobs = JobRunner(sync=run_sync)
    downloader = model_downloader or ModelDownloader()
    if providers is None:
        factory = (lambda _backend: client_factory()) if client_factory is not None else None
        providers = Providers(settings_store.load, client_factory=factory)
    ai = providers
    tools.configure(settings_store.load().ffmpeg_dir)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if file_logging:
            # インストール版（desktop.py）はサーバーより先に用意しているので、二重には作らない
            log_path = logfile.setup_file_logging(paths.logs_dir())
            if log_path is not None:
                logger.info("動作ログ: %s", log_path)
        # 既定の保存先は、まだ1本も作っていなければ無いのがふつうなので、設定で指定したときだけ知らせる
        if settings_store.load().projects_dir and not store.root.is_dir():
            logger.warning(
                "作った動画の保存先が見つかりません（外付けのドライブを外した・フォルダーを消したなど）。"
                "一覧は空になり、新しく作るときにフォルダーを作り直します: %s",
                store.root,
            )
        recovered = store.recover_interrupted()
        if recovered:
            logger.warning("中断されたプロジェクト %d 件を failed に戻しました", recovered)
        ok, font = _font_ok(settings)
        if not ok:
            logger.error("日本語フォントが見つかりません: %s", font)
        if not ffmpeg_available():
            logger.error(tools.MISSING_HELP)
        # フォント一覧の作成は数秒かかるので、起動時に裏で済ませておく（設定画面をすぐ開けるように）
        threading.Thread(target=list_japanese_fonts, name="font-scan", daemon=True).start()
        app_settings = settings_store.load()
        logger.info(
            "AI の接続先: 台本作成 = %s（%s）/ 音声合成 = %s（%s）",
            app_settings.script_backend,
            app_settings.text_model if app_settings.script_backend != "local" else "GGUF",
            app_settings.tts_backend,
            app_settings.tts_model if app_settings.tts_backend != "local" else "VOICEVOX Nemo",
        )
        try:
            yield
        finally:
            ai.close()

    app = FastAPI(title="doc2Video", lifespan=lifespan)
    app.state.settings = settings
    app.state.store = store
    app.state.jobs = jobs
    app.state.settings_store = settings_store
    app.state.providers = ai

    def _effective_bgm() -> Path | None:
        """設定の BGM、なければ標準の BGM のファイル（どちらも無ければ None）。"""
        return settings_store_module.effective_bgm_path(settings_store, settings_store.load())

    @app.exception_handler(InputError)
    async def _input_error(_: Request, exc: InputError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(ConflictError)
    async def _conflict_error(_: Request, exc: ConflictError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    def load(project_id: str) -> Project:
        try:
            return store.load(project_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="プロジェクトが見つかりません。") from None

    def ensure_not_running(project: Project) -> None:
        if project.status in RUNNING_STATUSES or jobs.busy_project_id == project.id:
            raise ConflictError("このプロジェクトは処理中です。終わってから操作してください。")

    def ensure_tools() -> None:
        ok, message = _font_ok(settings)
        if not ok:
            raise HTTPException(status_code=503, detail=message)
        if not ffmpeg_available():
            raise HTTPException(
                status_code=503,
                detail="ffmpeg が見つかりません。ffmpeg をインストールして PATH を通してください。",
            )

    # project.json の読み込み → 変更 → 保存と、ジョブ開始時の状態変更を直列にするロック
    # （別タブからの同時操作で、実行中の状態を古い内容で上書きしないため）
    edit_lock = threading.RLock()

    def start_job(
        project: Project,
        status: str,
        step: str,
        run: Callable[[Project], None],
        prepare: Callable[[Project], None] | None = None,
    ) -> None:
        """状態を先に「実行中」にしてからジョブを始める（直後の GET で古い状態が返らないように）。

        prepare はジョブ開始前に project を変更する処理。開始できなかった（409）ときは変更ごと元に戻す。
        run には始める前の project を渡す（中止したときにその状態へ戻すため）。
        """
        with edit_lock:
            previous = project.model_copy(deep=True)
            if prepare is not None:
                prepare(project)
            project.status = status
            project.error = None
            project.cancelled = False
            project.progress = Progress(step=step, done=0, total=1)
            project.job_started_at = time.time()
            store.save(project)
            try:
                jobs.start(project.id, lambda: run(previous))
            except ConflictError:
                store.save(previous)
                raise

    def start_scripting(project: Project, prepare: Callable[[Project], None] | None = None) -> None:
        start_job(
            project,
            "scripting",
            "原稿を作成しています",
            lambda before: run_scripting(store, project.id, ai.script, settings, before=before),
            prepare,
        )

    def start_rendering(project: Project) -> None:
        start_job(
            project,
            "rendering",
            "動画を生成する準備をしています",
            lambda before: run_rendering(store, project.id, ai.tts, settings, before=before),
        )

    # ---- 画面 ----
    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        # 更新後に古い画面がブラウザのキャッシュから出ないよう、毎回サーバーに確認させる
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/assets/{name}", include_in_schema=False)
    def asset_image(name: str) -> FileResponse:
        """画面に出す福栄ラボのロゴ。許可した名前だけを返す（パスの指定は受け付けない）。"""
        if name not in BRAND_ASSETS:
            raise HTTPException(status_code=404, detail="見つかりません")
        path = _assets_dir() / name
        if not path.is_file():
            raise HTTPException(status_code=404, detail="見つかりません")
        return FileResponse(path, headers={"Cache-Control": "public, max-age=3600"})

    @app.get("/setup", include_in_schema=False)
    def setup_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "setup.html", headers={"Cache-Control": "no-cache"})

    # ---- API ----
    def tts_or_502() -> Any:
        try:
            return ai.tts()
        except AIError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    def find_voice(provider: Any, name: str) -> dict[str, str] | None:
        try:
            return next((v for v in provider.list_voices() if v["name"] == name), None)
        except AIError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/api/_desktop/show")
    def desktop_show(request: Request) -> dict[str, Any]:
        """2つ目に起動された doc2Video から呼ばれ、専用ウィンドウを前面に出す（インストール版のみ）。

        ウィンドウを持たない動作（ブラウザ・開発時）では shown=False を返し、呼んだ側がブラウザで開く。
        """
        require_json(request)
        host = request.client.host if request.client else ""
        if host not in ("127.0.0.1", "::1"):
            raise HTTPException(status_code=403, detail="この PC からのみ使えます。")
        show = getattr(app.state, "desktop_show", None)
        if show is None:
            return {"shown": False}
        try:
            return {"shown": bool(show())}
        except Exception:  # noqa: BLE001 - 前面にできなければブラウザで開かせる
            logger.warning("ウィンドウを前面に出せませんでした", exc_info=True)
            return {"shown": False}

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        font_ok, font = _font_ok(settings)
        st = settings_store.load()
        local_model = (
            resolve_model(st.local_model_dirs, st.local_model_file) if st.script_backend == "local" else None
        )
        local_n_ctx = (
            effective_n_ctx(local_model)
            if local_model
            else (DEFAULT_N_CTX if st.script_backend == "local" else None)
        )
        return {
            "status": "ok",
            # インストール版の起動処理（desktop.py）が、ポートで動いているのが doc2Video か見分けるのに使う
            "app": "doc2Video",
            "backend": st.script_backend,
            "script_backend": st.script_backend,
            "tts_backend": st.tts_backend,
            "text_model": local_model.name
            if local_model
            else (st.text_model if st.script_backend != "local" else "（モデルなし）"),
            "tts_model": st.tts_model if st.tts_backend != "local" else "VOICEVOX Nemo",
            # 「おまかせ」の上限（分）。ローカルの台本作成は、選んだモデルの扱える量に収まる長さにする
            "auto_max_minutes": auto_max_minutes(st.script_backend, n_ctx=local_n_ctx, cpm=st.chars_per_minute),
            "chars_per_minute": st.chars_per_minute,
            # ローカルのとき、画面が本文の字数から上限の目安を出すための値（それ以外は None）
            "local_budget": {
                "max_tokens": DEFAULT_MAX_TOKENS,
                "n_ctx": local_n_ctx,
                "tokens_per_char": LOCAL_TOKENS_PER_CHAR,
                "overhead_tokens": LOCAL_PROMPT_OVERHEAD_TOKENS,
            }
            if local_n_ctx is not None
            else None,
            # この PC の中で台本を作る llama-cpp-python が入っているか。入力画面が、原稿作成の前に警告を出すのに使う
            "local_llm_available": llama_cpp_available(),
            "local_llm_help": install_help(),
            "ffmpeg": ffmpeg_available(),
            "font": font_ok,
            "font_path": font if font_ok else None,
            "busy": jobs.busy(),
            # 起動用のショートカット（scripts/launch.ps1）が、古いコードのまま動いているサーバーを見分けるのに使う
            "version": app_version(),
            "started_at": STARTED_AT,
        }

    @app.get("/api/voices")
    def voices() -> list[dict[str, str]]:
        provider = tts_or_502()
        try:
            return provider.list_voices()
        except AIError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/api/voices/default")
    def default_voice() -> dict[str, str]:
        provider = tts_or_502()
        try:
            return {"name": provider.default_voice(), "engine": provider.engine}
        except AIError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    sample_lock = threading.Lock()

    @app.get("/api/voices/{name}/sample")
    def voice_sample(name: str, speed: str = "normal") -> Response:
        if speed not in SPEEDS:
            raise InputError("話す速さは slow / normal / fast のいずれかです。")
        provider = tts_or_502()
        if find_voice(provider, name) is None:
            raise HTTPException(status_code=404, detail="その声はありません。")
        cache = settings.data_dir.parent / "voice_samples"
        path = cache / f"{tts_cache_key(SAMPLE_TEXT, name, speed, provider.cache_model())}.wav"
        with sample_lock:
            if not path.is_file():
                try:
                    wav = provider.synthesize(SAMPLE_TEXT, name, speed)
                except AIError as exc:
                    raise HTTPException(status_code=502, detail=f"試聴音声を作れませんでした: {exc}") from exc
                cache.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(wav)
                tmp.replace(path)
        return Response(content=path.read_bytes(), media_type="audio/wav")

    @app.post("/api/projects")
    async def create_project(
        kind: str = Form(...),
        text: str | None = Form(None),
        file: UploadFile | None = File(None),
        script_mode: str | None = Form(None),
        target_minutes: str = Form("3"),
        voice: str = Form("Kore"),
        speed: str = Form("normal"),
        bgm: str = Form("false"),
        bgm_file: UploadFile | None = File(None),
        cover: str = Form("false"),
        ending: str = Form("false"),
        toc: str = Form("false"),
        source_name: str | None = Form(None),
    ) -> dict[str, Any]:
        if kind not in KINDS:
            raise InputError("入力の種類は 文章 / 台本 / PDF のいずれかを選んでください。")
        minutes = parse_minutes(target_minutes)
        if speed not in SPEEDS:
            raise InputError("話す速さは ゆっくり / 普通 / 速め から選んでください。")
        tts_provider = await run_in_threadpool(tts_or_502)
        voice_info = await run_in_threadpool(find_voice, tts_provider, voice)
        if voice_info is None:
            raise InputError(f"今の音声合成の接続先にない声です: {voice}。声を選び直してください。")
        mode: str | None = None
        if kind == "script":
            mode = script_mode or "verbatim"
            if mode not in SCRIPT_MODES:
                raise InputError("台本の扱いは「そのまま読む」か「AI が書き直す」を選んでください。")

        pdf_data: bytes | None = None
        body: str | None = None
        if kind == "pdf":
            if file is None:
                raise InputError("PDF ファイルを選んでください。")
            pdf_data = await file.read(MAX_PDF_BYTES + 1)
            if not pdf_data:
                raise InputError("PDF ファイルが空です。")
            inspect_pdf(pdf_data)
            title = Path(file.filename or "PDF").stem[:60] or "PDF"
            origin = Path(file.filename or "").stem
        else:
            body = validate_text(text)
            # 本文欄に読み込んだ TXT / MD の名前（画面が送る。入力・貼り付けた本文は空）
            origin = Path(source_name or "").stem
            first_line = body.splitlines()[0].strip()
            title = first_line[:30] + ("…" if len(first_line) > 30 else "")

        use_bgm = _truthy(bgm)
        bgm_data: bytes | None = None
        bgm_suffix = ""
        if use_bgm:
            if bgm_file is not None and bgm_file.filename:
                bgm_suffix, bgm_data = await _read_bgm_upload(bgm_file)
            elif _effective_bgm() is None:
                raise InputError(BGM_MISSING_MESSAGE)

        if jobs.busy():
            raise ConflictError("別の生成処理が実行中です。終わってからもう一度実行してください。")

        pid = new_id()
        source_file = "source.pdf" if kind == "pdf" else "source.txt"
        project = Project(
            id=pid,
            title=title,
            created_at=datetime.now(UTC).isoformat(),
            input=ProjectInput(
                kind=kind,
                script_mode=mode,
                target_minutes=minutes,
                source_file=source_file,
                bgm=use_bgm,
                cover=_truthy(cover),
                ending=_truthy(ending),
                toc=_truthy(toc),
                source_name=safe_filename_part(origin) or None,
            ),
            voice=Voice(name=voice, speed=speed, engine=tts_provider.engine, label=voice_info["label"]),
        )
        pdir = store.dir(pid)
        try:
            pdir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise InputError(
                f"作った動画の保存先にフォルダーを作れません: {store.root}（{exc.strerror or exc}）。"
                "設定の「保存先・情報」で保存先を確かめてください。"
            ) from None
        if pdf_data is not None:
            (pdir / source_file).write_bytes(pdf_data)
        else:
            (pdir / source_file).write_text(body or "", encoding="utf-8")
        if bgm_data is not None:
            bgm_rel = f"bgm{bgm_suffix}"
            try:
                (pdir / bgm_rel).write_bytes(bgm_data)
                probe_audio(pdir / bgm_rel)
            except Exception:
                shutil.rmtree(pdir, ignore_errors=True)
                raise
            project.input.bgm_file = bgm_rel
        # 資料を書いている間に保存先が切り替わっていたら、別々のフォルダーに分かれないよう作り直してもらう。
        # 保存先の切り替えも edit_lock の中で行うので、ここから原稿作成の開始までは切り替わらない
        with edit_lock:
            if store.dir(pid) != pdir:
                shutil.rmtree(pdir, ignore_errors=True)
                raise ConflictError("作っている間に保存先が変わりました。もう一度「原稿を作る」を押してください。")
            store.create(project)
            try:
                start_scripting(project)
            except ConflictError:
                # 直前に別のジョブが始まった場合は、作ったばかりのプロジェクトを残さない
                shutil.rmtree(pdir, ignore_errors=True)
                raise
        return {"id": pid}

    def _video_info(p: Project) -> dict[str, Any]:
        """一覧の「大きさ」と右クリックの「パスをコピー」（完成した動画があれば MP4、なければ保存フォルダー）。"""
        pdir = store.dir(p.id)
        video = pdir / p.output_file if p.status == "done" and p.output_file else None
        try:
            size = video.stat().st_size if video is not None and video.is_file() else None
        except OSError:
            size = None
        # 開発時はデータの置き場所が相対パス（data/）なので、貼り付けて使える絶対パスにする
        return {"video_bytes": size, "copy_path": str((video if size is not None else pdir).resolve())}

    @app.get("/api/projects")
    def list_projects() -> list[dict[str, Any]]:
        return [
            {
                "id": p.id,
                "title": p.title,
                "created_at": p.created_at,
                "status": p.status,
                "cancelled": p.cancelled,
                "kind": p.input.kind,
                **_length_info(p),
                **_video_info(p),
                "script_seconds": p.timings.script_seconds,
                "render_seconds": p.timings.render_seconds,
                "script_time_label": _elapsed_label(p.timings.script_seconds),
                "render_time_label": _elapsed_label(p.timings.render_seconds),
            }
            for p in store.list()
        ]

    @app.delete("/api/projects/{project_id}")
    def delete_project(project_id: str) -> dict[str, Any]:
        with edit_lock:
            project = load(project_id)
            ensure_not_running(project)
            pdir = store.dir(project_id)
            trash = pdir.with_name(f".deleted_{project_id}")
            try:
                # 先にフォルダー名を変えてから消す。使用中のファイルがあると名前を変えられないので、
                # その場合は何も消さずに知らせる（中途半端に消えたプロジェクトを残さない）
                os.replace(pdir, trash)
            except OSError:
                raise ConflictError(
                    "動画などのファイルが他のアプリで開かれているため削除できません。閉じてからもう一度お試しください。"
                ) from None
            shutil.rmtree(trash, ignore_errors=True)
        return {"id": project_id}

    @app.post("/api/projects/{project_id}/cancel")
    def cancel_job(project_id: str, request: Request) -> dict[str, Any]:
        """実行中の原稿作成・動画生成の中止を頼む。止まると、ジョブを始める前の状態に戻る。

        AI の1回の呼び出し（Google・VOICEVOX Nemo）は途中で止められないので、その応答を待ってから止まる。
        """
        require_json(request)
        load(project_id)
        if not jobs.cancel(project_id):
            raise ConflictError("この動画は今、原稿作成も動画生成もしていません。")
        return {"id": project_id, "cancelling": True}

    @app.post("/api/projects/{project_id}/copy")
    def copy_project(project_id: str) -> dict[str, Any]:
        """シーン・素材・完成動画を含めて複製する。作業用ファイル（work）は複製しない。"""
        with edit_lock:
            project = load(project_id)
            ensure_not_running(project)
            new = new_id()
            # project.json とそのバックアップは複製せず、新しい ID で書き直す（元の ID のバックアップを残さない）
            shutil.copytree(
                store.dir(project_id),
                store.dir(new),
                ignore=shutil.ignore_patterns("work", "*.tmp", "project.json", "project.json.bak"),
            )
            copy = project.model_copy(deep=True)
            copy.id = new
            copy.title = f"{project.title}（コピー）"
            copy.created_at = datetime.now(UTC).isoformat()
            store.save(copy)
        return {"id": new}

    @app.post("/api/projects/{project_id}/open-folder")
    def open_project_folder(project_id: str, request: Request) -> dict[str, Any]:
        """プロジェクトの保存フォルダーをエクスプローラーで開く。"""
        require_json(request)
        load(project_id)
        pdir = store.dir(project_id)
        if not pdir.is_dir():
            raise HTTPException(status_code=404, detail="保存フォルダーが見つかりません。")
        try:
            winapi.open_folder(pdir)
        except OSError as exc:
            logger.warning("保存フォルダーを開けませんでした: %s（%s）", pdir, exc)
            raise HTTPException(
                status_code=500,
                detail=f"保存フォルダーを開けませんでした（{exc}）。エクスプローラーで次の場所を開いてください:\n{pdir}",
            ) from exc
        return {"path": str(pdir)}

    @app.post("/api/projects/{project_id}/tts-plan")
    def tts_plan(project_id: str, body: TTSPlanRequest | None = None) -> dict[str, Any]:
        """動画生成で作り直す音声の見込み。body を渡すと保存前の原稿・声・速さで数える（保存はしない）。"""
        project = load(project_id)
        if body is not None:
            narrations = {e.index: e.narration.strip() for e in body.scenes or []}
            for scene in project.scenes:
                if scene.index in narrations:
                    scene.narration = narrations[scene.index]
            if body.voice:
                project.voice.name = body.voice
            if body.speed:
                project.voice.speed = body.speed
        plan = plan_tts(project, store.dir(project_id), tts_or_502().cache_model())
        return {"synth": plan.synth, "reused": plan.reused, "scenes": plan.scenes}

    @app.post("/api/text/plain")
    async def text_plain(file: UploadFile = File(...)) -> dict[str, Any]:
        """本文欄に読み込む TXT / MD ファイルを文字にする（MD は記号を取り除く）。"""
        name = file.filename or ""
        suffix = Path(name).suffix.lower()
        if suffix not in TEXT_FILE_SUFFIXES:
            raise InputError("読み込めるのは TXT か MD（Markdown）のファイルです。")
        data = await _read_upload(file, MAX_TEXT_FILE_BYTES)
        text, encoding = decode_text_file(data)
        is_md = suffix in MARKDOWN_SUFFIXES
        if is_md:
            text = markdown_to_plain(text)
        text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not text:
            raise InputError("ファイルに文字がありません。")
        if len(text) > MAX_TEXT_CHARS:
            raise InputError(
                f"ファイルの文字数（{len(text):,} 字）が多すぎます。{MAX_TEXT_CHARS:,} 字以内のファイルにしてください。"
            )
        return {"text": text, "chars": len(text), "encoding": encoding, "markdown": is_md}

    @app.get("/api/projects/{project_id}")
    def get_project(project_id: str) -> dict[str, Any]:
        return project_view(load(project_id), settings_store.load())

    @app.put("/api/projects/{project_id}/scenes")
    def save_scenes(project_id: str, update: ScenesUpdate) -> dict[str, Any]:
        with edit_lock:
            return _save_scenes(project_id, update)

    def _save_scenes(project_id: str, update: ScenesUpdate) -> dict[str, Any]:
        project = load(project_id)
        ensure_not_running(project)
        if project.status not in EDITABLE_STATUSES:
            raise ConflictError("今は原稿を保存できません。原稿の生成が終わるまでお待ちください。")
        if sorted(e.index for e in update.scenes) != [s.index for s in project.scenes]:
            raise InputError("シーンの数が合いません。画面を再読み込みしてください。")
        edits = {e.index: e for e in update.scenes}
        font_path = None
        changed = False
        # 保存後に「入れる」になるなら、使える BGM（この動画のファイルか設定の BGM）が要る
        want_bgm = project.input.bgm if update.bgm is None else update.bgm
        if want_bgm and not _bgm_source_exists(project):
            raise InputError(BGM_MISSING_MESSAGE)
        # BGM は動画の生成時にだけ使うので、changed にしない（完成済みの動画を作り直し待ちにしない）
        project.input.bgm = want_bgm
        if update.speed is not None and update.speed != project.voice.speed:
            if update.speed not in SPEEDS:
                raise InputError("話す速さは ゆっくり / 普通 / 速め から選んでください。")
            project.voice.speed = update.speed
            changed = True
        if update.voice is not None and update.voice != project.voice.name:
            provider = tts_or_502()
            info = find_voice(provider, update.voice)
            if info is None:
                raise InputError(
                    f"今の音声合成の接続先にない声です: {update.voice}。声を選び直してください。"
                )
            project.voice.name = update.voice
            project.voice.label = info["label"]
            project.voice.engine = provider.engine
            changed = True
        # 章の名前の検査は、シーンを書き換える前にまとめて行う（断るときに画像だけ新しくならないように）
        renamed: list[list[str]] = []
        for scene in project.scenes:
            edit = edits[scene.index]
            if scene.source in DERIVED_SOURCES and edit.chapters is not None:
                names = [one_line(c)[:CHAPTER_TITLE_CHARS] for c in edit.chapters]
                if len(names) != len(scene.chapters):
                    raise InputError("章の数は変えられません。章を作り直すときは、原稿を作り直してください。")
                if names != scene.chapters and names not in renamed:
                    renamed.append(names)
        if len(renamed) > 1:
            raise InputError("目次と章の始めの欄で、違う章の名前が入っています。1 つの欄だけを直してください。")
        new_chapters = renamed[0] if renamed else None
        for scene in project.scenes:
            edit = edits[scene.index]
            # subtitle を送ってこない（古い画面など）ときは、直した字幕を消さないよう今の値を保つ
            subtitle = (
                _normalize_subtitle(edit.subtitle) if "subtitle" in edit.model_fields_set else scene.subtitle
            )
            if subtitle != scene.subtitle:
                scene.subtitle = subtitle
                changed = True
            linked = scene.narration_linked if edit.narration_linked is None else edit.narration_linked
            if subtitle is None:
                linked = False  # 字幕が連動（自動）のシーンでは、アナウンス原稿を字幕から作れない
            if linked != scene.narration_linked:
                scene.narration_linked = linked  # 連動の印だけの変更は動画に影響しないので changed にしない
            # 連動中は、字幕から作ったアナウンス原稿を確定値にする（音声の再利用の判定もこの値で行う）
            narration = narration_from_subtitle(subtitle) if linked else edit.narration.strip()
            if narration != scene.narration:
                scene.narration = narration
                changed = True
            if edit.silent_sec is not None:
                silent = _check_silent_sec(edit.silent_sec)
                if silent != scene.silent_sec:
                    scene.silent_sec = silent
                    changed = True
            for key in ("lead_sec", "tail_sec"):
                if key in edit.model_fields_set:
                    gap = _check_scene_gap(getattr(edit, key))
                    if gap != getattr(scene, key):
                        setattr(scene, key, gap)
                        changed = True
            if project.input.kind != "pdf" and scene.source == "generated" and edit.card is not None:
                card = Card(
                    title=edit.card.title.strip(),
                    bullets=[b.strip() for b in edit.card.bullets if b.strip()][:3],
                )
                if card != scene.card:
                    scene.card = card
                    font_path = font_path or find_font(settings.font_path)
                    render_scene_card(store, project, scene, font_path)
                    changed = True
            if scene.source in ("cover", "ending") and edit.card is not None:
                # 表紙のタイトル・サブタイトルは、利用者が入れた改行を保つ（3 行まで）
                subtitles = [normalize_cover_text(b) for b in edit.card.bullets]
                card = Card(
                    title=normalize_cover_text(edit.card.title),
                    bullets=[b for b in subtitles if b][:1] if scene.source == "cover" else [],
                )
                if card != scene.card:
                    scene.card = card
                    render_cover_scene(store, project, scene, settings)
                    changed = True
        if new_chapters is not None:
            # 章の名前を直したら、全部の目次・章の始めの画像を描き直す。読み上げる文は、利用者が直していなければ
            # （前の名前から自動で作った文のままなら）新しい名前の文に書き換える
            font_path = font_path or find_font(settings.font_path)
            for scene in project.scenes:
                if scene.source in DERIVED_SOURCES:
                    if scene.narration == auto_toc_narration(scene):
                        new_text = auto_toc_narration(scene, new_chapters)
                        if scene.narration_linked and scene.subtitle is not None:
                            # 連動中は字幕が主なので、字幕も新しい名前の文にして連動を保つ
                            scene.subtitle = _normalize_subtitle(new_text)
                            scene.narration = narration_from_subtitle(scene.subtitle)
                        else:
                            scene.narration = new_text
                            scene.narration_linked = False  # 字幕から作った読みではなくなるので、連動は外す
                    scene.chapters = list(new_chapters)
                    render_toc_scene(store, project, scene, font_path)
            changed = True
        if project.scenes and (changed or project.status == "failed"):
            project.status = "script_ready"
            project.error = None
            project.output_file = None
            clear_render_timings(project)
        project.warning = length_warning(project, settings_store.load())
        store.save(project)
        return project_view(project, settings_store.load())

    def _project_bgm_path(project: Project) -> Path | None:
        """この動画だけの BGM のファイル（なければ None）。プロジェクトフォルダーの外は見ない。"""
        rel = project.input.bgm_file
        if not rel:
            return None
        pdir = store.dir(project.id).resolve()
        path = (pdir / rel).resolve()
        return path if path.is_relative_to(pdir) and path.is_file() else None

    def _bgm_source_exists(project: Project) -> bool:
        """BGM を入れるとき使える元（この動画のファイル、設定の BGM、標準の BGM のどれか）があるか。"""
        return (
            _project_bgm_path(project) is not None
            or _effective_bgm() is not None
        )

    @app.post("/api/projects/{project_id}/bgm")
    async def set_project_bgm(project_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
        """この動画だけの BGM を選ぶ（選んだ時点で保存。入れる／入れないは「保存」で反映）。"""
        suffix, data = await _read_bgm_upload(file)
        # 今の BGM を差し替える前に、新しいファイルが音声として読めるか確かめる
        await run_in_threadpool(_validate_upload, data, suffix, probe_audio)
        return await run_in_threadpool(_set_project_bgm, project_id, suffix, data)

    def _begin_bgm_edit(project_id: str) -> Project:
        project = load(project_id)
        ensure_not_running(project)
        if project.status not in EDITABLE_STATUSES:
            raise ConflictError("今は BGM を変えられません。処理が終わるまでお待ちください。")
        return project

    def _set_project_bgm(project_id: str, suffix: str, data: bytes) -> dict[str, Any]:
        with edit_lock:
            project = _begin_bgm_edit(project_id)
            pdir = store.dir(project_id)
            rel = f"bgm{suffix}"
            old = _project_bgm_path(project)
            tmp = pdir / f"{rel}.tmp"
            try:
                tmp.write_bytes(data)
                tmp.replace(pdir / rel)
            except OSError as exc:
                tmp.unlink(missing_ok=True)
                raise InputError(f"BGM を保存できません: {exc.strerror or exc}") from None
            # 拡張子が変わる差し替えでは、古いファイルを残さない
            project.input.bgm_file = rel
            store.save(project)
            if old is not None and old != (pdir / rel).resolve():
                _remove_quietly(old)
            return project_view(project, settings_store.load())

    @app.delete("/api/projects/{project_id}/bgm")
    def delete_project_bgm(project_id: str) -> dict[str, Any]:
        """この動画だけの BGM をやめて、設定の BGM に戻す。"""
        with edit_lock:
            project = _begin_bgm_edit(project_id)
            old = _project_bgm_path(project)
            project.input.bgm_file = None
            store.save(project)
            if old is not None:
                _remove_quietly(old)
            return project_view(project, settings_store.load())

    @app.get("/api/projects/{project_id}/bgm")
    def get_project_bgm(project_id: str) -> FileResponse:
        path = _project_bgm_path(load(project_id))
        if path is None:
            raise HTTPException(status_code=404, detail="この動画だけの BGM はありません。")
        media_type = AUDIO_MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")
        return FileResponse(path, media_type=media_type, headers={"Cache-Control": "no-cache"})

    @app.post("/api/projects/{project_id}/render")
    def render(project_id: str) -> dict[str, Any]:
        with edit_lock:
            project = load(project_id)
            ensure_not_running(project)
            if project.status not in EDITABLE_STATUSES or not project.scenes:
                raise ConflictError("原稿ができていないため、動画を生成できません。")
            if not any(s.narration.strip() or s.source == "video" for s in project.scenes):
                raise InputError(
                    "すべてのシーンの原稿が空です。少なくとも1つのシーンに原稿を入力してください。"
                )
            ensure_tools()
            start_rendering(project)
        return {"id": project_id}

    @app.post("/api/projects/{project_id}/script")
    def rescript(project_id: str, body: RescriptRequest | None = None) -> dict[str, Any]:
        """原稿を作り直す。target_minutes を指定すると尺を変える（"auto" はおまかせ）。

        挿入したシーンと除外ページは保つ。
        """
        change = body is not None and body.target_minutes is not None
        minutes = parse_minutes(body.target_minutes) if body is not None and change else None

        def prepare(p: Project) -> None:
            if change:
                p.input.target_minutes = minutes

        with edit_lock:
            project = load(project_id)
            ensure_not_running(project)
            start_scripting(project, prepare)
        return {"id": project_id}

    def begin_scene_edit(project_id: str) -> Project:
        project = load(project_id)
        ensure_not_running(project)
        if project.status not in EDITABLE_STATUSES or not project.scenes:
            raise ConflictError("原稿ができていないため、シーンを編集できません。")
        return project

    def finish_scene_edit(project: Project) -> dict[str, Any]:
        reindex(project.scenes)
        project.status = "script_ready"
        project.error = None
        project.output_file = None
        clear_render_timings(project)
        project.warning = length_warning(project, settings_store.load())
        store.save(project)
        return project_view(project, settings_store.load())

    @app.post("/api/projects/{project_id}/scenes/delete")
    def delete_scenes(project_id: str, body: ScenesDelete) -> dict[str, Any]:
        with edit_lock:
            return _delete_scenes(project_id, body)

    def _delete_scenes(project_id: str, body: ScenesDelete) -> dict[str, Any]:
        project = begin_scene_edit(project_id)
        targets = set(body.indices)
        if not targets:
            raise InputError("削除するシーンを選んでください。")
        if not targets <= {s.index for s in project.scenes}:
            raise InputError("存在しないシーンが指定されました。画面を再読み込みしてください。")
        if len(targets) >= len(project.scenes):
            raise InputError("すべてのシーンは削除できません。少なくとも1つ残してください。")
        for scene in project.scenes:
            if (
                scene.index in targets
                and scene.source == "generated"
                and not scene.is_copy
                and scene.page is not None
            ):
                if scene.page not in project.excluded_pages:
                    project.excluded_pages.append(scene.page)
        project.excluded_pages.sort()
        removed = [s for s in project.scenes if s.index in targets]
        project.scenes = [s for s in project.scenes if s.index not in targets]
        result = finish_scene_edit(project)
        remove_unreferenced_files(store.dir(project_id), removed, project.scenes)
        return result

    @app.post("/api/projects/{project_id}/scenes/duplicate")
    def duplicate_scene(project_id: str, body: SceneDuplicate) -> dict[str, Any]:
        """index 番目のシーンを、その直後に複製する（画像・素材のファイルも別名でコピーする）。"""
        with edit_lock:
            project = begin_scene_edit(project_id)
            if not 0 <= body.index < len(project.scenes):
                raise InputError("存在しないシーンが指定されました。画面を再読み込みしてください。")
            original = project.scenes[body.index]
            copy = original.model_copy(deep=True)
            copy.id = Scene(index=0).id
            copy.is_copy = original.is_copy or original.source == "generated"
            pdir = store.dir(project_id)
            created: list[Path] = []
            try:
                if original.image_file:
                    copy.image_file = scene_image_name(copy)
                    created.append(_copy_scene_file(pdir, original.image_file, copy.image_file))
                if original.media_file:
                    suffix = Path(original.media_file).suffix
                    copy.media_file = f"media/{copy.id}{suffix}"
                    created.append(_copy_scene_file(pdir, original.media_file, copy.media_file))
                if original.illustration_file:
                    copy.illustration_file = f"media/{copy.id}_illust.png"
                    created.append(_copy_scene_file(pdir, original.illustration_file, copy.illustration_file))
            except BaseException:
                for path in created:
                    path.unlink(missing_ok=True)
                raise
            project.scenes.insert(body.index + 1, copy)
            return finish_scene_edit(project)

    @app.post("/api/projects/{project_id}/scenes/move")
    def move_scene(project_id: str, body: SceneMove) -> dict[str, Any]:
        """index 番目のシーンを、移動後の番号 to に動かす。番号は振り直す（ID・画像・音声のキャッシュは変わらない）。"""
        with edit_lock:
            project = begin_scene_edit(project_id)
            count = len(project.scenes)
            if not (0 <= body.index < count and 0 <= body.to < count):
                raise InputError("移動するシーンの位置が正しくありません。画面を再読み込みしてください。")
            if body.index == body.to:
                return project_view(project, settings_store.load())
            scene = project.scenes.pop(body.index)
            project.scenes.insert(body.to, scene)
            return finish_scene_edit(project)

    @app.post("/api/projects/{project_id}/scenes/insert")
    async def insert_scene(
        project_id: str,
        position: str = Form(...),
        file: UploadFile = File(...),
        narration: str = Form(""),
        silent_sec: str = Form(str(DEFAULT_SILENT_SEC)),
    ) -> dict[str, Any]:
        """position 番目（0 = 先頭、シーン数 = 末尾）に静止画または動画のシーンを挿入する。"""
        project = begin_scene_edit(project_id)
        try:
            pos = int(position)
        except ValueError:
            raise InputError("挿入する位置が正しくありません。") from None
        if not 0 <= pos <= len(project.scenes):
            raise InputError("挿入する位置が正しくありません。画面を再読み込みしてください。")
        try:
            silent = _check_silent_sec(float(silent_sec))
        except ValueError:
            raise InputError("原稿が空のときの秒数は数字で指定してください。") from None
        kind = media_kind(file.filename or "")
        limit = MAX_IMAGE_BYTES if kind == "image" else MAX_VIDEO_BYTES

        scene = Scene(index=pos, source=kind, narration=narration.strip(), silent_sec=silent)
        pdir = store.dir(project_id)
        media_rel = f"media/{scene.id}{Path(file.filename or '').suffix.lower()}"
        media_path = pdir / media_rel
        media_path.parent.mkdir(parents=True, exist_ok=True)
        # 大きな動画をメモリに載せないよう、1MB ずつディスクに書く
        size = 0
        try:
            with media_path.open("wb") as out:
                while chunk := await file.read(UPLOAD_CHUNK_BYTES):
                    size += len(chunk)
                    if size > limit:
                        raise InputError(
                            f"ファイルが大きすぎます。{limit // (1024 * 1024)}MB 以内にしてください。"
                        )
                    out.write(chunk)
            if size == 0:
                raise InputError("ファイルが空です。")
            # ffprobe・サムネイル作成は時間がかかるので、イベントループを止めないようスレッドで実行する
            return await run_in_threadpool(_finish_insert, project_id, scene, kind, media_rel)
        except BaseException:
            media_path.unlink(missing_ok=True)
            (pdir / scene_image_name(scene)).unlink(missing_ok=True)
            raise

    def _finish_insert(project_id: str, scene: Scene, kind: str, media_rel: str) -> dict[str, Any]:
        pdir = store.dir(project_id)
        media_path = pdir / media_rel
        image_rel = scene_image_name(scene)
        if kind == "image":
            validate_image(media_path)
            fit_image(media_path, pdir / image_rel)
        else:
            ensure_tools()
            info = probe_video(media_path)
            thumb = video_thumbnail(media_path, pdir / "work" / f"thumb_{scene.id}.png")
            fit_image(thumb, pdir / image_rel)
            thumb.unlink(missing_ok=True)
            scene.media_duration_sec = info.duration
            scene.media_has_audio = info.has_audio
        scene.media_file = media_rel
        scene.image_file = image_rel
        with edit_lock:
            # アップロード中に他の操作が入っている可能性があるので、読み直してから反映する
            project = begin_scene_edit(project_id)
            if not 0 <= scene.index <= len(project.scenes):
                raise InputError("挿入する位置が正しくありません。画面を再読み込みしてください。")
            project.scenes.insert(scene.index, scene)
            return finish_scene_edit(project)

    @app.post("/api/projects/{project_id}/scenes/{index}/illustration")
    async def set_illustration(project_id: str, index: int, file: UploadFile = File(...)) -> dict[str, Any]:
        """表紙のシーンに、利用者の画像を添える。画像は右側に収めて表示する。"""
        if Path(file.filename or "").suffix.lower() not in IMAGE_SUFFIXES:
            raise InputError("画像ファイル（PNG / JPEG / WebP）を選んでください。")
        data = await file.read(MAX_IMAGE_BYTES + 1)
        if not data:
            raise InputError("ファイルが空です。")
        if len(data) > MAX_IMAGE_BYTES:
            raise InputError(f"ファイルが大きすぎます。{MAX_IMAGE_BYTES // (1024 * 1024)}MB 以内にしてください。")
        return await run_in_threadpool(_set_illustration, project_id, index, data)

    def _cover_scene(project: Project, index: int) -> Scene:
        scene = next((s for s in project.scenes if s.index == index), None)
        if scene is None:
            raise InputError("存在しないシーンが指定されました。画面を再読み込みしてください。")
        if scene.source != "cover":
            raise InputError("イラストを添えられるのは表紙のシーンだけです。")
        return scene

    def _set_illustration(project_id: str, index: int, data: bytes) -> dict[str, Any]:
        try:
            with Image.open(io.BytesIO(data)) as im:
                if im.width * im.height > MAX_ILLUSTRATION_PIXELS:
                    raise InputError("画像の画素数が多すぎます。小さくしてから選んでください。")
                art = ImageOps.exif_transpose(im).convert("RGBA")
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError):
            raise InputError(
                "画像を読み込めませんでした。ファイルが壊れていないか確認してください。"
            ) from None
        art.thumbnail((1600, 1600))
        with edit_lock:
            project = begin_scene_edit(project_id)
            scene = _cover_scene(project, index)
            rel = f"media/{scene.id}_illust.png"
            path = store.dir(project_id) / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            backup = path.read_bytes() if path.is_file() else None
            try:
                art.save(tmp, format="PNG")
                tmp.replace(path)
                scene.illustration_file = rel
                render_cover_scene(store, project, scene, settings)
                return finish_scene_edit(project)
            except Exception:
                tmp.unlink(missing_ok=True)
                if backup is None:
                    path.unlink(missing_ok=True)
                else:
                    path.write_bytes(backup)
                raise

    @app.delete("/api/projects/{project_id}/scenes/{index}/illustration")
    def remove_illustration(project_id: str, index: int) -> dict[str, Any]:
        with edit_lock:
            project = begin_scene_edit(project_id)
            scene = _cover_scene(project, index)
            old = scene.illustration_file
            scene.illustration_file = None
            render_cover_scene(store, project, scene, settings)
            result = finish_scene_edit(project)
            if old:
                pdir = store.dir(project_id)
                target = (pdir / old).resolve()
                if target.is_relative_to(pdir.resolve()) and not any(
                    s.illustration_file == old for s in project.scenes
                ):
                    target.unlink(missing_ok=True)
            return result

    @app.get("/api/projects/{project_id}/scenes/{index}/media")
    def scene_media(project_id: str, index: int) -> FileResponse:
        project = load(project_id)
        scene = next((s for s in project.scenes if s.index == index), None)
        if scene is None or not scene.media_file:
            raise HTTPException(status_code=404, detail="挿入した素材がありません。")
        path = store.dir(project_id) / scene.media_file
        if not path.is_file():
            raise HTTPException(status_code=404, detail="挿入した素材がありません。")
        return FileResponse(path)

    @app.get("/api/projects/{project_id}/script.{fmt}")
    def export_script(project_id: str, fmt: str) -> Response:
        """原稿（見出し＋アナウンス原稿）を txt / md で書き出す。ファイル名は動画と同じ規則で拡張子だけ変える。"""
        if fmt not in SCRIPT_FORMATS:
            raise HTTPException(status_code=404, detail="書き出せる形式は txt と md です。")
        project = load(project_id)
        name = output_filename(project)[: -len(".mp4")] + f".{fmt}"
        media = "text/markdown" if fmt == "md" else "text/plain"
        return Response(
            script_document(project, fmt).encode("utf-8"),
            media_type=f"{media}; charset=utf-8",
            headers={"Content-Disposition": f"attachment; filename*=utf-8''{quote(name)}"},
        )

    @app.get("/api/projects/{project_id}/video")
    def video(project_id: str) -> FileResponse:
        project = load(project_id)
        path = store.dir(project_id) / (project.output_file or "")
        if project.status != "done" or not project.output_file or not path.is_file():
            raise HTTPException(status_code=404, detail="動画はまだできていません。")
        return FileResponse(path, media_type="video/mp4", filename=output_filename(project))

    @app.get("/api/projects/{project_id}/scenes/{index}/image")
    def scene_image(project_id: str, index: int) -> FileResponse:
        project = load(project_id)
        scene = next((s for s in project.scenes if s.index == index), None)
        if scene is None or not scene.image_file:
            raise HTTPException(status_code=404, detail="シーンの画像がありません。")
        path = store.dir(project_id) / scene.image_file
        if not path.is_file():
            raise HTTPException(status_code=404, detail="シーンの画像がありません。")
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-cache"})

    # ---- 設定 ----
    @app.get("/api/settings")
    def get_settings() -> dict[str, Any]:
        return public_settings(settings_store.load())

    def switch_projects_root(updated: AppSettings) -> None:
        """保存先が変わったら、一覧・新しい動画の置き場所を切り替える（再起動は不要）。これまでの動画は動かさない。"""
        root = projects_root(updated)
        if root.resolve() != store.root.resolve():
            logger.info("作った動画の保存先を切り替えました: %s → %s", store.root, root)
            store.root = root

    def ensure_projects_dir_can_change(new_value: Any) -> None:
        """原稿作成・動画生成の実行中は、保存先を変えさせない（実行中の動画の置き場所が変わらないように）。"""
        if not jobs.busy():
            return
        current = settings_store.load().projects_dir
        if str(new_value or "").strip().strip('"') != current:
            raise ConflictError("原稿作成・動画生成の実行中は、保存先を変えられません。終わってからもう一度変えてください。")

    def apply_restore(data: dict[str, Any], assets: dict[str, bytes]) -> tuple[AppSettings, list[str]]:
        """復元を当てはめ、保存先を切り替える。ジョブの開始（start_job）と同じロックの中で、実行中でないことを確かめ直す
        （ZIP を読んでいる間に原稿作成・動画生成が始まっていたら、途中で設定・保存先を変えない）。"""
        with edit_lock:
            if jobs.busy():
                raise ConflictError(
                    "原稿作成・動画生成の実行中は、設定を復元できません。終わってからもう一度実行してください。"
                )
            restored, warnings = settings_store.apply_backup(data, assets)
            switch_projects_root(restored)
        return restored, warnings

    @app.put("/api/settings")
    def put_settings(patch: dict[str, Any]) -> dict[str, Any]:
        with edit_lock:
            if "projects_dir" in patch:
                ensure_projects_dir_can_change(patch["projects_dir"])
            updated = settings_store.update(patch)
            switch_projects_root(updated)
        tools.configure(updated.ffmpeg_dir)
        return public_settings(updated)

    @app.get("/api/settings/fonts")
    def get_fonts() -> list[dict[str, str]]:
        return [{"name": f["name"], "value": f["value"]} for f in list_japanese_fonts()]

    async def _read_upload(file: UploadFile, limit: int) -> bytes:
        data = await file.read(limit + 1)
        if not data:
            raise InputError("ファイルが空です。")
        if len(data) > limit:
            raise InputError(f"ファイルが大きすぎます。{limit // (1024 * 1024)}MB 以内にしてください。")
        return data

    @app.post("/api/settings/bgm")
    async def upload_bgm(file: UploadFile = File(...)) -> dict[str, Any]:
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in AUDIO_SUFFIXES:
            raise InputError("BGM には MP3 / WAV / M4A / AAC / OGG の音声ファイルを選んでください。")
        data = await _read_upload(file, MAX_AUDIO_BYTES)
        # 登録済みの BGM を消す前に、新しいファイルが音声として読めるか確かめる
        await run_in_threadpool(_validate_upload, data, suffix, probe_audio)
        updated, _ = await run_in_threadpool(settings_store.set_asset, "bgm", suffix, data)
        return public_settings(updated)

    @app.delete("/api/settings/bgm")
    def delete_bgm() -> dict[str, Any]:
        return public_settings(settings_store.remove_asset("bgm"))

    @app.get("/api/settings/bgm")
    def get_bgm() -> FileResponse:
        path = _effective_bgm()
        if path is None:
            raise HTTPException(status_code=404, detail="BGM はありません。")
        media_type = AUDIO_MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")
        return FileResponse(path, media_type=media_type, headers={"Cache-Control": "no-cache"})

    @app.post("/api/settings/cover-image")
    async def upload_cover_image(file: UploadFile = File(...)) -> dict[str, Any]:
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in IMAGE_SUFFIXES:
            raise InputError("表紙の背景には PNG / JPEG / WebP の画像を選んでください。")
        data = await _read_upload(file, MAX_IMAGE_BYTES)
        await run_in_threadpool(_validate_upload, data, suffix, validate_image)
        updated, _ = await run_in_threadpool(settings_store.set_asset, "cover", suffix, data)
        return public_settings(updated)

    @app.get("/api/settings/backup")
    def settings_backup() -> Response:
        """設定のバックアップ（ZIP）をダウンロードする。API キーは入れない。"""
        name = f"doc2Video_設定_{datetime.now().strftime('%Y%m%d')}.zip"
        return Response(
            settings_store.export_backup(),
            media_type="application/zip",
            headers={"Content-Disposition": f"attachment; filename*=utf-8''{quote(name)}"},
        )

    @app.post("/api/settings/restore")
    async def settings_restore(file: UploadFile = File(...)) -> dict[str, Any]:
        """バックアップの ZIP から設定を復元する。おかしければ何も変えずに 400。API キーは今のまま。

        原稿作成・動画生成の実行中は復元しない（保存先や字幕の設定が途中で変わらないように）。
        """
        if jobs.busy():
            raise ConflictError("原稿作成・動画生成の実行中は、設定を復元できません。終わってからもう一度実行してください。")
        blob = await _read_upload(file, BACKUP_MAX_BYTES)
        data, assets = await run_in_threadpool(settings_store.read_backup, blob)
        # 素材は登録のときと同じ検査をしてから置き換える
        for key, (suffixes, validate) in (
            ("bgm_file", (AUDIO_SUFFIXES, probe_audio)),
            ("cover_bg_image", (IMAGE_SUFFIXES, validate_image)),
        ):
            rel = data.get(key)
            if rel in assets:
                suffix = Path(rel).suffix.lower()
                if suffix not in suffixes:
                    raise InputError(f"バックアップの素材の種類が正しくありません: {rel}")
                await run_in_threadpool(_validate_upload, assets[rel], suffix, validate)
        restored, warnings = await run_in_threadpool(apply_restore, data, assets)
        tools.configure(restored.ffmpeg_dir)  # 設定の保存と同じく、動いているアプリにも反映する
        logger.info("設定をバックアップから復元しました（見直しが必要な項目 %d 件）", len(warnings))
        return {"settings": public_settings(restored), "warnings": warnings}

    @app.delete("/api/settings/cover-image")
    def delete_cover_image() -> dict[str, Any]:
        return public_settings(settings_store.remove_asset("cover"))

    @app.get("/api/settings/preview/{kind}")
    def settings_preview(kind: str) -> Response:
        """保存済みの設定でプレビューを描く。"""
        check_preview_kind(kind)
        return render_preview(kind, settings_store.load())

    @app.post("/api/settings/preview/{kind}")
    def settings_preview_unsaved(kind: str, patch: dict[str, Any]) -> Response:
        """画面で入力中の（保存前の）値でプレビューを描く。保存はしない。"""
        check_preview_kind(kind)
        return render_preview(kind, settings_store.preview(patch))

    def check_preview_kind(kind: str) -> None:
        if kind not in ("subtitle", "cover"):
            raise HTTPException(status_code=404, detail="プレビューの種類が正しくありません。")

    def render_preview(kind: str, app_settings: AppSettings) -> Response:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "preview.png"
            if kind == "cover":
                render_cover(
                    "表紙のタイトルの例",
                    "サブタイトルの例",
                    out,
                    find_font(settings.font_path),
                    bg_color=app_settings.cover_bg_color,
                    bg_image=settings_store.asset_path(app_settings.cover_bg_image),
                )
            else:
                ensure_tools()
                render_subtitle_preview(app_settings.subtitle_style(), out)
            data = out.read_bytes()
        return Response(content=data, media_type="image/png", headers={"Cache-Control": "no-store"})

    # ---- AI 設定 ----
    @app.get("/api/ai/models")
    def ai_models(target: str, backend: str) -> dict[str, Any]:
        """Google の接続先で使えるモデルの一覧（保存済みの接続設定で取得する）。"""
        if target not in ("script", "tts"):
            raise InputError("target は script か tts を指定してください。")
        if backend not in ("vertex", "aistudio"):
            raise InputError("backend は vertex か aistudio を指定してください。")
        try:
            return {"models": list_models(ai.client(backend), target), "error": None}
        except Exception as exc:  # noqa: BLE001 - 理由を画面に出して手入力してもらう
            logger.warning("モデルの一覧を取得できませんでした: %s", exc)
            return {"models": [], "error": describe_error(exc)}

    @app.get("/api/ai/local-models")
    def ai_local_models(dirs: list[str] | None = Query(None)) -> dict[str, Any]:
        # dirs を指定すると、保存前のフォルダーで探す（画面でフォルダーを書き換えた直後の一覧更新用）
        st = settings_store.load()
        folders = [d.strip() for d in (dirs or []) if d.strip()] if dirs is not None else st.local_model_dirs
        selected = resolve_model(folders, st.local_model_file)
        return {
            "dirs": folders,
            "models": list_gguf(folders),
            "selected": str(selected) if selected else None,
        }

    def model_download_dir(st: AppSettings) -> Path:
        """ダウンロードしたモデルの保存先。モデルのフォルダーの先頭、なければ既定のモデルのフォルダー。"""
        return Path(st.local_model_dirs[0]).resolve() if st.local_model_dirs else paths.models_dir()

    @app.get("/api/ai/model-downloads")
    def ai_model_downloads() -> dict[str, Any]:
        """ダウンロードできるモデル（E4B・E2B）と、この PC に合うおすすめ・保存先・今の状態。"""
        st = settings_store.load()
        dest = model_download_dir(st)
        available = winapi.available_memory_bytes()
        heavy = memory_warning(MODEL_CATALOG[0].approx_bytes, available)
        recommended = MODEL_CATALOG[1].key if heavy else MODEL_CATALOG[0].key
        try:
            free = shutil.disk_usage(dest if dest.exists() else dest.parent if dest.parent.exists() else Path.cwd()).free
        except OSError:
            free = None
        return {
            "dest_dir": str(dest),
            "free_bytes": free,
            "available_memory_bytes": available,
            "recommended": recommended,
            "memory_note": heavy,
            "models": [
                {
                    "key": e.key,
                    "label": e.label,
                    "filename": e.filename,
                    "approx_bytes": e.approx_bytes,
                    "page_url": e.page_url,
                    "present": (dest / e.filename).is_file(),
                    "recommended": e.key == recommended,
                }
                for e in MODEL_CATALOG
            ],
            "status": downloader.snapshot(),
        }

    @app.post("/api/ai/model-downloads")
    def ai_model_download_start(body: ModelDownloadRequest, request: Request) -> dict[str, Any]:
        """モデルのダウンロードを始める（画面で容量を示して確認した後に呼ぶ）。"""
        require_json(request)
        entry = find_model_entry(body.key)
        st = settings_store.load()
        dest = model_download_dir(st)
        state = downloader.start(entry, dest)
        if not st.local_model_dirs:  # モデルのフォルダーが空だったときは、保存先を一覧にも加える
            settings_store.update({"local_model_dirs": [str(dest)]}, require_api_key=False)
        return state

    @app.get("/api/ai/model-downloads/status")
    def ai_model_download_status() -> dict[str, Any]:
        return downloader.snapshot()

    @app.post("/api/ai/model-downloads/cancel")
    def ai_model_download_cancel(request: Request) -> dict[str, Any]:
        require_json(request)
        return downloader.cancel()

    @app.get("/api/ai/memory-check")
    def ai_memory_check(path: str) -> dict[str, Any]:
        """選んだ GGUF に対して、空きメモリが足りそうかを見る（足りなくても読み込みは止めない）。"""
        model = Path(path.strip().strip('"'))
        if not model.is_file():
            raise HTTPException(status_code=404, detail=f"モデルのファイルが見つかりません: {path}")
        size = model.stat().st_size
        available = winapi.available_memory_bytes()
        n_ctx = effective_n_ctx(model)  # モデルの扱える量が小さければ、それで見積もる
        return {
            "required_bytes": required_memory_bytes(size, n_ctx),
            "available_bytes": available,
            "warning": memory_warning(size, available, n_ctx),
        }

    dialog_lock = threading.Lock()

    @app.post("/api/dialog/open-folder")
    def open_folder_dialog(request: Request) -> dict[str, Any]:
        """Windows のフォルダー選択ダイアログ（作った動画の保存先）を開き、選んだフォルダーのパスを返す（キャンセルは null）。"""
        require_json(request)
        if not dialog_lock.acquire(blocking=False):
            raise ConflictError("選択のダイアログがすでに開いています。そちらで選ぶか、閉じてください。")
        try:
            try:
                chosen = winapi.open_folder_dialog("作った動画の保存先のフォルダーを選ぶ", str(store.root))
            except OSError as exc:
                raise HTTPException(
                    status_code=501,
                    detail=f"フォルダー選択のダイアログを開けません。保存先の欄にフォルダーの場所を入力してください。（{exc}）",
                ) from exc
        finally:
            dialog_lock.release()
        return {"path": chosen}

    @app.post("/api/dialog/open-file")
    def open_file_dialog(request: Request, body: OpenFileRequest | None = None) -> dict[str, Any]:
        """Windows のファイル選択ダイアログを開き、選んだファイルのパスを返す（キャンセルは null）。

        ブラウザの <input type=file> では実際のパスが分からないため、サーバー（同じ PC・127.0.0.1 のみ）で開く。
        """
        require_json(request)
        kind = body.kind if body is not None else "gguf"
        if kind not in DIALOG_KINDS:
            raise InputError("選べるファイルの種類ではありません。")
        if not dialog_lock.acquire(blocking=False):
            raise ConflictError(
                "ファイル選択のダイアログがすでに開いています。そちらで選ぶか、閉じてください。"
            )
        try:
            title, filters = DIALOG_KINDS[kind]
            initial = dialog_initial_dir(kind, settings_store.load())
            try:
                chosen = winapi.open_file_dialog(title, filters, initial)
            except OSError as exc:
                raise HTTPException(
                    status_code=501,
                    detail=f"ファイル選択のダイアログを開けません。パスを手入力してください。（{exc}）",
                ) from exc
        finally:
            dialog_lock.release()
        return {"path": chosen}

    @app.post("/api/ai/test")
    def ai_test(target: str) -> dict[str, Any]:
        """保存済みの設定で、台本作成（短い生成1回）か音声合成（声の一覧）を試す。"""
        if target not in ("script", "tts"):
            raise InputError("target は script か tts を指定してください。")
        start = time.monotonic()
        try:
            if target == "script":
                provider = ai.script()
                schema = {
                    "type": "object",
                    "properties": {"reply": {"type": "string"}},
                    "required": ["reply"],
                }
                text = provider.generate_json(
                    "「こんにちは」と日本語で一言だけ、reply に入れて返してください。", schema
                )
                reply = _reply_text(text)
                message = f"{BACKEND_LABELS.get(provider.backend, provider.backend)}（{provider.model}）から応答がありました: {reply}"
            else:
                provider = ai.tts()
                voices = provider.list_voices()
                name = (
                    "VOICEVOX Nemo Engine" if provider.engine == "voicevox" else f"Gemini TTS（{provider.model}）"
                )
                message = f"{name} に接続できました。声は {len(voices)} 件です。"
            return {"ok": True, "message": message, "seconds": round(time.monotonic() - start, 1)}
        except Exception as exc:  # noqa: BLE001 - 理由を画面に出す
            logger.warning("AI の動作確認に失敗しました（%s）: %s", target, exc)
            return {
                "ok": False,
                "message": describe_error(exc),
                "seconds": round(time.monotonic() - start, 1),
            }

    # ---- セットアップウィザード ----
    def default_setup_context() -> setup_checks.SetupContext:
        st = settings_store.load()

        def google_test(backend: str) -> None:
            # モデルの一覧を1回取得する（認証・権限・API の有効化・ネットワークをまとめて確かめる）
            list_models(ai.client(backend, st), "script")

        def voicevox_alive() -> bool:
            return ai.voicevox_alive(st)

        def voicevox_test() -> int:
            # アプリ全体で使い回すエンジンで起動する（終了時に、アプリが起動したものだけが止まる）
            return len(ai.voicevox(st).list_styles())

        def llm_load_test() -> str:
            return ai.load_llm(st)

        return setup_checks.SetupContext(
            settings=st,
            data_root=settings_store.root,
            font_path=settings.font_path,
            google_test=google_test,
            voicevox_alive=voicevox_alive,
            voicevox_test=voicevox_test,
            llm_load_test=llm_load_test,
            available_memory=lambda: winapi.available_memory_bytes(),
        )

    app.state.setup_context_factory = default_setup_context

    def setup_status() -> dict[str, Any]:
        st = settings_store.load()
        return {
            "setup_completed": st.setup_completed,
            "setup_completed_at": st.setup_completed_at,
            "frozen": paths.is_frozen(),
            "data_dir": str(settings_store.root.resolve()),
            "version": app_version(),
        }

    @app.get("/api/setup/status")
    def get_setup_status() -> dict[str, Any]:
        return setup_status()

    @app.get("/api/info")
    def info() -> dict[str, Any]:
        """設定画面の「情報」タブ: 版・データの置き場所・前提ソフトとモデルの入手先（セットアップウィザードと同じ一覧）。"""
        version = app_version()
        try:
            version_label = pep440_to_semver(version)
        except ValueError:
            version_label = version
        logs = paths.logs_dir()  # トレイ常駐の入口（インストール版）だけがファイルに書く
        return {
            "version": version_label,
            "data_dir": str(settings_store.root.resolve()),
            "projects_dir": str(store.root.resolve()),
            "projects_dir_default": str(Path(settings.data_dir).resolve()),
            "projects_dir_is_default": not settings_store.load().projects_dir,
            "logs_dir": str(logs.resolve()) if logs.is_dir() else None,
            "links": [{"id": key, **link} for key, link in setup_checks.LINKS.items()],
        }

    @app.get("/api/setup/checks")
    def get_setup_checks(only: str | None = None) -> dict[str, Any]:
        results = setup_checks.run_checks(app.state.setup_context_factory(), only=only)
        return {"checks": results, "can_complete": setup_checks.can_complete(results)}

    @app.get("/api/setup/detect")
    def setup_detect() -> dict[str, Any]:
        """ffmpeg の bin フォルダーと VOICEVOX Nemo の run.exe を自動検出する（保存はしない）。"""
        folder = tools.find_tool_dir("")
        return {
            "ffmpeg_dir": str(folder) if folder else "",
            "ffmpeg_detail": "" if folder else tools.diagnose(""),
            "voicevox_exe": default_exe(),
            "voicevox_hint": "" if default_exe() else explain_missing_exe(""),
        }

    def check_keys(patch: dict[str, Any], allowed: set[str]) -> None:
        unknown = set(patch) - allowed
        if unknown:
            raise InputError(f"ウィザードで変更できない項目です: {', '.join(sorted(unknown))}")

    @app.put("/api/setup/settings")
    def put_setup_settings(patch: dict[str, Any]) -> dict[str, Any]:
        """ウィザードの「使い方」と接続先の入力を保存する（AI Studio のキーが未入力でも保存する）。"""
        check_keys(patch, {"script_backend", "tts_backend", "gcp_project", "gcp_location", "aistudio_api_key"})
        return public_settings(settings_store.update(patch, require_api_key=False))

    @app.put("/api/setup/paths")
    def put_setup_paths(patch: dict[str, Any]) -> dict[str, Any]:
        check_keys(patch, {"ffmpeg_dir", "local_model_dirs", "local_model_file", "voicevox_exe"})
        clean: dict[str, Any] = {}
        if "ffmpeg_dir" in patch:
            clean["ffmpeg_dir"] = tools.validate_ffmpeg_dir(str(patch["ffmpeg_dir"] or ""))
        if "local_model_dirs" in patch:
            dirs = patch["local_model_dirs"]
            if not isinstance(dirs, list) or not all(isinstance(d, str) for d in dirs):
                raise InputError("モデルのフォルダーは文字列の一覧で指定してください。")
            dirs = [d.strip().strip('"') for d in dirs if d.strip()]
            missing = [d for d in dirs if not tools.is_dir(Path(d))]
            if missing:
                raise InputError(f"モデルのフォルダーが見つかりません: {'、'.join(missing)}")
            clean["local_model_dirs"] = dirs
        if "local_model_file" in patch:
            # 選んだファイルのフォルダーは、settings_store がモデルのフォルダーの一覧に加える
            clean["local_model_file"] = str(patch["local_model_file"] or "").strip().strip('"')
        if "voicevox_exe" in patch:
            exe = str(patch["voicevox_exe"] or "").strip().strip('"')
            if exe:
                if Path(exe).suffix.lower() != ".exe":
                    raise InputError("VOICEVOX Nemo Engine の run.exe（.exe のファイル）を指定してください。")
                if not tools.is_file(Path(exe)):
                    raise InputError(f"run.exe が見つかりません: {exe}")
            clean["voicevox_exe"] = exe
        updated = settings_store.update(clean, require_api_key=False)
        tools.configure(updated.ffmpeg_dir)
        return public_settings(updated)

    @app.post("/api/setup/complete")
    def post_setup_complete() -> dict[str, Any]:
        settings_store.mark_setup_completed()
        return setup_status()

    return app


def _reply_text(text: str) -> str:
    import json

    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return str(text)[:60]
    if isinstance(data, dict):
        return str(data.get("reply") or data)[:60]
    return str(data)[:60]


BGM_MISSING_MESSAGE = (
    "BGM が登録されていません。設定画面で BGM を登録するか、この動画用の BGM ファイルを選んでください。"
)


def _remove_quietly(path: Path) -> None:
    """古い BGM のファイルを消す。試聴中などで消せなくても（Windows）、状態の保存を優先して続ける。"""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logging.getLogger(__name__).warning("古い BGM のファイルを消せませんでした: %s", path)


async def _read_bgm_upload(upload: UploadFile) -> tuple[str, bytes]:
    """動画ごとの BGM のアップロードを読み、拡張子・空・サイズを検査する（新規作成と原稿確認で共通）。

    音声として読めるかの検査（probe_audio）は、保存先に応じて呼び出し側で行う。
    """
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in AUDIO_SUFFIXES:
        raise InputError("BGM には MP3 / WAV / M4A / AAC / OGG の音声ファイルを選んでください。")
    data = await upload.read(MAX_AUDIO_BYTES + 1)
    if not data:
        raise InputError("BGM のファイルが空です。")
    if len(data) > MAX_AUDIO_BYTES:
        raise InputError("BGM のファイルが大きすぎます。30MB 以内にしてください。")
    return suffix, data


def _validate_upload(data: bytes, suffix: str, validate: Callable[[Path], Any]) -> None:
    """アップロードされたファイルを一時ファイルに書いて検証する（不正なら InputError）。"""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{suffix}"
        path.write_bytes(data)
        validate(path)


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in ("1", "true", "on", "yes")


def _elapsed_label(seconds: float | None) -> str | None:
    return format_elapsed(seconds) if seconds is not None else None


def _length_info(project: Project) -> dict[str, Any]:
    """一覧に出す長さ。完成した動画は実際の長さ、それ以外は目標の尺（おまかせは「おまかせ」）。"""
    if project.status == "done" and project.scenes and all(s.duration_sec for s in project.scenes):
        seconds = sum(s.duration_sec or 0.0 for s in project.scenes)
        return {
            "duration_sec": seconds,
            "target_minutes": project.input.target_minutes,
            "length_label": format_length(seconds),
            "length_is_target": False,
        }
    minutes = project.input.target_minutes
    return {
        "duration_sec": None,
        "target_minutes": minutes,
        "length_label": format_length(minutes * 60) if minutes is not None else "おまかせ",
        "length_is_target": True,
    }


app = create_app()
