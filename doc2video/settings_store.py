"""アプリ全体の設定（設定画面）の保存・読み込みと、設定で使う素材ファイル（BGM・表紙の背景画像）の管理。"""

from __future__ import annotations

import io
import json
import logging
import os
import tempfile
import threading
import uuid
import zipfile
import zlib
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator

from doc2video import paths
from doc2video.ai.local_llm import TEMPERATURE as DEFAULT_TEMPERATURE
from doc2video.ai.script import CHARS_PER_MINUTE, LENGTH_TOLERANCE, SYSTEM_INSTRUCTION
from doc2video.errors import InputError
from doc2video.fileio import backup_path, keep_backup, replace_with_retry
from doc2video.render.subtitles import SCENE_PAD, SubtitleStyle

logger = logging.getLogger(__name__)

HEX_COLOR = r"^#[0-9A-Fa-f]{6}$"
AI_BACKENDS = ("vertex", "aistudio", "local")
DEFAULT_TEXT_MODEL = "gemini-3.8-flash"
DEFAULT_TTS_MODEL = "gemini-3.8-flash-tts"
DEFAULT_VOICEVOX_URL = "http://127.0.0.1:50121"
SECRET_KEYS = ("aistudio_api_key",)
SCENE_GAP_MAX_SEC = 10.0  # シーンの前後の間の上限（秒）
SYSTEM_PROMPT_MAX_CHARS = 4000
ENDING_TEXT_MAX_CHARS = 40
DEFAULT_ENDING_TEXT = "ご視聴ありがとうございました"
# 設定のバックアップ（ZIP）。API キーと、この PC でのセットアップ完了の記録は入れない・復元しない
BACKUP_SETTINGS_NAME = "settings.json"
BACKUP_EXCLUDED_KEYS = (*SECRET_KEYS, "setup_completed", "setup_completed_at")
BACKUP_MAX_BYTES = 50 * 1024 * 1024
BACKUP_MAX_UNCOMPRESSED = 100 * 1024 * 1024
# 字幕・表紙のプレビューで、保存前の値として受け付ける項目
PREVIEW_KEYS = (
    "subtitle_line_chars",
    "subtitle_font",
    "subtitle_font_size",
    "subtitle_bg_color",
    "subtitle_bg_opacity",
    "subtitle_text_color",
    "cover_bg_color",
)
ASSET_KINDS = {"bgm": "bgm_file", "cover": "cover_bg_image"}

_LABELS = {
    "subtitle_line_chars": "字幕の1行の文字数（10〜40）",
    "subtitle_font": "字幕のフォント",
    "subtitle_font_size": "字幕のフォントサイズ（24〜96）",
    "subtitle_bg_color": "字幕の背景色（#RRGGBB）",
    "subtitle_bg_opacity": "字幕の背景の不透明度（0〜100%）",
    "subtitle_text_color": "字幕の文字色（#RRGGBB）",
    "bgm_volume": "BGM の音量（0〜50%）",
    "bgm_fade_sec": "BGM のフェードアウトの長さ（0〜10 秒）",
    "cover_bg_color": "表紙の背景色（#RRGGBB）",
    "script_backend": "台本作成の接続先",
    "tts_backend": "音声合成の接続先",
    "gcp_project": "Vertex AI のプロジェクト ID",
    "gcp_location": "Vertex AI のリージョン",
    "aistudio_api_key": "Google AI Studio の API キー",
    "text_model": "台本作成のモデル",
    "tts_model": "音声合成のモデル",
    "local_model_dirs": "モデルのフォルダー",
    "local_model_file": "ローカルのモデル",
    "voicevox_url": "VOICEVOX Nemo Engine の URL",
    "voicevox_exe": "VOICEVOX Nemo Engine の run.exe の場所",
    "voicevox_style_id": "VOICEVOX Nemo の既定の声",
    "ffmpeg_dir": "ffmpeg のフォルダー",
    "projects_dir": "作った動画の保存先",
    "scene_lead_sec": "ナレーションの前の間の既定（0〜10 秒）",
    "scene_tail_sec": "読み終わった後の間の既定（0〜10 秒）",
    "chars_per_minute": "1 分あたりの字数（150〜600）",
    "length_tolerance_percent": "目標から離れたときに注意する割合（5〜90%）",
    "ending_text": f"エンディングの文（{ENDING_TEXT_MAX_CHARS} 字まで）",
    "system_prompt": f"AI への共通の指示（{SYSTEM_PROMPT_MAX_CHARS:,} 字まで）",
    "local_temperature": "この PC の中の AI の温度（0〜2）",
}


class AppSettings(BaseModel):
    subtitle_line_chars: int = Field(24, ge=10, le=40)
    subtitle_font: str = ""  # 「フォントファイルのパス#面番号」。空なら自動選択
    subtitle_font_size: int = Field(56, ge=24, le=96)
    subtitle_bg_color: str = Field("#000000", pattern=HEX_COLOR)
    subtitle_bg_opacity: int = Field(50, ge=0, le=100)
    subtitle_text_color: str = Field("#FFFFFF", pattern=HEX_COLOR)
    bgm_file: str | None = None  # data/assets からの相対パス
    bgm_volume: int = Field(15, ge=0, le=50)  # ナレーションに対する割合（%）
    bgm_fade_sec: float = Field(1.0, ge=0.0, le=10.0)  # 動画の終わりで BGM をフェードアウトする長さ（秒）。0 はフェードなし
    cover_bg_color: str = Field("#1E3A8A", pattern=HEX_COLOR)
    cover_bg_image: str | None = None
    # ---- AI 設定 ----
    script_backend: str = Field("vertex", pattern=r"^(vertex|aistudio|local)$")
    tts_backend: str = Field("vertex", pattern=r"^(vertex|aistudio|local)$")
    gcp_project: str = ""
    gcp_location: str = Field("global", min_length=1)
    aistudio_api_key: str = ""  # 画面（GET）には返さない
    text_model: str = Field(DEFAULT_TEXT_MODEL, min_length=1)
    tts_model: str = Field(DEFAULT_TTS_MODEL, min_length=1)
    local_model_dirs: list[str] = Field(default_factory=paths.default_model_dirs)
    local_model_file: str = ""  # GGUF の絶対パス。空なら既定のモデル名 → 一覧の先頭
    voicevox_url: str = Field(DEFAULT_VOICEVOX_URL, pattern=r"^https?://\S+$")
    voicevox_exe: str = ""
    voicevox_style_id: int | None = None
    # AI への共通の指示（システムプロンプト）。空ならアプリの初期値（ai/script.py の SYSTEM_INSTRUCTION）を使う
    system_prompt: str = Field("", max_length=SYSTEM_PROMPT_MAX_CHARS)
    local_temperature: float = Field(DEFAULT_TEMPERATURE, ge=0.0, le=2.0)  # この PC の中の AI（GGUF）の温度
    # ---- シーン ----
    # ナレーションの前・読み終わった後の無音（秒）の既定。シーンごとに変えられる（Scene.lead_sec / tail_sec）
    scene_lead_sec: float = Field(SCENE_PAD, ge=0.0, le=SCENE_GAP_MAX_SEC)
    scene_tail_sec: float = Field(SCENE_PAD, ge=0.0, le=SCENE_GAP_MAX_SEC)
    # 原稿の分量・長さの見込みに使う 1 分あたりの字数と、目標から離れたときに注意する割合
    chars_per_minute: int = Field(CHARS_PER_MINUTE, ge=150, le=600)
    length_tolerance_percent: int = Field(round(LENGTH_TOLERANCE * 100), ge=5, le=90)
    # ---- 表紙・エンディング ----
    # エンディングに大きく出し、読み上げる文
    ending_text: str = Field(DEFAULT_ENDING_TEXT, max_length=ENDING_TEXT_MAX_CHARS)
    # ---- セットアップ ----
    ffmpeg_dir: str = ""  # ffmpeg / ffprobe のあるフォルダー。空なら PATH とよくある場所から探す
    # 作った動画の保存先（絶対パス）。空なら既定（%LOCALAPPDATA%\doc2Video\projects。D2V_DATA_DIR で変更可）
    projects_dir: str = ""
    setup_completed: bool = False  # セットアップウィザードの「doc2Video を始める」を押したか
    setup_completed_at: str | None = None

    @field_validator(
        "gcp_project",
        "gcp_location",
        "aistudio_api_key",
        "text_model",
        "tts_model",
        "voicevox_exe",
        "local_model_file",
        "voicevox_url",
        "ffmpeg_dir",
        "projects_dir",
        mode="before",
    )
    @classmethod
    def _strip(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value

    @field_validator("local_model_dirs", mode="before")
    @classmethod
    def _clean_dirs(cls, value: Any) -> Any:
        if isinstance(value, list):
            return [v.strip() for v in value if isinstance(v, str) and v.strip()]
        return value

    def subtitle_style(self) -> SubtitleStyle:
        """字幕の見た目を作る。設定のフォントが見つからなければ自動選択のフォントを使う。"""
        from doc2video.render.card import find_font

        path, index = parse_font_choice(self.subtitle_font)
        if path is None or not path.is_file():
            if self.subtitle_font:
                logger.warning("設定の字幕フォントが見つからないため自動選択します: %s", self.subtitle_font)
            path, index = find_font(), 0
        return SubtitleStyle(
            font_path=path,
            font_index=index,
            line_chars=self.subtitle_line_chars,
            font_size=self.subtitle_font_size,
            bg_color=self.subtitle_bg_color,
            bg_opacity=self.subtitle_bg_opacity,
            text_color=self.subtitle_text_color,
        )


def validate_projects_dir(value: str) -> str:
    """作った動画の保存先を確かめる。空なら ""（既定の保存先）。

    絶対パスのフォルダーだけを受け付け、無ければ作る。ファイル・相対パス・作れない・書き込めないときは InputError。
    """
    text = (value or "").strip().strip('"').strip()
    if not text:
        return ""
    folder = Path(text)
    if not folder.is_absolute():
        raise InputError(f"保存先は C:\\ から始まるような、フォルダーの場所をすべて入力してください: {text}")
    if folder.exists() and not folder.is_dir():
        raise InputError(f"保存先にファイルが指定されています。フォルダーを選んでください: {text}")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        fd, probe = tempfile.mkstemp(dir=folder, prefix=".doc2video_write_test.", suffix=".tmp")
        os.close(fd)
        Path(probe).unlink(missing_ok=True)
    except (OSError, ValueError) as exc:  # ValueError: 使えない文字（NUL など）
        reason = getattr(exc, "strerror", None) or exc
        raise InputError(f"保存先のフォルダーを作れないか、書き込めません: {text}（{reason}）") from None
    return str(folder.resolve())


def normalize_system_prompt(value: Any) -> Any:
    """改行をそろえ、前後の空白を除く。アプリの初期値と同じなら ""（初期値を使う。初期値が変わったら追従する）。"""
    if not isinstance(value, str):
        return value
    text = value.replace("\r\n", "\n").strip()
    return "" if text == SYSTEM_INSTRUCTION.strip() else text


# 「このタブを初期値に戻す」で戻す項目。
# BGM・表紙の画像、API キー・プロジェクト ID・VOICEVOX Nemo の場所・ffmpeg・使うモデルのファイル・保存先は、その人の環境の値なので含めない
RESETTABLE_KEYS = (
    "subtitle_line_chars",
    "subtitle_font",
    "subtitle_font_size",
    "subtitle_bg_color",
    "subtitle_bg_opacity",
    "subtitle_text_color",
    "bgm_volume",
    "bgm_fade_sec",
    "cover_bg_color",
    "ending_text",
    "scene_lead_sec",
    "scene_tail_sec",
    "chars_per_minute",
    "length_tolerance_percent",
    "script_backend",
    "tts_backend",
    "gcp_location",
    "text_model",
    "tts_model",
    "local_model_dirs",
    "voicevox_url",
    "local_temperature",
)


DEFAULT_BGM_NAME = "Fukuei_BGM01.mp3"


def default_bgm_path() -> Path | None:
    """同梱した標準の BGM（福栄ラボ Fukuei_BGM01・CC0）。ファイルが無ければ None。"""
    path = paths.bundled_assets_dir() / "bgm" / DEFAULT_BGM_NAME
    return path if path.is_file() else None


def effective_bgm_path(store: SettingsStore, settings: AppSettings) -> Path | None:
    """設定の BGM に登録があればそれ、なければ標準の BGM（設定の bgm_file は書き換えない）。"""
    return store.asset_path(settings.bgm_file) or default_bgm_path()


def settings_defaults() -> dict[str, Any]:
    """アプリの初期値（環境変数・.env 由来の値は含めない）。"""
    data = AppSettings().model_dump()
    return {key: data[key] for key in RESETTABLE_KEYS}


def public_settings(settings: AppSettings) -> dict[str, Any]:
    """画面に返す設定。API キーは返さず、設定済みかどうかだけを返す。

    system_prompt が空（初期値を使う）でも、画面の入力欄にはアプリの初期値を出す（system_prompt_default）。
    """
    data = settings.model_dump()
    for key in SECRET_KEYS:
        data.pop(key, None)
    data["aistudio_api_key_set"] = bool(settings.aistudio_api_key)
    data["system_prompt_default"] = SYSTEM_INSTRUCTION
    data["defaults"] = settings_defaults()
    data["bgm_default"] = default_bgm_path() is not None
    return data


def _validation_message(exc: ValidationError) -> str:
    fields = sorted({str(e["loc"][0]) for e in exc.errors() if e.get("loc")})
    names = "、".join(_LABELS.get(f, f) for f in fields)
    return f"設定の値が正しくありません: {names}"


def _apply_model_file(settings: AppSettings, changed: bool) -> None:
    """選んだ GGUF のファイルを確かめ、そのフォルダーがモデルのフォルダーの一覧に無ければ加える。

    フォルダーの一覧（local_model_dirs）は、モデルの一覧（ドロップダウン）と、使うモデルの決定（resolve_model）に使う。
    """
    chosen = settings.local_model_file.strip().strip('"')
    settings.local_model_file = chosen
    if not chosen:
        return
    path = Path(chosen)
    if changed:
        if path.suffix.lower() != ".gguf":
            raise InputError("モデルには .gguf のファイル（GGUF 形式 AI モデル）を選んでください。")
        if not path.is_file():
            raise InputError(f"モデルのファイルが見つかりません: {chosen}")
    if not path.is_file():
        return
    resolved = path.resolve()
    for folder in settings.local_model_dirs:
        try:
            if resolved.is_relative_to(Path(folder).resolve()):
                return
        except OSError:
            continue
    settings.local_model_dirs = [*settings.local_model_dirs, str(path.parent)]


def parse_font_choice(value: str) -> tuple[Path | None, int]:
    if not value:
        return None, 0
    path, _, index = value.rpartition("#")
    if path and index.isdigit():
        return Path(path), int(index)
    return Path(value), 0


class SettingsStore:
    """`<root>/settings.json` と `<root>/assets/` を扱う（root は data フォルダー）。"""

    def __init__(self, root: Path, defaults: dict[str, Any] | None = None) -> None:
        self.root = Path(root)
        # settings.json にまだ値がない項目の初期値（環境変数・.env 由来の AI 設定など）
        self.defaults = dict(defaults or {})
        self.path = self.root / "settings.json"
        self.assets = self.root / "assets"
        self._lock = threading.Lock()

    def _base(self) -> AppSettings:
        try:
            return AppSettings.model_validate(self.defaults)
        except ValidationError as exc:
            logger.warning("環境変数の AI 設定が正しくないため既定値を使います: %s", exc)
            return AppSettings()

    def load(self) -> AppSettings:
        if not self.path.is_file():
            return self._base()
        try:
            return self._read(self.path)
        except (ValidationError, ValueError) as exc:
            bak = backup_path(self.path)
            if bak.is_file():
                try:
                    settings = self._read(bak)
                except (ValidationError, ValueError):
                    pass
                else:
                    logger.warning("設定ファイルを読めなかったため、1世代前のバックアップを使います: %s", exc)
                    return settings
            logger.warning("設定ファイルを読めなかったため既定値を使います: %s", exc)
            return self._base()

    def _read(self, path: Path) -> AppSettings:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("設定ファイルの形式が正しくありません")
        return AppSettings.model_validate(self._base().model_dump() | data)

    def save(self, settings: AppSettings) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with self._lock:
            fd, tmp = tempfile.mkstemp(dir=self.root, prefix=".settings.", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(settings.model_dump_json(indent=2))
                keep_backup(self.path)
                replace_with_retry(tmp, self.path)
            except BaseException:
                Path(tmp).unlink(missing_ok=True)
                raise

    def update(self, patch: dict[str, Any], require_api_key: bool = True) -> AppSettings:
        """画面から変えられる項目だけを更新する。範囲外の値は InputError。

        require_api_key=False（セットアップウィザード）は、AI Studio を選んだ時点でキーが空でも保存する
        （キーはウィザードの後の手順で入れ、チェックで NG として案内する）。
        """
        allowed = set(_LABELS)
        unknown = set(patch) - allowed
        if unknown:
            raise InputError(f"変更できない設定項目です: {', '.join(sorted(unknown))}")
        patch = dict(patch)
        for key in SECRET_KEYS:
            # API キーは画面に返していないので、空欄のまま保存したときは今の値を保つ
            if key in patch and not (isinstance(patch[key], str) and patch[key].strip()):
                del patch[key]
        if "ending_text" in patch:
            from doc2video.render.card import normalize_cover_text

            patch["ending_text"] = normalize_cover_text(str(patch["ending_text"] or ""))
        if "system_prompt" in patch:
            patch["system_prompt"] = normalize_system_prompt(patch["system_prompt"])
        if "projects_dir" in patch:
            patch["projects_dir"] = validate_projects_dir(str(patch["projects_dir"] or ""))
        if "ffmpeg_dir" in patch:
            from doc2video.tools import validate_ffmpeg_dir

            patch["ffmpeg_dir"] = validate_ffmpeg_dir(str(patch["ffmpeg_dir"] or ""))
        current = self.load()
        settings = self._validate(current.model_dump() | patch)
        if "local_model_file" in patch:
            _apply_model_file(settings, changed=settings.local_model_file != current.local_model_file)
        needs_key = "aistudio" in (settings.script_backend, settings.tts_backend)
        if require_api_key and needs_key and not settings.aistudio_api_key:
            raise InputError("Google AI Studio を使うには API キーを入力してください。")
        self.save(settings)
        return settings

    def mark_setup_completed(self) -> AppSettings:
        """セットアップの完了の印と日時を保存する。"""
        settings = self.load()
        settings.setup_completed = True
        settings.setup_completed_at = datetime.now().astimezone().isoformat(timespec="seconds")
        self.save(settings)
        return settings

    def preview(self, patch: dict[str, Any]) -> AppSettings:
        """保存せずに、保存済みの設定に画面の入力中の値を重ねて検証する（プレビュー用）。"""
        unknown = set(patch) - set(PREVIEW_KEYS)
        if unknown:
            raise InputError(f"プレビューに使えない設定項目です: {', '.join(sorted(unknown))}")
        return self._validate(self.load().model_dump() | patch)

    @staticmethod
    def _validate(merged: dict[str, Any]) -> AppSettings:
        try:
            settings = AppSettings.model_validate(merged)
        except ValidationError as exc:
            raise InputError(_validation_message(exc)) from None
        if settings.subtitle_font:
            path, _ = parse_font_choice(settings.subtitle_font)
            if path is None or not path.is_file():
                raise InputError("選んだフォントが見つかりません。フォントを選び直してください。")
        return settings

    def asset_path(self, rel: str | None) -> Path | None:
        if not rel:
            return None
        path = (self.root / rel).resolve()
        if not path.is_relative_to(self.root.resolve()) or not path.is_file():
            return None
        return path

    def set_asset(self, kind: str, suffix: str, data: bytes) -> tuple[AppSettings, Path]:
        """素材を保存して設定に登録する（前の素材は消す）。"""
        key = ASSET_KINDS[kind]
        self.assets.mkdir(parents=True, exist_ok=True)
        rel = f"assets/{kind}_{uuid.uuid4().hex[:8]}{suffix.lower()}"
        path = self.root / rel
        path.write_bytes(data)
        settings = self.load()
        old = getattr(settings, key)
        setattr(settings, key, rel)
        self.save(settings)
        self._remove(old)
        return settings, path

    def remove_asset(self, kind: str) -> AppSettings:
        key = ASSET_KINDS[kind]
        settings = self.load()
        old = getattr(settings, key)
        setattr(settings, key, None)
        self.save(settings)
        self._remove(old)
        return settings

    def _remove(self, rel: str | None) -> None:
        path = self.asset_path(rel)
        if path is not None:
            path.unlink(missing_ok=True)

    # ---- 設定のバックアップと復元----

    def export_backup(self) -> bytes:
        """設定（API キー・セットアップ完了の記録を除く）と、登録した BGM・表紙の背景画像を1つの ZIP にする。"""
        settings = self.load()
        data = {k: v for k, v in settings.model_dump().items() if k not in BACKUP_EXCLUDED_KEYS}
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(BACKUP_SETTINGS_NAME, json.dumps(data, ensure_ascii=False, indent=2))
            for key in ASSET_KINDS.values():
                rel = getattr(settings, key)
                path = self.asset_path(rel)
                if path is not None:
                    zf.write(path, rel)
        return buf.getvalue()

    def read_backup(self, blob: bytes) -> tuple[dict[str, Any], dict[str, bytes]]:
        """バックアップの ZIP を読む。（設定の dict, {素材の相対パス: 中身}）。おかしければ InputError（何も変えない）。"""
        if len(blob) > BACKUP_MAX_BYTES:
            raise InputError(f"バックアップのファイルが大きすぎます（{BACKUP_MAX_BYTES // 1024 // 1024}MB まで）。")
        try:
            zf = zipfile.ZipFile(io.BytesIO(blob))
        except zipfile.BadZipFile:
            raise InputError("doc2Video の設定のバックアップ（ZIP）ではありません。") from None
        with zf:
            infos = [i for i in zf.infolist() if not i.is_dir()]
            names = {i.filename for i in infos}
            if BACKUP_SETTINGS_NAME not in names:
                raise InputError("doc2Video の設定のバックアップではありません（settings.json がありません）。")
            if sum(i.file_size for i in infos) > BACKUP_MAX_UNCOMPRESSED:
                raise InputError("バックアップの中身が大きすぎます。")
            try:
                data = json.loads(_read_entry(zf, BACKUP_SETTINGS_NAME).decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                raise InputError("バックアップの settings.json を読めませんでした。") from None
            if not isinstance(data, dict):
                raise InputError("バックアップの settings.json の形式が正しくありません。")
            values = [data.get(key) for key in ASSET_KINDS.values()]
            if any(v is not None and not (isinstance(v, str) and _is_asset_rel(v)) for v in values):
                raise InputError("バックアップの素材の指定が正しくありません。")
            referenced = {v for v in values if v is not None}
            unknown = names - {BACKUP_SETTINGS_NAME} - referenced
            if unknown:
                raise InputError(f"バックアップに知らないファイルが入っています: {', '.join(sorted(unknown))}")
            assets = {rel: _read_entry(zf, rel) for rel in referenced if rel in names}
        return {k: v for k, v in data.items() if k not in BACKUP_EXCLUDED_KEYS}, assets

    def apply_backup(self, data: dict[str, Any], assets: dict[str, bytes]) -> tuple[AppSettings, list[str]]:
        """バックアップの設定で置き換える。API キーとセットアップ完了の記録は今のまま。素材は新しい名前で保存する。

        戻り値の2つ目は、この PC で見直しが必要な項目（別の PC のバックアップで、フォント・ファイルが見つからないなど）。
        """
        current = self.load()
        keep = {k: getattr(current, k) for k in BACKUP_EXCLUDED_KEYS}
        merged = AppSettings().model_dump() | {k: v for k, v in data.items() if k in AppSettings.model_fields} | keep
        merged["system_prompt"] = normalize_system_prompt(merged.get("system_prompt", ""))
        from doc2video.render.card import normalize_cover_text

        merged["ending_text"] = normalize_cover_text(str(merged.get("ending_text") or ""))
        warnings: list[str] = []
        font = merged.get("subtitle_font")
        if isinstance(font, str) and font:
            path, _ = parse_font_choice(font)
            if path is None or not path.is_file():
                warnings.append(f"字幕のフォントが見つからないため「自動」にしました: {font}")
                merged["subtitle_font"] = ""
        # この PC にないファイル・フォルダー（別の PC のバックアップ）は、動いている今の値を残す
        for key, label, is_dir in PATH_SETTINGS:
            value = merged.get(key)
            if isinstance(value, str) and value and not _path_exists(value, is_dir):
                warnings.append(f"{label}が見つからないため、この PC の設定のままにしました: {value}")
                merged[key] = getattr(current, key)
        # 保存先は画面で変えるときと同じ検査（絶対パス・書き込める）をする。通らなければ今の値のまま
        restored_dir = merged.get("projects_dir")
        if isinstance(restored_dir, str) and restored_dir and restored_dir != current.projects_dir:
            try:
                merged["projects_dir"] = validate_projects_dir(restored_dir)
            except InputError as exc:
                warnings.append(f"作った動画の保存先は、この PC の設定のままにしました: {exc}")
                merged["projects_dir"] = current.projects_dir
        settings = self._validate(merged)
        written: list[Path] = []
        try:
            for key, kind in ((v, k) for k, v in ASSET_KINDS.items()):
                rel = getattr(settings, key)
                if rel is None:
                    continue
                if rel not in assets:
                    setattr(settings, key, None)  # バックアップに素材が入っていない
                    continue
                self.assets.mkdir(parents=True, exist_ok=True)
                new_rel = f"assets/{kind}_{uuid.uuid4().hex[:8]}{Path(rel).suffix.lower()}"
                (self.root / new_rel).write_bytes(assets[rel])
                written.append(self.root / new_rel)
                setattr(settings, key, new_rel)
            self.save(settings)
        except BaseException:
            for path in written:
                path.unlink(missing_ok=True)
            raise
        for key in ASSET_KINDS.values():
            old = getattr(current, key)
            if old and old != getattr(settings, key):
                self._remove(old)
        return settings, warnings


def _read_entry(zf: zipfile.ZipFile, name: str) -> bytes:
    """ZIP の1つのファイルを読む。壊れている・暗号化・知らない圧縮方式は InputError。"""
    try:
        return zf.read(name)
    except (zipfile.BadZipFile, zlib.error, RuntimeError, NotImplementedError, EOFError, OSError):
        raise InputError(f"バックアップの {name} を読めませんでした（ZIP が壊れているか、暗号化されています）。") from None


def _is_asset_rel(rel: str) -> bool:
    """`assets/<ファイル名>` の形か（フォルダーをさかのぼる指定は受け付けない）。"""
    parts = rel.split("/")
    return len(parts) == 2 and parts[0] == "assets" and parts[1] not in ("", ".", "..") and "\\" not in rel


# PC ごとに違うファイル・フォルダーの設定（設定のキー, 画面の名前, フォルダーか）
PATH_SETTINGS = (
    ("local_model_file", "GGUF 形式 AI モデル", False),
    ("voicevox_exe", "VOICEVOX Nemo Engine の run.exe", False),
    ("ffmpeg_dir", "ffmpeg のフォルダー", True),
    ("projects_dir", "作った動画の保存先", True),
)


def _path_exists(value: str, is_dir: bool) -> bool:
    path = Path(value)
    return path.is_dir() if is_dir else path.is_file()
