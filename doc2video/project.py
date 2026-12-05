"""プロジェクト（project.json）のデータモデルと保存・読み込み。"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import tempfile
import threading
import uuid
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field, model_validator

from doc2video.ai.script import Card
from doc2video.fileio import backup_path, keep_backup, replace_with_retry

logger = logging.getLogger(__name__)

STATUSES = ("created", "scripting", "script_ready", "rendering", "done", "failed")
RUNNING_STATUSES = ("scripting", "rendering")
EDITABLE_STATUSES = ("script_ready", "done", "failed")
# 0.1.0-alpha.18 までの完成した動画のファイル名。今は output_filename() の名前で書き出す
LEGACY_OUTPUT_FILE = "output.mp4"
INTERRUPTED_MESSAGE = "サーバーが停止したため処理が中断されました。もう一度実行してください。"


class Sentence(BaseModel):
    text: str
    audio_file: str | None = None
    duration_sec: float | None = None


class Progress(BaseModel):
    step: str
    done: int = 0
    total: int = 0


class ProjectInput(BaseModel):
    kind: str  # text | script | pdf
    script_mode: str | None = None  # verbatim | rewrite | None
    # 目標の尺（分）。None は「おまかせ」（資料の内容に必要な長さ・最大 60 分。ローカルは約 10 分）。キーの無いデータもおまかせ
    target_minutes: int | None = None
    source_file: str | None = None
    bgm: bool = False  # BGM を入れるか
    bgm_file: str | None = (
        None  # この動画だけの BGM（プロジェクトフォルダーからの相対パス）。なければ設定の BGM
    )
    cover: bool = False  # 表紙を自動生成するか
    ending: bool = False  # 最後にエンディング（設定の決まった文）を入れるか
    toc: bool = False  # 冒頭に目次、各章の始めに今の章を強調した目次を入れるか
    # 元の資料のファイル名（拡張子なし）。PDF のアップロード名か、本文欄に読み込んだ TXT / MD の名前。
    # 入力・貼り付けた本文は None。完成した動画のファイル名に使う（output_filename）
    source_name: str | None = None


class Voice(BaseModel):
    name: str  # Gemini は声の名前、VOICEVOX Nemo はスタイル ID（文字列）
    speed: str = "normal"
    engine: str = "gemini"  # gemini | voicevox
    label: str = ""  # 画面に出す声の名前（VOICEVOX Nemo は「話者名 / スタイル名」）


class Timings(BaseModel):
    """原稿作成・動画生成の開始と終了の時刻（UNIX 時刻）。かかった時間の表示に使う。"""

    script_started_at: float | None = None
    script_finished_at: float | None = None
    render_started_at: float | None = None
    render_finished_at: float | None = None

    @staticmethod
    def _span(start: float | None, end: float | None) -> float | None:
        if start is None or end is None:
            return None
        return max(0.0, end - start)

    @property
    def script_seconds(self) -> float | None:
        return self._span(self.script_started_at, self.script_finished_at)

    @property
    def render_seconds(self) -> float | None:
        return self._span(self.render_started_at, self.render_finished_at)


class ProjectAI(BaseModel):
    """この動画で使った AI の接続先とモデル。"""

    script_backend: str = ""
    script_model: str = ""
    tts_backend: str = ""
    tts_model: str = ""


from doc2video.render.subtitles import subtitle_units  # noqa: E402,F401 - 字幕表示用原稿の表示単位

SCENE_SOURCES = ("generated", "image", "video", "cover", "ending", "toc", "chapter")
DEFAULT_SILENT_SEC = 3.0
MIN_SILENT_SEC, MAX_SILENT_SEC = 1.0, 60.0


def _scene_id() -> str:
    return uuid.uuid4().hex[:10]


class Scene(BaseModel):
    index: int
    # シーン固有の ID。画像ファイル名に使い、番号を振り直しても別シーンの画像を上書きしないようにする
    id: str = Field(default_factory=_scene_id)
    # generated = 元の資料から作ったシーン、image / video = 利用者が挿入したシーン、cover = 自動生成した表紙
    # （cover の card.title がタイトル、card.bullets[0] がサブタイトル）
    source: str = "generated"
    # 元の資料から作ったシーンを複製したもの。原稿の作り直しで AI のシーンとして捨てず、削除しても元のページを除外しない
    is_copy: bool = False
    # 目次（toc）と各章の始め（chapter）のシーンに出す章の名前（全シーンで同じ）と、章の始めの章番号（0 始まり）。
    # どちらも原稿の作り直しで AI のシーンと同じく作り直す
    chapters: list[str] = Field(default_factory=list)
    chapter: int | None = None
    # 表紙（cover）に添える利用者の画像。AI では作らない
    illustration_file: str | None = None
    # 字幕表示用原稿。None はアナウンス原稿と連動（1文ずつ表示）。空文字はこのシーンに字幕を出さない
    subtitle: str | None = None
    # True のとき、アナウンス原稿は字幕表示用原稿から作る（保存のたびにサーバーが作り直す）。
    # subtitle が None のシーンでは使えない。古いデータにはないので既定は False（個別に編集）
    narration_linked: bool = False
    page: int | None = None  # PDF の元ページ番号（1 始まり）。削除・挿入しても変わらない
    image_file: str | None = None  # 表示用の 1920x1080 画像（動画はサムネイル）
    media_file: str | None = None  # 挿入した動画 / 元画像
    media_duration_sec: float | None = None
    media_has_audio: bool = False
    card: Card | None = None
    narration: str = ""
    silent_sec: float = DEFAULT_SILENT_SEC  # 原稿が空のときに映す秒数
    # ナレーションの前・読み終わった後の無音（秒）。None は設定の既定（scene_lead_sec / scene_tail_sec）。原稿が空のシーンには使わない
    lead_sec: float | None = None
    tail_sec: float | None = None
    sentences: list[Sentence] = Field(default_factory=list)
    duration_sec: float | None = None


class Project(BaseModel):
    id: str
    title: str
    created_at: str
    status: str = "created"
    error: str | None = None
    cancelled: bool = False  # 利用者が中止した（status は failed。一覧では「中止」と出す）
    progress: Progress | None = None
    input: ProjectInput
    voice: Voice
    scenes: list[Scene] = Field(default_factory=list)
    output_file: str | None = None
    # このアプリが最後に書き出した動画のファイル名。作り直しで名前が変わったときに前の動画を消すのに使う
    # （output_file は原稿を直すと None になるため別に持つ）
    last_output_file: str | None = None
    warning: str | None = None
    # 目次を作れなかった理由
    toc_note: str | None = None
    excluded_pages: list[int] = Field(default_factory=list)  # 削除した PDF ページ（作り直しでも除外する）
    ai: ProjectAI | None = None
    job_started_at: float | None = None  # 原稿作成・動画生成を始めた時刻（UNIX 時刻。画面の経過時間に使う）
    timings: Timings = Field(default_factory=Timings)  # かかった時間の記録（古いデータは「記録なし」）

    @model_validator(mode="after")
    def _backfill_last_output(self) -> Project:
        """0.1.0-alpha.18 までに動画を書き出したプロジェクトは、前の動画を output.mp4 として記録する。

        作り直しで新しい名前の動画ができたときに、古い output.mp4 を消すため。今の版で作ったプロジェクトは
        書き出すたびに last_output_file が入るので、利用者が置いた output.mp4 を消すことはない。
        """
        if self.last_output_file is None and (
            self.output_file == LEGACY_OUTPUT_FILE or self.timings.render_finished_at is not None
        ):
            self.last_output_file = LEGACY_OUTPUT_FILE
        return self

    @model_validator(mode="after")
    def _backfill_pdf_pages(self) -> Project:
        """旧形式（ページ番号なし）の PDF シーンにページ番号を補う。

        旧形式ではシーンの削除・挿入ができなかったので、AI のシーンの並び順がそのままページ順になる。
        """
        if self.input.kind == "pdf" and any(s.source == "generated" and s.page is None for s in self.scenes):
            page = 0
            for scene in self.scenes:
                if scene.source == "generated":
                    page += 1
                    if scene.page is None:
                        scene.page = page
        return self


FILENAME_PART_LIMIT = 60
_UNSAFE_FILENAME = re.compile(r'[\\/:*?"<>|\x00-\x1f\x7f]')
_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
)


def safe_filename_part(text: str | None, limit: int = FILENAME_PART_LIMIT) -> str:
    """ファイル名の一部に使える形にする。使えない文字は `_`、空白（改行を含む）は1つにまとめ、limit 字で切る。"""
    if not text:
        return ""
    value = " ".join(text.split())
    value = _UNSAFE_FILENAME.sub("_", value)
    value = value[:limit].strip().rstrip(". ")
    return value


def output_title(project: Project) -> str:
    """完成した動画のファイル名に使うタイトル。表紙のシーンがあれば表紙のタイトル、なければ動画のタイトル。"""
    for scene in project.scenes:
        if scene.source == "cover" and scene.card and scene.card.title.strip():
            return scene.card.title
    return project.title


def output_filename(project: Project) -> str:
    """完成した動画のファイル名。

    ファイルから作った動画は `元ファイル名_タイトル.mp4`、入力した本文から作った動画は `YYYYMMDD_タイトル.mp4`。
    タイトルが元ファイル名と同じなら `元ファイル名.mp4`。
    """
    title = safe_filename_part(output_title(project))
    source = safe_filename_part(project.input.source_name)
    if source:
        head = source
    else:
        try:
            created = datetime.fromisoformat(project.created_at)
            if created.tzinfo is not None:
                created = created.astimezone()  # この PC の時刻の日付にする
        except ValueError:
            created = datetime.now()
        head = created.strftime("%Y%m%d")
    stem = head if not title or title == head else f"{head}_{title}"
    if stem.split(".")[0].upper() in _RESERVED_NAMES:  # Windows で使えない名前（CON・NUL など）
        stem = f"_{stem}"
    return f"{stem}.mp4"


def tts_cache_key(text: str, voice: str, speed: str, model: str) -> str:
    raw = "\x1f".join((text, voice, speed, model))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def new_id() -> str:
    return uuid.uuid4().hex[:12]


class ProjectStore:
    """data/projects/<id>/project.json に保存する。書き込みは一時ファイル → 置き換え。

    置き換える前の内容は project.json.bak に1世代残し、本体が読めないときはそちらから読む。
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self._lock = threading.Lock()

    def dir(self, project_id: str) -> Path:
        if not project_id or not project_id.isalnum():
            raise KeyError(project_id)
        return self.root / project_id

    def _file(self, project_id: str) -> Path:
        return self.dir(project_id) / "project.json"

    def create(self, project: Project) -> Project:
        self.dir(project.id).mkdir(parents=True, exist_ok=True)
        self.save(project)
        return project

    def save(self, project: Project) -> None:
        path = self._file(project.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = project.model_dump_json(indent=2)
        with self._lock:
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".project.", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
                keep_backup(path)
                replace_with_retry(tmp, path)
            except BaseException:
                Path(tmp).unlink(missing_ok=True)
                raise

    def load(self, project_id: str) -> Project:
        path = self._file(project_id)
        # 保存（置き換え）と同時に読むと、Windows では置き換えが「アクセスが拒否されました」で失敗するため、
        # 同じロックで読み書きを直列にする
        with self._lock:
            if not path.is_file():
                raise KeyError(project_id)
            try:
                # 文字の途中で切れたファイル（UnicodeDecodeError も ValueError）もバックアップから読む
                return Project.model_validate_json(path.read_text(encoding="utf-8"))
            except ValueError as exc:
                # 本体が壊れていたら、1世代前（project.json.bak）から読む。次の保存で本体も直る
                bak = backup_path(path)
                if not bak.is_file():
                    raise
                project = Project.model_validate_json(bak.read_text(encoding="utf-8"))
                if project.id != project_id:
                    raise
                logger.warning(
                    "プロジェクト %s の project.json が読めないため、1世代前のバックアップを使います: %s",
                    project_id,
                    exc,
                )
                return project

    def list(self) -> list[Project]:
        if not self.root.is_dir():
            return []
        projects: list[Project] = []
        for d in self.root.iterdir():
            # 削除途中（.deleted_*）や設定フォルダー（_settings）など、プロジェクト ID でないものは飛ばす
            if d.name.isalnum() and (d / "project.json").is_file():
                try:
                    projects.append(self.load(d.name))
                except Exception as exc:  # noqa: BLE001 - 壊れた1件で一覧全体を失敗させない
                    logger.warning("プロジェクト %s を読み込めませんでした: %s", d.name, exc)
        return sorted(projects, key=lambda p: p.created_at, reverse=True)

    def recover_interrupted(self) -> int:
        """起動時に、実行中のまま残ったプロジェクトを failed に戻す。"""
        count = 0
        for project in self.list():
            if project.status in RUNNING_STATUSES:
                project.status = "failed"
                project.error = INTERRUPTED_MESSAGE
                project.progress = None
                self.save(project)
                count += 1
        return count
