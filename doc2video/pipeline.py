"""原稿作成（scripting）と動画生成（rendering）の処理本体。JobRunner から呼ばれる。"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from doc2video import cancel
from doc2video import settings_store as settings_store_module
from doc2video.ai.client import describe_error
from doc2video.ai.script import (
    CHARS_PER_MINUTE,
    LENGTH_TOLERANCE,
    MIN_SCENES_FOR_CHAPTERS,
    Card,
    ChapterDraft,
    auto_max_minutes,
    generate_chapters,
    generate_cover,
    generate_scenes,
    reset_chars_per_minute,
    reset_system_instruction,
    target_chars,
    use_chars_per_minute,
    use_system_instruction,
)
from doc2video.ai.tts import wav_duration
from doc2video.config import Settings, ai_defaults
from doc2video.errors import AIError
from doc2video.formatting import format_estimate
from doc2video.ingest.pdf import page_texts, render_pages
from doc2video.ingest.text import split_sentences
from doc2video.media import extract_audio_wav
from doc2video.project import (
    RUNNING_STATUSES,
    Progress,
    Project,
    ProjectAI,
    ProjectStore,
    Scene,
    Sentence,
    Timings,
    output_filename,
    output_title,
    tts_cache_key,
)
from doc2video.render.card import (
    find_font,
    fit_image,
    normalize_cover_text,
    render_card,
    render_cover,
    render_toc,
)
from doc2video.render.compose import build_scene_audio, compose_video, concat_wavs, silence_wav
from doc2video.render.subtitles import SCENE_PAD, build_ass, build_events, scene_duration
from doc2video.settings_store import AppSettings, SettingsStore

logger = logging.getLogger(__name__)

# 今は使えない音声合成（0.1.0a16 までのローカルの音声合成 AivisSpeech）。この声の動画は声を選び直してもらう
LEGACY_VOICE_ENGINES = frozenset({"aivis"})


def scene_image_name(scene: Scene) -> str:
    """シーン画像のファイル名。番号ではなくシーン ID で付ける（削除・挿入で番号が変わっても上書きしない）。"""
    return f"images/{scene.id}.png"


def reindex(scenes: list[Scene]) -> None:
    for i, scene in enumerate(scenes):
        scene.index = i


def remove_unreferenced_files(pdir: Path, removed: list[Scene], remaining: list[Scene]) -> None:
    """削除・置き換えたシーンの画像と素材のうち、残りのシーンが使っていないものを消す。"""
    in_use = {f for s in remaining for f in (s.image_file, s.media_file, s.illustration_file) if f}
    root = pdir.resolve()
    for scene in removed:
        for rel in (scene.image_file, scene.media_file, scene.illustration_file):
            if not rel or rel in in_use:
                continue
            path = (pdir / rel).resolve()
            if path.is_relative_to(root) and path.is_file():
                try:
                    path.unlink()
                except OSError as exc:
                    logger.warning("不要になったファイルを削除できませんでした: %s（%s）", path, exc)


def render_scene_card(store: ProjectStore, project: Project, scene: Scene, font_path: Path) -> None:
    """文章・台本のシーンのカード画像を描き直す。"""
    card = scene.card or Card(title="", bullets=[])
    name = scene_image_name(scene)
    render_card(card, store.dir(project.id) / name, font_path)
    scene.image_file = name


SETTINGS_SUBDIR = "_settings"


def settings_store_for(settings: Settings) -> SettingsStore:
    """設定ファイルと素材の置き場所。

    既定の構成（data/projects）では data フォルダーに置く。D2V_DATA_DIR で別のフォルダーを指定したときは、
    その親（無関係なフォルダーやドライブ直下のこともある）ではなく、指定フォルダーの中の _settings に置く。
    """
    data_dir = Path(settings.data_dir)
    defaults = ai_defaults(settings)
    if data_dir.name == "projects":
        return SettingsStore(data_dir.parent, defaults=defaults)
    return SettingsStore(data_dir / SETTINGS_SUBDIR, defaults=defaults)


def make_ending_scene(text: str) -> Scene | None:
    """設定の決まった文のエンディング（大きく表示し、同じ文を読み上げる）。文が空なら None。"""
    title = normalize_cover_text(text)
    if not title:
        return None
    narration = "".join(title.splitlines())  # 表示の改行は読み上げでは続けて読む
    return Scene(index=0, source="ending", card=Card(title=title, bullets=[]), narration=narration)


# 原稿の作り直しで AI のシーンと同じく作り直す、目次・章の始めのシーン
DERIVED_SOURCES = ("toc", "chapter")


def toc_narration(chapters: list[str]) -> str:
    """冒頭の目次で読み上げる文（章の名前を順に読む）。"""
    parts = [f"この動画は次の{len(chapters)}つの章で進めます。"]
    for n, name in enumerate(chapters, start=1):
        parts.append(f"第{n}章、{name}。" if name else f"第{n}章。")
    return "".join(parts)


def chapter_narration(number: int, name: str) -> str:
    """各章の始めで読み上げる文。"""
    return f"第{number}章、{name}" if name else f"第{number}章"


def auto_toc_narration(scene: Scene, chapters: list[str] | None = None) -> str:
    """目次・章の始めのシーンの、自動で作る読み上げる文（chapters を省くとシーンが今持つ章の名前）。"""
    names = scene.chapters if chapters is None else chapters
    if scene.source == "toc":
        return toc_narration(names)
    number = scene.chapter or 0
    return chapter_narration(number + 1, names[number] if number < len(names) else "")


def make_toc_scenes(drafts: list[ChapterDraft]) -> tuple[Scene, dict[int, Scene]]:
    """章の一覧から、冒頭の目次のシーンと、各章の始めのシーン（AI のシーンの 0 始まりの番号 → シーン）を作る。"""
    names = [d.title for d in drafts]
    toc = Scene(index=0, source="toc", chapters=names, narration=toc_narration(names))
    starts = {
        d.start - 1: Scene(
            index=0,
            source="chapter",
            chapters=names,
            chapter=n,
            narration=chapter_narration(n + 1, d.title),
        )
        for n, d in enumerate(drafts)
    }
    return toc, starts


def scene_summaries(scenes: list[Scene]) -> list[str]:
    """章分けを AI に頼むための、シーンごとの 1 行の要約（見出し＋原稿の先頭）。"""
    summaries = []
    for scene in scenes:
        title = " ".join((scene.card.title if scene.card else "").split())
        narration = " ".join(scene.narration.split())[:60]
        summaries.append("：".join(part for part in (title, narration) if part) or "（内容なし）")
    return summaries


def render_toc_scene(store: ProjectStore, project: Project, scene: Scene, font_path: Path) -> None:
    """目次・章の始めのシーンの画像を描き直す。"""
    name = scene_image_name(scene)
    render_toc(scene.chapters, scene.chapter, store.dir(project.id) / name, font_path)
    scene.image_file = name


def _illustration_path(pdir: Path, scene: Scene) -> Path | None:
    """表紙に添える画像のパス（ファイルがあるときだけ）。"""
    if scene.source != "cover" or not scene.illustration_file:
        return None
    path = (pdir / scene.illustration_file).resolve()
    return path if path.is_relative_to(pdir.resolve()) and path.is_file() else None


def render_cover_scene(
    store: ProjectStore, project: Project, scene: Scene, settings: Settings, app: AppSettings | None = None
) -> None:
    """表紙シーンの画像を、設定の背景（色または画像）で描き直す。"""
    sstore = settings_store_for(settings)
    app = app or sstore.load()
    card = scene.card or Card(title=project.title, bullets=[])
    subtitle = card.bullets[0] if card.bullets else ""
    name = scene_image_name(scene)
    render_cover(
        card.title,
        subtitle,
        store.dir(project.id) / name,
        find_font(settings.font_path),
        bg_color=app.cover_bg_color,
        bg_image=sstore.asset_path(app.cover_bg_image),
        illustration=_illustration_path(store.dir(project.id), scene),
    )
    scene.image_file = name


def bgm_path_for(store: ProjectStore, project: Project, settings: Settings) -> Path | None:
    """この動画で使う BGM。動画ごとの BGM → 設定の BGM → 標準の BGM の順。入れない設定なら None。"""
    if not project.input.bgm:
        return None
    if project.input.bgm_file:
        path = store.dir(project.id) / project.input.bgm_file
        if path.is_file():
            return path
    sstore = settings_store_for(settings)
    path = settings_store_module.effective_bgm_path(sstore, sstore.load())
    if path is None:
        raise AIError(
            "BGM のファイルが見つかりません。設定画面で BGM を登録するか、「BGM を入れる」を外してください。"
        )
    return path


def estimate_duration_sec(scenes: list[Scene], app_settings: AppSettings | None = None) -> float:
    """原稿から動画の長さを見込む（秒）。原稿は設定の字数／分（既定 300）＋前後の間、原稿のないシーンは無音の秒数か動画の長さ。"""
    cpm = app_settings.chars_per_minute if app_settings is not None else CHARS_PER_MINUTE
    total = 0.0
    for scene in scenes:
        chars = len(scene.narration.strip())
        speech = chars / cpm * 60 + sum(scene_pads(scene, app_settings)) if chars else 0.0
        if scene.source == "video":
            total += max(speech, scene.media_duration_sec or 0.0)
        elif chars:
            total += speech
        else:
            total += scene.silent_sec
    return total


SCRIPT_FORMATS = ("txt", "md")
# 原稿の作り直しで、挿入したシーンを最後に置く印（エンディングとその後のシーン）
AT_END = 10**9


def _scene_heading(scene: Scene, number: int) -> str:
    if scene.source == "cover":
        return "表紙"
    if scene.source == "ending":
        return "エンディング"
    if scene.source == "toc":
        return "目次"
    if scene.source == "chapter":
        number = (scene.chapter or 0) + 1
        name = scene.chapters[number - 1] if 0 < number <= len(scene.chapters) else ""
        return f"第{number}章 {name}".strip()
    title = " ".join((scene.card.title if scene.card else "").split())
    return title or f"シーン {number}"


def script_document(project: Project, fmt: str) -> str:
    """原稿を書き出す。見出し＋アナウンス原稿。

    md は H1 にタイトル、シーンは H2。txt は Markdown の記号を付けず、見出しを【】で囲む。
    """
    if fmt not in SCRIPT_FORMATS:
        raise ValueError(fmt)
    title = " ".join(output_title(project).split()) or project.title
    parts: list[str] = [f"# {title}" if fmt == "md" else title, ""]
    for number, scene in enumerate(project.scenes, start=1):
        heading = _scene_heading(scene, number)
        parts.append(f"## {heading}" if fmt == "md" else f"【{heading}】")
        narration = scene.narration.strip()
        if narration:
            parts.append(narration)
        parts.append("")
    return "\n".join(parts).rstrip() + "\n"


def scene_starts(project: Project) -> list[float] | None:
    """完成した動画の中で、各シーンが始まる時刻。動画がないとき・古いときは None。

    動画は各シーンの長さ（duration_sec）をそのまま順につなぐので、長さの累積が先頭の時刻になる。
    """
    if project.status != "done" or not project.output_file:
        return None
    if any(s.duration_sec is None for s in project.scenes):
        return None
    starts: list[float] = []
    total = 0.0
    for scene in project.scenes:
        starts.append(round(total, 3))
        total += scene.duration_sec or 0.0
    return starts


def project_view(project: Project, app_settings: AppSettings | None = None) -> dict[str, Any]:
    """画面に返すプロジェクト（保存している内容＋長さの見込み＋シーンの前後の間の既定）。"""
    data = project.model_dump()
    seconds = estimate_duration_sec(project.scenes, app_settings)
    data["scene_lead_default"] = app_settings.scene_lead_sec if app_settings is not None else SCENE_PAD
    data["scene_tail_default"] = app_settings.scene_tail_sec if app_settings is not None else SCENE_PAD
    data["scene_starts"] = scene_starts(project)
    data["estimate_sec"] = seconds
    data["estimate_label"] = format_estimate(seconds)
    # 長さの注意も今の設定（1 分あたりの字数・注意の割合）で出し直す。処理中・失敗の注意はそのまま
    if app_settings is not None and project.status == "script_ready":
        data["warning"] = length_warning(project, app_settings)
    if project.status == "script_ready" and project.toc_note:
        data["warning"] = "\n".join(w for w in (data["warning"], project.toc_note) if w)
    return data


def length_warning(project: Project, app_settings: AppSettings | None = None) -> str | None:
    """原稿の分量の注意。1 分あたりの字数と注意の割合は設定の値。"""
    cpm = app_settings.chars_per_minute if app_settings is not None else CHARS_PER_MINUTE
    tolerance = app_settings.length_tolerance_percent / 100 if app_settings is not None else LENGTH_TOLERANCE
    total = sum(len(s.narration) for s in project.scenes)
    messages = []
    minutes = project.input.target_minutes
    if minutes is None:
        backend = project.ai.script_backend if project.ai is not None else ""
        max_minutes = auto_max_minutes(backend, cpm=cpm)
        limit = target_chars(max_minutes, cpm)
        if total > limit:
            messages.append(
                f"原稿の文字数（{total:,} 字）が、おまかせの上限の目安（約 {limit:,} 字 = {max_minutes} 分）を"
                "超えています。必要なら原稿を短くするか、目標の尺を決めて作り直してください。"
            )
        target = None
    else:
        target = target_chars(minutes, cpm)
    if target is not None and (total < target * (1 - tolerance) or total > target * (1 + tolerance)):
        messages.append(
            f"原稿の文字数（{total:,} 字）が目標（約 {target:,} 字 = {project.input.target_minutes} 分）から"
            f"{round(tolerance * 100)}% 以上離れています。必要なら原稿を調整してください。"
        )
    if project.input.kind == "pdf" and project.ai is not None and project.ai.script_backend == "local":
        empty = [
            str(s.page) for s in project.scenes if s.source == "generated" and s.page and not s.narration
        ]
        if empty:
            messages.append(
                f"この PC の中の AI は PDF の画像を読めないため、文字のないページ（{', '.join(empty)} ページ目）は"
                "原稿が空になっています。必要なら原稿を入力してください。"
            )
    return "\n".join(messages) or None


def _fail(store: ProjectStore, project_id: str, message: str) -> None:
    project = store.load(project_id)
    project.status = "failed"
    project.error = message
    project.progress = None
    store.save(project)


def run_scripting(
    store: ProjectStore,
    project_id: str,
    script_factory: Callable[[], Any],
    settings: Settings,
    before: Project | None = None,
) -> None:
    """原稿作成を実行する。script_factory は ScriptProvider を返す。

    接続先の準備の失敗（認証情報なし・モデルなし等）も failed として記録する。
    """
    before = before or store.load(project_id)  # 中止したときに戻す状態（ジョブを始める前）
    app_settings = settings_store_for(settings).load()
    token = use_system_instruction(app_settings.system_prompt)
    cpm_token = use_chars_per_minute(app_settings.chars_per_minute)
    try:
        _run_scripting(store, project_id, cancel.Guarded(script_factory()), settings)
    except cancel.JobCancelled:
        logger.info("原稿作成を中止しました（%s）", project_id)
        _restore_after_cancel(store, before, "原稿作成")
    except Exception as exc:  # noqa: BLE001 - 失敗はプロジェクトの状態として記録する
        logger.exception("原稿作成に失敗しました（%s）", project_id)
        _fail(store, project_id, "原稿作成に失敗しました: " + describe_error(exc))
    finally:
        reset_system_instruction(token)
        reset_chars_per_minute(cpm_token)


def _run_scripting(store: ProjectStore, project_id: str, provider: Any, settings: Settings) -> None:
    project = store.load(project_id)
    project.status = "scripting"
    project.error = None
    project.warning = None
    project.output_file = None
    project.progress = Progress(step="原稿を作成しています", done=0, total=1)
    # 原稿を作り直すと前の動画は使えなくなるので、動画生成の時間の記録も消す
    project.timings = Timings(script_started_at=time.time())
    store.save(project)

    pdir = store.dir(project_id)
    inp = project.input
    source = pdir / (inp.source_file or "")
    # 挿入したシーンは「前にある AI のシーンの数」を覚えておき、作り直した後も同じ位置に戻す
    # エンディングとその後に挿入したシーンは、作り直した原稿のシーンの数が変わっても最後に置く
    # 最後の AI のシーンより後ろにあるエンディング以降は、最後に置く（並べ替えでエンディングを途中に動かした場合は、
    # 後ろに AI のシーンが続くので、他の挿入シーンと同じく「前にある AI のシーンの数」で戻す）
    inserted: list[tuple[int, Scene]] = []
    generated_before = 0
    after_ending = False
    last_generated = max(
        (i for i, s in enumerate(project.scenes) if s.source == "generated" and not s.is_copy), default=-1
    )
    for pos, old in enumerate(project.scenes):
        after_ending = after_ending or (old.source == "ending" and pos > last_generated)
        if old.source in DERIVED_SOURCES:
            continue  # 目次・章の始めは、作り直した原稿から作り直す
        if old.source == "generated" and not old.is_copy:
            generated_before += 1
        else:
            inserted.append((AT_END if after_ending else generated_before, old))

    def report(step: str) -> None:
        """原稿の長さの調整などの進み具合を画面に出す。"""
        project.progress = Progress(step=step, done=0, total=1)
        store.save(project)

    scenes: list[Scene] = []
    use_pdf = bool(getattr(provider, "supports_pdf", True))
    texts: list[str] | None = None
    if inp.kind == "pdf":
        page_paths = render_pages(source, pdir / "pages")
        excluded = set(project.excluded_pages)
        if not use_pdf:
            texts = page_texts(source)
        drafts = generate_scenes(
            provider,
            kind="pdf",
            pdf_bytes=source.read_bytes() if use_pdf else None,
            page_count=len(page_paths),
            target_minutes=inp.target_minutes,
            exclude_pages=sorted(excluded),
            page_texts=texts,
            on_progress=report,
        )
        for draft, page_path in zip(drafts, page_paths, strict=True):
            if draft.page in excluded:
                continue
            scene = Scene(index=0, source="generated", page=draft.page, narration=draft.narration)
            scene.image_file = scene_image_name(scene)
            fit_image(page_path, pdir / scene.image_file)
            scenes.append(scene)
    else:
        font_path = find_font(settings.font_path)
        drafts = generate_scenes(
            provider,
            kind=inp.kind,
            text=source.read_text(encoding="utf-8"),
            script_mode=inp.script_mode,
            target_minutes=inp.target_minutes,
            on_progress=report,
        )
        for draft in drafts:
            scene = Scene(index=0, source="generated", card=draft.card, narration=draft.narration)
            render_scene_card(store, project, scene, font_path)
            scenes.append(scene)

    # 表紙は最初の原稿作成のときだけ作る（作り直しでは手直しした表紙を残し、削除した表紙は戻さない）
    if inp.cover and not project.scenes:
        if inp.kind != "pdf":
            cover_text: str | None = source.read_text(encoding="utf-8")
        else:
            cover_text = "\n\n".join(texts) if texts is not None else None
        cover = generate_cover(
            provider,
            text=cover_text,
            pdf_bytes=source.read_bytes() if inp.kind == "pdf" and use_pdf else None,
            fallback_title=project.title,
        )
        cover_scene = Scene(
            index=0,
            source="cover",
            card=Card(title=cover.title, bullets=[cover.subtitle] if cover.subtitle else []),
            narration=cover.intro,
        )
        render_cover_scene(store, project, cover_scene, settings)
        inserted.insert(0, (0, cover_scene))

    # エンディングも最初の原稿作成のときだけ入れる
    if inp.ending and not project.scenes:
        ending_scene = make_ending_scene(settings_store_for(settings).load().ending_text)
        if ending_scene is not None:
            render_cover_scene(store, project, ending_scene, settings)
            inserted.append((AT_END, ending_scene))

    # 目次と各章の始め（AI のシーンの前に置く。挿入したシーンと同じ位置のときは、挿入したシーンの後）
    before: dict[int, list[Scene]] = {}
    toc_warning: str | None = None
    if inp.toc:
        if len(scenes) < MIN_SCENES_FOR_CHAPTERS:
            toc_warning = f"シーンが {MIN_SCENES_FOR_CHAPTERS} 個より少ないため、目次は作りませんでした。"
        else:
            report("目次を作っています")
            drafts = generate_chapters(provider, scene_summaries(scenes))
            if drafts is None:
                toc_warning = "AI が章に分けられなかったため、目次は作りませんでした。作り直すと、もう一度試します。"
            else:
                font_path = find_font(settings.font_path)
                toc_scene, chapter_scenes = make_toc_scenes(drafts)
                for scene in (toc_scene, *chapter_scenes.values()):
                    render_toc_scene(store, project, scene, font_path)
                before[0] = [toc_scene]
                for i, scene in chapter_scenes.items():
                    before.setdefault(i, []).append(scene)

    merged: list[Scene] = []
    for i in range(len(scenes) + 1):
        merged.extend(s for k, s in inserted if k == i or (i == len(scenes) and k > i))
        if i < len(scenes):
            merged.extend(before.get(i, []))
            merged.append(scenes[i])
    reindex(merged)
    cancel.check()  # 中止を頼まれていたら、作った原稿で前の原稿を置き換えない
    replaced = [
        s for s in project.scenes if (s.source == "generated" and not s.is_copy) or s.source in DERIVED_SOURCES
    ]
    project.scenes = merged
    ai = project.ai or ProjectAI()
    ai.script_backend = str(getattr(provider, "backend", ""))
    ai.script_model = str(getattr(provider, "model", ""))
    project.ai = ai
    project.warning = length_warning(project, settings_store_for(settings).load())
    project.toc_note = toc_warning
    project.status = "script_ready"
    project.progress = None
    project.timings.script_finished_at = time.time()
    store.save(project)
    remove_unreferenced_files(pdir, replaced, project.scenes)


def run_rendering(
    store: ProjectStore,
    project_id: str,
    tts_factory: Callable[[], Any],
    settings: Settings,
    before: Project | None = None,
) -> None:
    """動画生成を実行する。tts_factory は TTSProvider を返す。接続先の準備の失敗も failed として記録する。"""
    before = before or store.load(project_id)  # 中止したときに戻す状態（ジョブを始める前）
    try:
        _run_rendering(store, project_id, cancel.Guarded(tts_factory()), settings)
    except cancel.JobCancelled:
        logger.info("動画生成を中止しました（%s）", project_id)
        _restore_after_cancel(store, before, "動画生成")
    except Exception as exc:  # noqa: BLE001
        logger.exception("動画生成に失敗しました（%s）", project_id)
        _fail(store, project_id, "動画生成に失敗しました: " + describe_error(exc))


def _restore_after_cancel(store: ProjectStore, before: Project, what: str) -> None:
    """中止したら、ジョブを始める前の状態に戻す。

    - 動画生成: 「原稿確認待ち」に戻す（完成・失敗の動画を作り直したときも）。作った音声（audio/）は残り、次の動画生成で使う。
    - 原稿作成: 前に原稿があれば前の状態に戻す。初めての原稿作成なら「中止」（failed ＋ cancelled）にしてやり直せるようにする。
    """
    project = store.load(before.id)
    project.progress = None
    project.status = before.status
    project.error = before.error
    project.warning = before.warning
    project.output_file = before.output_file
    project.timings = before.timings
    project.input = before.input  # 「長さを変えて作り直す」で変えた尺も戻す
    project.cancelled = False
    if what == "動画生成" and project.scenes:
        project.status = "script_ready"
        project.error = None
        project.output_file = None
        project.timings.render_started_at = None
        project.timings.render_finished_at = None
    if project.status in RUNNING_STATUSES or (what == "原稿作成" and not project.scenes):
        project.status = "failed"
        project.cancelled = True
        project.error = f"{what}を中止しました。やり直すときは下のボタンを押してください。"
    store.save(project)


def _check_voice(project: Project, provider: Any) -> None:
    """この動画の声が、今の音声合成の接続先にあるか確かめる。"""
    has_text = any(s.narration.strip() for s in project.scenes)
    # 以前の版（AivisSpeech）の声はスタイル ID が VOICEVOX Nemo の ID と重なることがあるので、名前が同じでも使わない
    legacy = project.voice.engine in LEGACY_VOICE_ENGINES
    if has_text and (legacy or not provider.has_voice(project.voice.name)):
        shown = project.voice.label or project.voice.name
        raise AIError(
            f"この動画の声（{shown}）は、今の音声合成の接続先にありません。"
            "原稿確認画面で声を選び直してから、もう一度動画を生成してください。"
        )


def _run_rendering(store: ProjectStore, project_id: str, provider: Any, settings: Settings) -> None:
    project = store.load(project_id)
    _check_voice(project, provider)
    pdir = store.dir(project_id)
    audio_dir = pdir / "audio"
    work_dir = pdir / "work"
    audio_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    find_font(settings.font_path)  # 日本語フォントがなければここで失敗させる

    for scene in project.scenes:
        scene.sentences = [Sentence(text=t) for t in split_sentences(scene.narration)]
    cache_model = provider.cache_model()
    plan = plan_tts(project, pdir, cache_model)
    logger.info(
        "音声: 作り直し %d 文 / 前回の音声を使う %d 文（シーン %s）",
        plan.synth,
        plan.reused,
        ", ".join(map(str, plan.scenes)) or "なし",
    )
    step = tts_step(plan)
    project.status = "rendering"
    project.error = None
    project.output_file = None
    project.progress = Progress(step=step, done=0, total=plan.synth)
    project.timings.render_started_at = time.time()
    project.timings.render_finished_at = None
    store.save(project)

    app_settings = settings_store_for(settings).load()
    bgm = bgm_path_for(store, project, settings)
    # 表紙は設定の背景が変わっていることがあるので、生成のたびに描き直す
    for scene in project.scenes:
        if scene.source in ("cover", "ending"):
            render_cover_scene(store, project, scene, settings, app_settings)

    voice, speed = project.voice.name, project.voice.speed
    project.voice.engine = provider.engine
    ai = project.ai or ProjectAI()
    ai.tts_backend = provider.backend
    ai.tts_model = provider.model
    project.ai = ai
    done = 0
    scene_audio: list[bytes] = []
    timeline: list[list[tuple[str, float]]] = []
    visuals: list[Path] = []
    pads: list[tuple[float, float]] = []
    for scene in project.scenes:
        wavs: list[bytes] = []
        for n, sentence in enumerate(scene.sentences, start=1):
            key = tts_cache_key(sentence.text, voice, speed, cache_model)
            rel = f"audio/{key}.wav"
            path = pdir / rel
            if path.is_file():
                wav = path.read_bytes()
            else:
                try:
                    wav = provider.synthesize(sentence.text, voice, speed)
                except AIError as exc:
                    raise AIError(
                        f"シーン{scene.index + 1}の{n}文目（「{sentence.text[:30]}」）の音声を作れませんでした。{exc}"
                    ) from exc
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(wav)
                tmp.replace(path)
                done += 1
                project.progress = Progress(step=step, done=done, total=plan.synth)
                store.save(project)
            sentence.audio_file = rel
            sentence.duration_sec = wav_duration(wav)
            wavs.append(wav)
        lead, tail = scene_pads(scene, app_settings)
        pads.append((lead, tail))
        audio, scene.duration_sec, visual = _scene_audio_and_visual(pdir, scene, wavs, lead, tail)
        scene_audio.append(audio)
        visuals.append(visual)
        timeline.append([(s.text, s.duration_sec or 0.0) for s in scene.sentences])

    cancel.check()
    project.progress = Progress(step="動画を合成しています", done=0, total=1)
    store.save(project)

    audio_path = work_dir / "audio.wav"
    audio_path.write_bytes(concat_wavs(scene_audio))
    ass_path = work_dir / "subtitles.ass"
    durations = [s.duration_sec or 0.0 for s in project.scenes]
    style = app_settings.subtitle_style()
    events = build_events(timeline, durations, style, subtitles=[s.subtitle for s in project.scenes], pads=pads)
    ass_path.write_text(build_ass(events, style), encoding="utf-8")
    output_name = output_filename(project)
    compose_video(
        visuals,
        durations,
        audio_path,
        ass_path,
        pdir / output_name,
        fonts_dir=style.font_path.parent,
        bgm=bgm,
        bgm_volume=app_settings.bgm_volume / 100,
        bgm_fade_sec=app_settings.bgm_fade_sec,
    )
    remove_previous_output(pdir, project, output_name)

    project.output_file = output_name
    project.last_output_file = output_name
    project.status = "done"
    project.progress = None
    project.timings.render_finished_at = time.time()
    store.save(project)
    remove_unused_audio(pdir, project)


@dataclass
class TTSPlan:
    """動画生成で作り直す音声の見込み。scenes は作り直す文のあるシーンの番号（1 始まり）。"""

    synth: int = 0
    reused: int = 0
    scenes: list[int] = field(default_factory=list)


def plan_tts(project: Project, pdir: Path, cache_model: str) -> TTSPlan:
    """アナウンス原稿・声・速さ・モデルが前回と同じ文は、前回の音声（audio/<キー>.wav）を使う。

    文の分け方は動画生成と同じ split_sentences。字幕表示用原稿は音声に関係しない。
    """
    plan = TTSPlan()
    voice, speed = project.voice.name, project.voice.speed
    for scene in project.scenes:
        needs = False
        for text in split_sentences(scene.narration):
            if (pdir / "audio" / f"{tts_cache_key(text, voice, speed, cache_model)}.wav").is_file():
                plan.reused += 1
            else:
                plan.synth += 1
                needs = True
        if needs:
            plan.scenes.append(scene.index + 1)
    return plan


def tts_step(plan: TTSPlan) -> str:
    return f"音声を作成しています（作り直し {plan.synth} 文 / 前回の音声を使う {plan.reused} 文）"


def remove_previous_output(pdir: Path, project: Project, new_name: str) -> None:
    """作り直しで動画のファイル名が変わったら、このアプリが前に書き出した動画を消す。

    消すのは記録にある前の名前（last_output_file。古い版で作った動画は読み込み時に output.mp4 が入る）だけで、
    利用者が置いたファイルには触れない。前の名前で失敗したときの作業ファイル（.filter.txt・.tmp.mp4）も消す。
    """
    previous = project.last_output_file
    if not previous or Path(previous).name != previous:
        return
    new_path = pdir / new_name
    old_path = pdir / previous
    # Windows は大文字と小文字を区別しないので、「Doc」→「doc」のような変更は同じファイル（今書き出した動画）になる
    same = previous.casefold() == new_name.casefold()
    if not same and old_path.exists() and new_path.exists():
        try:
            same = old_path.samefile(new_path)
        except OSError:
            same = True  # 確かめられないときは消さない
    targets = [old_path.with_suffix(".filter.txt"), old_path.with_name(old_path.stem + ".tmp.mp4")]
    if not same:
        targets.insert(0, old_path)
    for path in targets:
        if not path.is_file():
            continue
        try:
            path.unlink()
        except OSError as exc:
            logger.warning("前の動画を削除できませんでした: %s（%s）", path, exc)


def remove_unused_audio(pdir: Path, project: Project) -> None:
    """audio/ の音声のうち、今のどの文からも使っていないもの（直す前の文の音声など）を消す。"""
    audio_dir = pdir / "audio"
    if not audio_dir.is_dir():
        return
    in_use = {Path(s.audio_file).name for scene in project.scenes for s in scene.sentences if s.audio_file}
    for path in audio_dir.glob("*.wav"):
        if path.name in in_use:
            continue
        try:
            path.unlink()
        except OSError as exc:
            logger.warning("使わなくなった音声を削除できませんでした: %s（%s）", path, exc)


def scene_pads(scene: Scene, app_settings: AppSettings | None = None) -> tuple[float, float]:
    """シーンの（ナレーションの前の間, 読み終わった後の間）。空欄は設定の既定。原稿が空のシーンは今までどおり SCENE_PAD。"""
    if not scene.narration.strip():
        return SCENE_PAD, SCENE_PAD
    lead_default = app_settings.scene_lead_sec if app_settings is not None else SCENE_PAD
    tail_default = app_settings.scene_tail_sec if app_settings is not None else SCENE_PAD
    return (
        scene.lead_sec if scene.lead_sec is not None else lead_default,
        scene.tail_sec if scene.tail_sec is not None else tail_default,
    )


def _scene_audio_and_visual(
    pdir: Path, scene: Scene, wavs: list[bytes], lead: float = SCENE_PAD, tail: float = SCENE_PAD
) -> tuple[bytes, float, Path]:
    """シーンの音声・尺・映像（画像または動画）を決める。

    - AI / 静止画: 原稿あり → ナレーション、原稿なし → silent_sec 秒の無音
    - 動画: 原稿なし → 元の音声で動画の長さ、原稿あり → ナレーション（元の音声は消す）で
      尺は動画とナレーションの長い方（短い動画は最後のコマで止まる）
    """
    speech = build_scene_audio(wavs, lead, tail) if wavs else b""
    speech_sec = scene_duration([s.duration_sec or 0.0 for s in scene.sentences], lead, tail) if wavs else 0.0
    if scene.source == "video" and scene.media_file:
        media = pdir / scene.media_file
        video_sec = scene.media_duration_sec or 0.0
        duration = max(speech_sec, video_sec)
        if wavs:
            audio = (
                concat_wavs([speech, silence_wav(duration - speech_sec)]) if duration > speech_sec else speech
            )
        else:
            audio = extract_audio_wav(media, duration)
        return audio, duration, media
    image = pdir / (scene.image_file or "")
    if wavs:
        return speech, speech_sec, image
    return silence_wav(scene.silent_sec), scene.silent_sec, image
