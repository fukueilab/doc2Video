"""Gemini による解説原稿とテキストカードの生成（構造化出力）。"""

from __future__ import annotations

import contextvars
import json
import logging
import time
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from doc2video.ai.local_llm import DEFAULT_MAX_TOKENS, DEFAULT_N_CTX
from doc2video.errors import AIError
from doc2video.ingest.text import split_script_scenes, split_sentences

logger = logging.getLogger(__name__)

CHARS_PER_MINUTE = 300
CHARS_PER_SCENE = 300  # 目安のシーン数を決める1シーンあたりの字数
AUTO_MAX_MINUTES = 60  # 「おまかせ」（尺を決めない）ときの上限の目安（Google の接続先）
# ローカル（GGUF）は出力のトークン数（max_tokens）とコンテキスト（n_ctx）に収まる長さに制限する。
# 日本語の原稿は JSON・見出し・箇条書きを含めて 1 字あたり約 1 トークンとみなす。
# 根拠（2026-11-22・gemma-4 E2B の実測）: 出力 6,144 トークンで原稿 7,808 字（0.79 トークン/字）。
# 実測した値より少し余裕を持たせて 1.0 にする
LOCAL_TOKENS_PER_CHAR = 1.0
# 値の正本は local_llm（llama-cpp-python は使うときに読み込むので、ここで import しても重くない）
LOCAL_DEFAULT_MAX_TOKENS = DEFAULT_MAX_TOKENS
LOCAL_DEFAULT_N_CTX = DEFAULT_N_CTX
# 指示文・JSON schema の分（資料の本文以外にプロンプトが使うトークンの見込み）
LOCAL_PROMPT_OVERHEAD_TOKENS = 1500


def auto_max_minutes(
    backend: str,
    max_tokens: int | None = None,
    n_ctx: int | None = None,
    input_tokens: int = 0,
    cpm: int | None = None,
) -> int:
    """「おまかせ」の上限（分）。Google は 60 分。

    ローカルは、出力の上限（max_tokens）と、扱える量（n_ctx）から入力（資料＋指示文）を引いた残りの
    小さいほうに収まる長さ（既定で 60 分。LocalLLM の生成時の判定と同じ考え方）。
    """
    if backend != "local":
        return AUTO_MAX_MINUTES
    tokens = max_tokens if max_tokens is not None else LOCAL_DEFAULT_MAX_TOKENS
    ctx = n_ctx if n_ctx is not None else LOCAL_DEFAULT_N_CTX
    budget = min(tokens, ctx - max(0, input_tokens) - LOCAL_PROMPT_OVERHEAD_TOKENS)
    minutes = int(budget / LOCAL_TOKENS_PER_CHAR / (cpm or chars_per_minute()))
    return max(1, min(AUTO_MAX_MINUTES, minutes))


def _input_tokens(llm: Any, source: str) -> int:
    """資料のトークン数。モデルで数えられなければ字数から見込む。"""
    if not source:
        return 0
    count = getattr(llm, "count_tokens", None)
    if callable(count):
        try:
            return int(count(source))
        except Exception as exc:  # noqa: BLE001 - 数えられなくても見込みで続ける
            logger.warning("資料のトークン数を数えられませんでした（字数から見込みます）: %s", exc)
    return int(len(source) * LOCAL_TOKENS_PER_CHAR)


def provider_auto_max_minutes(provider: Any, source: str = "") -> int:
    """接続先（ScriptProvider）の「おまかせ」の上限（分）。ローカルは資料（source）の長さも考える。"""
    backend = str(getattr(provider, "backend", ""))
    if backend != "local":
        return AUTO_MAX_MINUTES
    llm = getattr(provider, "llm", None)
    return auto_max_minutes(
        backend,
        getattr(llm, "max_tokens", None),
        getattr(llm, "n_ctx", None),
        _input_tokens(llm, source),
    )


def auto_length_guide(max_minutes: int) -> str:
    return (
        f"資料の内容を過不足なく説明するのに必要な長さで（最大 {max_minutes} 分"
        f"＝約{max_minutes * chars_per_minute():,}字まで）"
    )


# 原稿の長さの調整: 合計が目標からこの割合以上離れたら調整する（pipeline の警告と同じ 30%）
LENGTH_TOLERANCE = 0.3
SCENE_TOLERANCE = 0.15  # シーンごとの目標からこの割合以内なら、そのシーンは調整しない
FIT_ROUNDS = 2
FIT_ROUNDS_LOCAL = 1  # ローカルは書き足しだけを1周（長すぎるときは AI を呼ばずに文の切れ目で削る）
MIN_SCENE_CHARS = 80
ADJUST_SOURCE_CHARS = 6000  # 調整のときに渡す元の資料の字数の上限（ローカルモデルの文脈長に収めるため）
MAX_BULLETS = 3
FALLBACK_TITLE_CHARS = 40

SYSTEM_INSTRUCTION = (
    "あなたは解説動画の構成作家です。ナレーション原稿は、です・ます調の自然な話し言葉で書きます。"
    "記号・URL・括弧書き・箇条書きの記号は読み上げない形に言い換え、数字や略語は読み上げやすく書きます。"
    "原稿は音声でそのまま読み上げられるので、見出しや『シーン1』などの指示語は原稿に入れません。"
)
# 設定画面で変えた共通の指示。原稿作成のジョブが自分のスレッド（コンテキスト）で設定する。空なら SYSTEM_INSTRUCTION
_system_instruction: contextvars.ContextVar[str] = contextvars.ContextVar("system_instruction", default="")


def system_instruction() -> str:
    """AI の呼び出しに渡す共通の指示（システムプロンプト）。"""
    return _system_instruction.get() or SYSTEM_INSTRUCTION


def use_system_instruction(text: str) -> contextvars.Token[str]:
    """このスレッド（コンテキスト）の AI の呼び出しで使う共通の指示を決める。空ならアプリの初期値。"""
    return _system_instruction.set(text or "")


def reset_system_instruction(token: contextvars.Token[str]) -> None:
    _system_instruction.reset(token)


# 1 分あたりの字数。原稿作成のジョブが自分のスレッドで設定する
_chars_per_minute: contextvars.ContextVar[int] = contextvars.ContextVar("chars_per_minute", default=CHARS_PER_MINUTE)


def chars_per_minute() -> int:
    return _chars_per_minute.get()


def use_chars_per_minute(value: int) -> contextvars.Token[int]:
    return _chars_per_minute.set(value or CHARS_PER_MINUTE)


def reset_chars_per_minute(token: contextvars.Token[int]) -> None:
    _chars_per_minute.reset(token)


# 一時的な失敗（接続切れ・429 など）に備えた再試行の回数と待ち時間（秒）。テストでは待ち時間を 0 にする
TEXT_RETRIES = 2
TEXT_RETRY_WAIT_SEC = 2.0


def _generate(client: Any, **kwargs: Any) -> Any:
    """generate_content を呼ぶ。失敗したら TEXT_RETRIES 回まで再試行する。"""
    for attempt in range(TEXT_RETRIES + 1):
        try:
            return client.models.generate_content(**kwargs)
        except Exception as exc:  # noqa: BLE001 - 一時的な失敗は再試行する
            if attempt >= TEXT_RETRIES:
                raise
            logger.warning(
                "原稿作成の呼び出しに失敗したため再試行します（%d/%d）: %s", attempt + 1, TEXT_RETRIES, exc
            )
            if TEXT_RETRY_WAIT_SEC:
                time.sleep(TEXT_RETRY_WAIT_SEC * (attempt + 1))
    raise AssertionError("unreachable")


class Card(BaseModel):
    title: str
    bullets: list[str] = Field(default_factory=list)


class SceneDraft(BaseModel):
    narration: str
    card: Card | None = None
    page: int | None = None


def target_chars(minutes: int, cpm: int | None = None) -> int:
    """目標の尺（分）から原稿全体の目標文字数を決める。"""
    return minutes * (cpm or chars_per_minute())


def _ask(
    provider: Any, prompt: str, schema: dict[str, Any], pdf: bytes | None = None, *, strict: bool = False
) -> list[dict[str, Any]]:
    # strict は頼むときだけ渡す（strict を受け取らない接続先とも動くように）
    extra: dict[str, Any] = {"strict": True} if strict else {}
    return _parse_json_list(
        provider.generate_json(prompt, schema, system=system_instruction(), pdf=pdf, **extra)
    )


# 小さいローカルモデルは空の配列を返しがちなので、件数の下限（分かる場合は件数そのもの）を schema で指定する
_SCENES_SCHEMA = {
    "type": "array",
    "minItems": 1,
    "items": {
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": "スライドの見出し（20字以内）"},
            "bullets": {"type": "array", "items": {"type": "string"}, "maxItems": MAX_BULLETS},
            "narration": {"type": "string", "description": "このシーンで読み上げる原稿"},
        },
        "required": ["title", "bullets", "narration"],
    },
}

_CARDS_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "bullets": {"type": "array", "items": {"type": "string"}, "maxItems": MAX_BULLETS},
        },
        "required": ["title", "bullets"],
    },
}

_PAGES_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "page": {"type": "integer", "description": "1 始まりのページ番号"},
            "narration": {"type": "string"},
        },
        "required": ["page", "narration"],
    },
}


def _counted(schema: dict[str, Any], count: int) -> dict[str, Any]:
    """配列の件数をちょうど count 件にした schema。"""
    return {**schema, "minItems": count, "maxItems": count}


def _parse_json_list(text: str | None) -> list[dict[str, Any]]:
    if not text:
        raise AIError("AI から原稿が返ってきませんでした（安全フィルタでブロックされた可能性があります）。")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise AIError("AI の応答を JSON として読み取れませんでした。もう一度お試しください。") from exc
    if isinstance(data, dict):
        # {"scenes": [...]} のように包まれて返ってきた場合も受け付ける
        lists = [v for v in data.values() if isinstance(v, list)]
        data = lists[0] if lists else [data]
    if not isinstance(data, list) or not all(isinstance(x, dict) for x in data):
        raise AIError("AI の応答の形式が想定と違います。もう一度お試しください。")
    return data


def one_line(value: Any) -> str:
    """見出しなど1行で表示する文字列にする（AI が入れた改行・連続する空白を1つの空白にする）。"""
    return " ".join(str(value or "").split())


def _card_from(item: dict[str, Any]) -> Card:
    bullets = [one_line(b) for b in (item.get("bullets") or []) if one_line(b)]
    return Card(title=one_line(item.get("title")), bullets=bullets[:MAX_BULLETS])


def _fallback_card(narration: str) -> Card:
    sentences = split_sentences(narration)
    title = sentences[0][:FALLBACK_TITLE_CHARS] if sentences else ""
    return Card(title=title, bullets=[])


def generate_cards(provider: Any, narrations: list[str]) -> list[Card]:
    """各シーンの原稿からカード（見出し＋箇条書き）を作る。失敗時は最初の文を見出しにする。"""
    if not narrations:
        return []
    listing = "\n\n".join(f"### シーン{i + 1}\n{n}" for i, n in enumerate(narrations))
    prompt = (
        f"次の {len(narrations)} 個のシーンの原稿それぞれについて、スライドに表示する見出し（20字以内）と"
        f"要点の箇条書き（最大{MAX_BULLETS}個、各20字以内）を作ってください。"
        f"出力はシーンと同じ順序・同じ件数（{len(narrations)} 件）の配列にしてください。\n\n{listing}"
    )
    try:
        items = _ask(provider, prompt, _counted(_CARDS_SCHEMA, len(narrations)))
        if len(items) != len(narrations):
            raise AIError(f"カードの件数が合いません（{len(items)} / {len(narrations)}）")
        cards = [_card_from(item) for item in items]
    except Exception as exc:  # noqa: BLE001 - カードは補助情報なので失敗しても処理を続ける
        logger.warning("カード生成に失敗したため、最初の文を見出しにします: %s", exc)
        return [_fallback_card(n) for n in narrations]
    return [card if card.title else _fallback_card(n) for card, n in zip(cards, narrations, strict=True)]


def _generate_from_text(
    provider: Any, text: str, target_minutes: int | None, rewrite: bool
) -> list[SceneDraft]:
    source_label = "台本" if rewrite else "資料"
    if target_minutes is None:
        guide = auto_length_guide(provider_auto_max_minutes(provider, text))
        length = (
            f"次の{source_label}をもとに、解説動画の構成と原稿を作ってください。\n"
            f"- 原稿の長さは、{guide}にし、内容の重さに応じてシーンごとに配分してください。\n"
            f"- シーンは内容のまとまりごとに分け、1シーンの原稿は約{CHARS_PER_SCENE}字を目安にします。"
        )
    else:
        chars = target_chars(target_minutes)
        scenes_guide = max(1, round(chars / CHARS_PER_SCENE))
        per_scene = round(chars / scenes_guide)
        length = (
            f"次の{source_label}をもとに、約{target_minutes}分の解説動画の構成と原稿を作ってください。\n"
            f"- 原稿全体の文字数は約{chars}字（±10%）にし、内容の重さに応じてシーンごとに配分してください。\n"
            f"- シーンは内容のまとまりごとに分け、目安は {scenes_guide} シーン前後、1シーンの原稿は約{per_scene}字です。"
        )
    prompt = (
        length + "短すぎる原稿にせず、説明・具体例・補足を話し言葉で十分に書いてください。\n"
        f"- 各シーンに、スライドに表示する見出し（20字以内）と要点の箇条書き（最大{MAX_BULLETS}個、各20字以内）を付けてください。\n"
        "- 元の内容にない事実を付け加えないでください。\n\n"
        f"# {source_label}\n{text}"
    )
    items = _ask(provider, prompt, _SCENES_SCHEMA)
    scenes = [
        SceneDraft(narration=str(item.get("narration") or "").strip(), card=_card_from(item))
        for item in items
    ]
    if not scenes:
        raise AIError("AI が原稿を1つも作れませんでした。入力内容を見直してください。")
    for scene in scenes:
        if scene.card and not scene.card.title:
            scene.card = _fallback_card(scene.narration)
    return scenes


def _page_listing(page_texts: list[str]) -> str:
    return "\n\n".join(
        f"## {i} ページ目\n{text.strip() or '（このページには文字がありません）'}"
        for i, text in enumerate(page_texts, start=1)
    )


def _generate_from_pdf(
    provider: Any,
    pdf_bytes: bytes | None,
    page_count: int,
    target_minutes: int | None,
    exclude_pages: list[int] | None = None,
    page_texts: list[str] | None = None,
) -> list[SceneDraft]:
    chars = target_chars(target_minutes) if target_minutes is not None else None
    excluded = sorted(set(exclude_pages or []))
    use_pdf = bool(getattr(provider, "supports_pdf", True)) and pdf_bytes is not None
    if not use_pdf and page_texts is None:
        raise ValueError("PDF を直接読めない接続先では page_texts が必要です")
    source = (
        f"添付の PDF（全{page_count}ページ）"
        if use_pdf
        else f"下にページごとの文字を書き出した資料（全{page_count}ページ）"
    )
    if chars is None:
        listing = "" if use_pdf else _page_listing(page_texts or [])
        guide = auto_length_guide(provider_auto_max_minutes(provider, listing))
        length = f"- 原稿の長さは、{guide}にし、ページの情報量に応じて配分してください。\n"
        about = ""
    else:
        length = f"- 原稿全体の文字数は約{chars}字（±10%）にし、ページの情報量に応じて配分してください。\n"
        about = f"約{target_minutes}分の"
    prompt = (
        f"{source}を1ページずつ映しながら解説する、{about}動画の"
        "ナレーション原稿を書いてください。\n"
        f"- 必ず全{page_count}ページ分、page=1 から page={page_count} まで1件ずつ、合計{page_count}件を出力してください。\n"
        + length
        + "- 文字がないページは画像の内容を説明してください。説明することがなければ narration は空文字にしてください。\n"
        "- ページにない事実を付け加えないでください。"
    )
    if excluded:
        listed = "、".join(str(n) for n in excluded)
        prompt += (
            f"\n- {listed} ページ目は動画で使いません。これらのページも1件として出力しますが narration は空文字にし、"
            "文字数の配分から外してください"
            + (f"（残りのページで約{chars}字にします）。" if chars is not None else "。")
        )
    if not use_pdf:
        prompt += (
            "\n- 文字のないページは narration を空文字にしてください。\n\n# 資料（ページごとの文字）\n"
            + _page_listing(page_texts or [])
        )
    last_count = 0
    for attempt in range(2):
        # 2 回目は出力の形を制限して頼む（schema の minItems / maxItems で件数が必ず合う）
        items = _ask(
            provider,
            prompt,
            _counted(_PAGES_SCHEMA, page_count),
            pdf=pdf_bytes if use_pdf else None,
            strict=attempt > 0,
        )
        last_count = len(items)
        if last_count != page_count:
            logger.warning(
                "PDF 原稿の件数がページ数と合いません（%d / %d）。再試行します。", last_count, page_count
            )
            continue
        by_page: dict[int, str] = {}
        for pos, item in enumerate(items, start=1):
            try:
                page = int(item.get("page", pos))
            except (TypeError, ValueError):
                page = pos
            by_page[page] = str(item.get("narration") or "").strip()
        if sorted(by_page) != list(range(1, page_count + 1)):
            # ページ番号がおかしい場合は出力順をページ順とみなす
            by_page = {
                pos: str(item.get("narration") or "").strip() for pos, item in enumerate(items, start=1)
            }
        return [SceneDraft(narration=by_page[p], page=p) for p in range(1, page_count + 1)]
    raise AIError(
        f"AI が返した原稿の件数（{last_count} 件）が PDF のページ数（{page_count} ページ）と合いませんでした。"
        "原稿作成をやり直してください。"
    )


_ADJUST_SCHEMA = {
    "type": "object",
    "properties": {"narration": {"type": "string", "description": "書き直したナレーション原稿"}},
    "required": ["narration"],
}


def _fit_length(
    provider: Any,
    drafts: list[SceneDraft],
    target: int,
    *,
    source_text: str | None = None,
    page_texts: list[str] | None = None,
    pdf_bytes: bytes | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> None:
    """原稿の合計が目標から LENGTH_TOLERANCE 以上離れていれば、シーンごとに長さの調整を頼む（最大 FIT_ROUNDS 回）。

    小さいローカルモデルは目標の字数を指示しても短い原稿しか書かないことがあるため。調整に失敗したシーンは元のまま。
    ローカルでは AI の書き直しが遅く効きも弱いので、長すぎるときは AI を呼ばずに文の切れ目で削り
    （trim_to_length）、短すぎるときだけ、短いシーンに書き足しを FIT_ROUNDS_LOCAL 周頼む。
    """
    use_pdf = pdf_bytes is not None and bool(getattr(provider, "supports_pdf", True))
    local = getattr(provider, "backend", None) == "local"
    if local:
        total = sum(len(d.narration) for d in drafts)
        if total > target * (1 + LENGTH_TOLERANCE):
            trim_to_length(drafts, target)
            return
    # ここに来るとき、ローカルは短すぎる（または範囲内）だけ。合計が短いと目安は字数の割合で配分するので、
    # 頼むのは目安より短いシーンへの書き足しだけになる
    for _round in range(FIT_ROUNDS_LOCAL if local else FIT_ROUNDS):
        total = sum(len(d.narration) for d in drafts)
        if total == 0 or abs(total - target) <= target * LENGTH_TOLERANCE:
            return
        todo = []
        for d in drafts:
            if not d.narration:
                continue
            want = max(MIN_SCENE_CHARS, round(target * len(d.narration) / total))
            if abs(len(d.narration) - want) > want * SCENE_TOLERANCE:
                todo.append((d, want))
        round_started = time.perf_counter()
        for n, (draft, want) in enumerate(todo, start=1):
            if on_progress is not None:
                on_progress(f"原稿の長さを調整しています（{n}/{len(todo)}）")
            verb = "書き足して" if len(draft.narration) < want else "短くして"
            how = (
                "説明を詳しくする・具体例や補足を加える・言い換えるなどして"
                if len(draft.narration) < want
                else "要点を残して"
            )
            if draft.page is not None and page_texts is not None and draft.page <= len(page_texts):
                context = f"# このページの資料\n{page_texts[draft.page - 1].strip() or '（文字なし）'}"
            elif draft.page is not None and use_pdf:
                context = f"# 資料\n添付の PDF の {draft.page} ページ目"
            else:
                context = f"# 資料\n{(source_text or '')[:ADJUST_SOURCE_CHARS]}"
            prompt = (
                f"次のナレーション原稿を、内容と話し言葉（です・ます調）の調子を保ったまま、"
                f"{how}約{want}字（±10%）に{verb}ください。資料にない事実は加えないでください。\n\n"
                f"{context}\n\n# 原稿（今は {len(draft.narration)} 字）\n{draft.narration}"
            )
            try:
                pdf = pdf_bytes if (use_pdf and draft.page is not None and page_texts is None) else None
                text = provider.generate_json(prompt, _ADJUST_SCHEMA, system=system_instruction(), pdf=pdf)
                data = json.loads(text)
                narration = str(data.get("narration") or "").strip() if isinstance(data, dict) else ""
            except Exception as exc:  # noqa: BLE001 - 調整は補助なので、失敗したら元の原稿のまま続ける
                logger.warning("原稿の長さの調整に失敗したため、元の原稿のままにします: %s", exc)
                continue
            if narration:
                draft.narration = narration
        logger.info(
            "原稿の長さを調整しました（%d 周目・%d シーン・%.1f 秒・合計 %d 字 → %d 字・目標 %d 字）",
            _round + 1,
            len(todo),
            time.perf_counter() - round_started,
            total,
            sum(len(d.narration) for d in drafts),
            target,
        )


# 削るときに文の切れ目とみなす末尾（句点・感嘆符・疑問符と、それに続く閉じ括弧）
_SENTENCE_ENDINGS = ("。", "！", "？", "!", "?", "」", "』", "）", ")")


def _trim_narration(text: str, want: int) -> str:
    """文の切れ目で want 字に近い長さまで削る。最初の1文は必ず残し、元の区切り（改行など）は保つ。"""
    if len(text) <= want:
        return text
    # 各文の終わりの位置（元の文字列の中）を求め、そこまでを切り出す（間の改行・空白をそのまま保つ）
    ends: list[int] = []
    pos = 0
    # 長い文を読点で分けないようにする（読点の途中で切ると「〜する、」のように文が終わらないため）
    for sentence in split_sentences(text, max_len=len(text) + 1):
        found = text.find(sentence, pos)
        if found < 0:  # 見つからないことはないはずだが、念のため削らずに返す
            return text
        pos = found + len(sentence)
        # 文の途中の改行で区切られた部分（句点などで終わらない）は切れ目にしない。最初の1文は例外
        if not ends or sentence.endswith(_SENTENCE_ENDINGS):
            ends.append(pos)
    if not ends:
        return text
    keep = ends[0]
    for end in ends[1:]:
        if end <= want:
            keep = end
            continue
        # 超える文を足したときのほうが want に近ければ、その文まで残す
        if end - want < want - keep:
            keep = end
        break
    return text[:keep].rstrip()


def trim_to_length(drafts: list[SceneDraft], target: int) -> None:
    """AI を呼ばずに、各シーンの原稿を文の切れ目で削って合計を target 字に近づける（その場で書き換える）。

    シーンごとの目安は今の字数の割合で配分する（_fit_length と同じ計算）。空の原稿はそのまま。
    """
    total = sum(len(d.narration) for d in drafts)
    if total <= target or total == 0:
        return
    scenes = 0
    for d in drafts:
        if not d.narration:
            continue
        want = max(MIN_SCENE_CHARS, round(target * len(d.narration) / total))
        trimmed = _trim_narration(d.narration, want)
        if trimmed != d.narration:
            d.narration = trimmed
            scenes += 1
    logger.info(
        "原稿を文の切れ目で短くしました（%d シーン・合計 %d 字 → %d 字・目標 %d 字）",
        scenes,
        total,
        sum(len(d.narration) for d in drafts),
        target,
    )


def _log_drafts(step: str, started: float, drafts: list[SceneDraft], target: int | None = None) -> None:
    """工程（下書き・カード）の秒数と、できた原稿の量をログに出す。"""
    total = sum(len(d.narration) for d in drafts)
    goal = f"・目標 {target} 字" if target is not None else ""
    logger.info(
        "%s（%.1f 秒・%d シーン・合計 %d 字%s）",
        step,
        time.perf_counter() - started,
        len(drafts),
        total,
        goal,
    )


def generate_scenes(
    provider: Any,
    *,
    kind: str,
    text: str | None = None,
    pdf_bytes: bytes | None = None,
    page_count: int | None = None,
    script_mode: str | None = None,
    target_minutes: int | None = 3,
    exclude_pages: list[int] | None = None,
    page_texts: list[str] | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> list[SceneDraft]:
    """入力の種類に応じてシーンごとの原稿を作る。target_minutes=None は「おまかせ」（上限は provider_auto_max_minutes）。

    provider は ScriptProvider（doc2video.ai.providers）。PDF を直接読めない接続先（ローカル）では
    page_texts（ページごとの文字）をプロンプトに入れる。目標の尺に合わなくても1回目の原稿をそのまま返す
    （長さの調整 _fit_length / trim_to_length は自動では行わない。合わないときは pipeline が注意を出す）。
    on_progress は互換のために受け取るだけで、今は使わない。
    """
    target = target_chars(target_minutes) if target_minutes is not None else None
    started = time.perf_counter()
    if kind == "pdf":
        if not page_count or (pdf_bytes is None and page_texts is None):
            raise ValueError("PDF の入力には page_count と pdf_bytes（または page_texts）が必要です")
        drafts = _generate_from_pdf(
            provider, pdf_bytes, page_count, target_minutes, exclude_pages, page_texts
        )
        _log_drafts("原稿の下書きを作りました", started, drafts, target)
        return drafts
    if text is None:
        raise ValueError("文章・台本の入力には text が必要です")
    if kind == "script" and script_mode == "verbatim":
        narrations = split_script_scenes(text)
        cards = generate_cards(provider, narrations)
        drafts = [SceneDraft(narration=n, card=c) for n, c in zip(narrations, cards, strict=True)]
        _log_drafts("台本からカードを作りました", started, drafts)
        return drafts
    if kind in ("text", "script"):
        drafts = _generate_from_text(provider, text, target_minutes, rewrite=(kind == "script"))
        _log_drafts("原稿の下書きを作りました", started, drafts, target)
        return drafts
    raise ValueError(f"未対応の入力種別です: {kind}")


class CoverDraft(BaseModel):
    title: str
    subtitle: str = ""
    intro: str = ""


_COVER_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string", "description": "表紙のタイトル（25字以内）"},
        "subtitle": {"type": "string", "description": "表紙のサブタイトル（35字以内。なければ空文字）"},
        "intro": {"type": "string", "description": "表紙で読み上げる短い紹介文（60〜120字）"},
    },
    "required": ["title", "subtitle", "intro"],
}


def generate_cover(
    provider: Any,
    *,
    text: str | None = None,
    pdf_bytes: bytes | None = None,
    fallback_title: str = "",
) -> CoverDraft:
    """資料から表紙のタイトル・サブタイトル・紹介文を作る。失敗したらタイトル＝fallback_title で続ける。"""
    prompt = (
        "次の資料を解説する動画の表紙を作ります。表紙に大きく表示するタイトル（25字以内）と、"
        "内容を補うサブタイトル（35字以内）、表紙を映している間に読み上げる短い紹介文"
        "（「この動画では〜をご紹介します」のような 60〜120 字の話し言葉）を作ってください。"
        "資料にない事実は入れないでください。"
    )
    use_pdf = pdf_bytes is not None and bool(getattr(provider, "supports_pdf", True))
    if not use_pdf:
        prompt = f"{prompt}\n\n# 資料\n{(text or '')[:20000]}"
    started = time.perf_counter()
    try:
        item = _ask(provider, prompt, _COVER_SCHEMA, pdf=pdf_bytes if use_pdf else None)[0]
        draft = CoverDraft(
            title=one_line(item.get("title")) or fallback_title,
            subtitle=one_line(item.get("subtitle")),
            intro=str(item.get("intro") or "").strip(),
        )
    except Exception as exc:  # noqa: BLE001 - 表紙は補助なので失敗しても処理を続ける
        logger.warning("表紙の生成に失敗したため、プロジェクト名をタイトルにします: %s", exc)
        return CoverDraft(title=fallback_title)
    logger.info("表紙を作りました（%.1f 秒）", time.perf_counter() - started)
    return draft


MIN_CHAPTERS, MAX_CHAPTERS = 2, 8
MIN_SCENES_FOR_CHAPTERS = 4  # AI のシーンがこれより少ない動画には目次を付けない
CHAPTER_TITLE_CHARS = 25


class ChapterDraft(BaseModel):
    title: str
    start: int  # この章が始まる AI のシーンの番号（1 始まり）


_CHAPTERS_SCHEMA = {
    "type": "array",
    "minItems": MIN_CHAPTERS,
    "maxItems": MAX_CHAPTERS,
    "items": {
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": f"章の名前（{CHAPTER_TITLE_CHARS}字以内）"},
            "start": {"type": "integer", "description": "この章が始まるシーンの番号（1 始まり）"},
        },
        "required": ["title", "start"],
    },
}


def parse_chapters(items: list[dict[str, Any]], scene_count: int) -> list[ChapterDraft] | None:
    """AI の答えを章の一覧にする。使えない答え（章の数が合わない・始まりが1番でない・昇順でない・範囲外）は None。"""
    chapters: list[ChapterDraft] = []
    for item in items:
        start = item.get("start")
        if isinstance(start, bool) or not isinstance(start, int):
            return None
        chapters.append(ChapterDraft(title=one_line(item.get("title"))[:CHAPTER_TITLE_CHARS], start=start))
    if not MIN_CHAPTERS <= len(chapters) <= MAX_CHAPTERS:
        return None
    if chapters[0].start != 1 or chapters[-1].start > scene_count:
        return None
    if any(a.start >= b.start for a, b in zip(chapters, chapters[1:], strict=False)):
        return None
    return chapters


def generate_chapters(provider: Any, summaries: list[str]) -> list[ChapterDraft] | None:
    """作ったシーン（1 行ずつの要約）を見て、動画を 2〜8 の章に分ける。

    目次は補助なので、失敗・使えない答えのときは None を返す（原稿作成は続ける）。
    """
    count = len(summaries)
    if count < MIN_SCENES_FOR_CHAPTERS:
        return None
    listing = "\n".join(f"{i}. {s}" for i, s in enumerate(summaries, start=1))
    prompt = (
        f"次は、解説動画の {count} 個のシーンの一覧です（番号. 内容）。動画全体を内容のまとまりごとに"
        f"{MIN_CHAPTERS}〜{min(MAX_CHAPTERS, count)} 個の章に分けてください。"
        f"各章に、名前（{CHAPTER_TITLE_CHARS}字以内）と、その章が始まるシーンの番号を付けます。"
        "最初の章は必ず 1 番のシーンから始め、章の始まりは小さい順にしてください。"
        f"\n\n# シーン\n{listing}"
    )
    started = time.perf_counter()
    try:
        chapters = parse_chapters(_ask(provider, prompt, _CHAPTERS_SCHEMA), count)
    except Exception as exc:  # noqa: BLE001 - 目次は補助なので失敗しても処理を続ける
        logger.warning("目次の章分けに失敗したため、目次を作りません: %s", exc)
        return None
    if chapters is None:
        logger.warning("AI の章分けが使えない形だったため、目次を作りません")
        return None
    logger.info("章に分けました（%d 章・%.1f 秒）", len(chapters), time.perf_counter() - started)
    return chapters
