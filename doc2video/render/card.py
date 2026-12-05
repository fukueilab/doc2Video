"""テキストカード（見出し＋箇条書き）の描画と、PDF ページ画像の 16:9 への収め込み。"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from doc2video.ai.script import Card
from doc2video.render.subtitles import MAX_HANG, NO_LINE_START, tokens

logger = logging.getLogger(__name__)

WIDTH, HEIGHT = 1920, 1080
BACKGROUND = (246, 248, 252)
PDF_BACKGROUND = (255, 255, 255)
ACCENT = (37, 99, 235)
TITLE_COLOR = (17, 24, 39)
BODY_COLOR = (55, 65, 81)
MARGIN_X = 140
TITLE_SIZE = 84
TITLE_MIN_SIZE = 60  # 見出しが 2 行に入らないとき、ここまで小さくする
TITLE_MAX_LINES = 2
BULLET_SIZE = 56
BULLET_MIN_SIZE = 40  # 箇条書きが入りきらないとき、ここまで小さくする
BULLET_LINE_HEIGHT = 1.45
BULLET_GAP = 30
# 字幕の帯（画面下部）と重ならないよう、本文はこの高さまでに収める
CONTENT_BOTTOM = 820

_FONT_CANDIDATES = [
    # Windows: 游ゴシック → メイリオ
    "YuGothB.ttc",
    "YuGothM.ttc",
    "meiryo.ttc",
    "NotoSansJP-VF.ttf",
    "NotoSansJP-Regular.ttf",
    "NotoSansCJK-Regular.ttc",
    "NotoSansCJKjp-Regular.otf",
]
_FONT_DIRS = [
    Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
    Path.home() / "AppData/Local/Microsoft/Windows/Fonts",
    Path("/usr/share/fonts/opentype/noto"),
    Path("/usr/share/fonts/truetype/noto"),
    Path("/usr/share/fonts/noto-cjk"),
    Path("/System/Library/Fonts"),
]


def find_font(explicit: str | None = None) -> Path:
    """日本語フォントを探す。見つからなければ FileNotFoundError。"""
    if explicit:
        path = Path(explicit)
        if path.is_file():
            return path
        raise FileNotFoundError(f"D2V_FONT_PATH のフォントが見つかりません: {explicit}")
    for name in _FONT_CANDIDATES:
        for d in _FONT_DIRS:
            path = d / name
            if path.is_file():
                return path
    raise FileNotFoundError(
        "日本語フォントが見つかりません。游ゴシック・メイリオ・Noto Sans JP のいずれかを入れるか、"
        "D2V_FONT_PATH にフォントファイルを指定してください。"
    )


def font_family_name(font_path: Path) -> str:
    """字幕（libass）に渡すフォント名。"""
    try:
        return ImageFont.truetype(str(font_path), 20).getname()[0]
    except OSError:
        return "Sans"


def wrap_for_card(
    text: str, measure: Callable[[str], float], limit: float, hang_room: float | None = None
) -> list[str]:
    """1段落を幅 limit に合わせて左から詰めて折り返す。

    英数字のまとまりは途中で切らず（1行より長い単語だけ文字で切る）、行頭に来てはいけない文字（「、」「。」など）は
    前の行にぶら下げる（2 文字まで、かつ右の余白 hang_room に収まる範囲。収まらなければ、行頭禁則でない文字まで
    戻ったところで分けて次の行へ送る）。hang_room が None なら余白の幅は確かめない。
    """
    lines: list[str] = []
    current = ""
    hang = 0
    for token in tokens(text):
        if not current and token.isspace():
            continue
        if measure(current + token) <= limit:
            current += token
            continue
        if token in NO_LINE_START and current:
            # 前の行の最後から、行頭禁則でない文字まで戻ったところで分ける（「」」」」が続いても行頭に来ないように）
            split = len(current) - 1
            while split > 0 and current[split] in NO_LINE_START:
                split -= 1
            fits_in_room = hang_room is None or measure(current + token) <= limit + hang_room
            if (hang < MAX_HANG and fits_in_room) or split == 0:
                current += token  # 行頭禁則: 前の行にぶら下げる
                hang += 1
                continue
            lines.append(current[:split])
            current = current[split:] + token
            hang = 0
            continue
        if measure(token) > limit:
            for ch in token:  # 1行に収まらない長い単語（URL など）は文字単位で折り返す
                if measure(current + ch) > limit and current:
                    lines.append(current)
                    current = ""
                current += ch
            hang = 0
            continue
        if current:
            lines.append(current.rstrip())
        current = token.lstrip()
        hang = 0
    if current:
        lines.append(current)
    return lines


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    """幅に合わせて折り返す。文字列中の改行は行の区切りとして扱う（改行を含む文字列は幅を測れないため）。"""
    lines: list[str] = []
    for paragraph in text.splitlines():
        paragraph = "".join(ch for ch in paragraph if ch.isprintable())  # タブなどの制御文字は描かない
        # ぶら下げは、画面の右の余白（MARGIN_X）の 8 割まで（画面の外にはみ出さないように）
        lines.extend(
            wrap_for_card(
                paragraph, lambda s: draw.textlength(s, font=font), max_width, hang_room=MARGIN_X * 0.8
            )
        )
    return [line for line in lines if line.strip()]


def _ellipsize(draw: ImageDraw.ImageDraw, line: str, font: ImageFont.FreeTypeFont, max_width: int) -> str:
    """入りきらなかったことが分かるよう、行の最後を「…」にする（幅に収まるまで末尾を削る）。"""
    text = line.rstrip()
    while text and draw.textlength(text + "…", font=font) > max_width:
        text = text[:-1]
    return text + "…"


def _fit_title(
    draw: ImageDraw.ImageDraw, title: str, font_path: Path, max_width: int
) -> tuple[list[str], ImageFont.FreeTypeFont, int]:
    """見出しを 2 行に収める。入らなければ文字を小さくし（最小 TITLE_MIN_SIZE）、それでも入らなければ 2 行目の最後を「…」。"""
    size = TITLE_SIZE
    while True:
        font = ImageFont.truetype(str(font_path), size)
        lines = _wrap(draw, title, font, max_width)
        if len(lines) <= TITLE_MAX_LINES or size <= TITLE_MIN_SIZE:
            break
        size = max(TITLE_MIN_SIZE, size - 4)
    if len(lines) > TITLE_MAX_LINES:
        logger.warning("カードの見出しが長く、%d 行目以降を省きました: %s", TITLE_MAX_LINES + 1, title)
        lines = [*lines[: TITLE_MAX_LINES - 1], _ellipsize(draw, lines[TITLE_MAX_LINES - 1], font, max_width)]
    return lines, font, size


def _bullets_height(wrapped: list[list[str]], size: int) -> int:
    return sum(len(lines) * int(size * BULLET_LINE_HEIGHT) + BULLET_GAP for lines in wrapped)


def render_card(card: Card, out_path: Path, font_path: Path) -> Path:
    """1920×1080 のテキストカードを描いて PNG で保存する。

    見出しは 2 行、箇条書きは字幕の帯より上（CONTENT_BOTTOM）までに収める。入りきらないときは文字を小さくし、
    それでも入らなければ最後を「…」にする。
    """
    img = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(img)
    max_width = WIDTH - MARGIN_X * 2

    draw.rectangle([0, 0, WIDTH, 16], fill=ACCENT)
    y = 130
    title_lines, title_font, title_size = _fit_title(draw, card.title, font_path, max_width)
    for line in title_lines:
        draw.text((MARGIN_X, y), line, font=title_font, fill=TITLE_COLOR)
        y += int(title_size * 1.3)
    y += 20
    draw.rectangle([MARGIN_X, y, MARGIN_X + 160, y + 8], fill=ACCENT)
    y += 70

    bullet_indent = 70
    bullet_width = max_width - bullet_indent
    size = BULLET_SIZE
    while True:
        body_font = ImageFont.truetype(str(font_path), size)
        wrapped = [_wrap(draw, bullet, body_font, bullet_width) or [""] for bullet in card.bullets]
        if y + _bullets_height(wrapped, size) - BULLET_GAP <= CONTENT_BOTTOM or size <= BULLET_MIN_SIZE:
            break
        size = max(BULLET_MIN_SIZE, size - 4)
    # 行の位置を先に決め、CONTENT_BOTTOM までに収まる行だけを描く（収まらなければ最後に描く行を「…」にする）
    line_height = int(size * BULLET_LINE_HEIGHT)
    rows: list[tuple[int, str, bool]] = []  # (y, 行, 箇条書きの1行目か)
    for b, lines in enumerate(wrapped):
        if b > 0:
            y += BULLET_GAP
        for i, line in enumerate(lines):
            rows.append((y, line, i == 0))
            y += line_height
    fitting = [row for row in rows if row[0] + size <= CONTENT_BOTTOM]
    if len(fitting) < len(rows):
        logger.warning("カードの箇条書きが入りきらず、最後を省きました: %s", card.title)
        if fitting:
            last_y, last_line, last_first = fitting[-1]
            fitting[-1] = (last_y, _ellipsize(draw, last_line, body_font, bullet_width), last_first)
    r = max(8, size * 12 // BULLET_SIZE)
    for row_y, line, first in fitting:
        if first:
            cy = row_y + size // 2 + 4
            draw.ellipse([MARGIN_X + 20 - r, cy - r, MARGIN_X + 20 + r, cy + r], fill=ACCENT)
        draw.text((MARGIN_X + bullet_indent, row_y), line, font=body_font, fill=BODY_COLOR)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


TOC_TITLE = "目次"
TOC_ROW_MAX = 104  # 1 行の高さの上限（章が少ないとき）
TOC_DIM = (148, 163, 184)  # 今の章でない行の文字色


def render_toc(chapters: list[str], highlight: int | None, out_path: Path, font_path: Path) -> Path:
    """目次（見出し「目次」＋章の一覧）を 1920×1080 の PNG で描く。highlight の章（0 始まり）を強調し、他は薄くする。

    highlight が None なら全部の章を同じ濃さで描く（冒頭の目次）。章の名前が長いときは最後を「…」にする。
    """
    img = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(img)
    max_width = WIDTH - MARGIN_X * 2
    draw.rectangle([0, 0, WIDTH, 16], fill=ACCENT)
    title_font = ImageFont.truetype(str(font_path), TITLE_SIZE)
    draw.text((MARGIN_X, 110), TOC_TITLE, font=title_font, fill=TITLE_COLOR)
    y = 110 + int(TITLE_SIZE * 1.3) + 10
    draw.rectangle([MARGIN_X, y, MARGIN_X + 160, y + 8], fill=ACCENT)
    y += 50

    count = max(1, len(chapters))
    row_h = min(TOC_ROW_MAX, (CONTENT_BOTTOM - y) // count)
    size = max(28, int(row_h * 0.56))
    font = ImageFont.truetype(str(font_path), size)
    for i, name in enumerate(chapters):
        top = y + i * row_h
        current = highlight == i
        if current:
            draw.rounded_rectangle([MARGIN_X - 30, top, WIDTH - MARGIN_X + 30, top + row_h - 12], radius=18, fill=ACCENT)
        color = (255, 255, 255) if current else (BODY_COLOR if highlight is None else TOC_DIM)
        label = f"第{i + 1}章　{' '.join(str(name).split())}".rstrip("　 ")
        if draw.textlength(label, font=font) > max_width:
            label = _ellipsize(draw, label, font, max_width)
        draw.text((MARGIN_X, top + (row_h - 12 - size) // 2), label, font=font, fill=color)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def fit_image(src: Path, out_path: Path, background: tuple[int, int, int] = PDF_BACKGROUND) -> Path:
    """縦横比を保ったまま 1920×1080 に収め、余白を背景色で埋める。"""
    with Image.open(src) as im:
        # スマートフォンの写真は EXIF の向き情報で回転させる
        im = ImageOps.exif_transpose(im).convert("RGB")
        scale = min(WIDTH / im.width, HEIGHT / im.height)
        size = (max(1, round(im.width * scale)), max(1, round(im.height * scale)))
        resized = im.resize(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (WIDTH, HEIGHT), background)
    canvas.paste(resized, ((WIDTH - size[0]) // 2, (HEIGHT - size[1]) // 2))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


COVER_TITLE_SIZE = 112
COVER_SUBTITLE_SIZE = 60
COVER_TEXT = (255, 255, 255)


def _hex_rgb(value: str) -> tuple[int, int, int]:
    v = value.lstrip("#")
    return int(v[0:2], 16), int(v[2:4], 16), int(v[4:6], 16)


def _cover_background(bg_color: str, bg_image: Path | None) -> Image.Image:
    """表紙の背景。画像があれば画面いっぱいに切り抜き、文字が読めるよう少し暗くする。読めなければ背景色。"""
    if bg_image is not None:
        try:
            with Image.open(bg_image) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                fitted = ImageOps.fit(im, (WIDTH, HEIGHT), Image.Resampling.LANCZOS)
            shade = Image.new("RGB", (WIDTH, HEIGHT), (0, 0, 0))
            return Image.blend(fitted, shade, 0.35)
        except (OSError, SyntaxError, ValueError):
            pass
    return Image.new("RGB", (WIDTH, HEIGHT), _hex_rgb(bg_color))


COVER_MAX_LINES = 3
COVER_MIN_SCALE = 0.6  # 長い行は文字をこの割合まで小さくしてから、それでも入らなければ折り返す


def normalize_cover_text(text: str, max_lines: int = COVER_MAX_LINES) -> str:
    """利用者が入れた表紙のタイトル・サブタイトルの改行を整える。

    改行コードを LF にそろえ、各行の前後の空白と空行を除く。max_lines を超える行は最後の行に空白でつなぐ。
    """
    lines = [line.strip() for line in str(text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    lines = [line for line in lines if line]
    if len(lines) > max_lines:
        lines = lines[: max_lines - 1] + [" ".join(lines[max_lines - 1 :])]
    return "\n".join(lines)


def fit_cover_lines(
    text: str, font_path: Path, size: int, max_width: int, max_lines: int = COVER_MAX_LINES, shrink: bool = False
) -> tuple[list[str], int]:
    """表紙の文字を、利用者の改行どおりの行に分けて画面幅に収める。(行の一覧, 文字の大きさ) を返す。

    利用者が改行を入れていて幅を超える行があれば、改行の位置を保つため、すべての行が収まるまで文字を小さくする
    （元の COVER_MIN_SCALE 倍まで）。それでも収まらなければ、その大きさで折り返す。
    改行のない文字（AI が作ったタイトルなど）は今までどおり元の大きさで折り返す。行数は max_lines まで。
    shrink=True（文字の欄が狭いイラストつきの表紙）では、折り返した行数が max_lines に収まるまで文字を小さくする。
    """
    paragraphs = normalize_cover_text(text, max_lines).split("\n")
    paragraphs = [p for p in paragraphs if p]
    if not paragraphs:
        return [], size
    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    min_size = max(1, int(size * COVER_MIN_SCALE)) if len(paragraphs) > 1 else size
    current = size
    if shrink:
        min_size = max(1, int(size * COVER_MIN_SCALE))
    while True:
        font = ImageFont.truetype(str(font_path), current)
        if shrink:
            fits = sum(len(_wrap(draw, p, font, max_width)) for p in paragraphs) <= max_lines
        else:
            fits = all(draw.textlength(p, font=font) <= max_width for p in paragraphs)
        if fits or current <= min_size:
            break
        current = max(min_size, current - 4)
    lines: list[str] = []
    for paragraph in paragraphs:
        lines.extend(_wrap(draw, paragraph, font, max_width))
    return lines[:max_lines], current


ILLUST_BOX = (1120, 90, 1840, 800)  # 表紙のイラストを収める枠（左, 上, 右, 下）。字幕の帯と重ならない高さまで
ILLUST_TEXT_CENTER_X = 560  # イラストがあるとき、文字の中心の横位置と幅
ILLUST_TEXT_WIDTH = 900


def _load_illustration(path: Path | None) -> Image.Image | None:
    """表紙に添える画像を枠に収まる大きさの RGBA にする。ないとき・読めないときは None。"""
    if path is None:
        return None
    try:
        with Image.open(path) as im:
            art = ImageOps.exif_transpose(im).convert("RGBA")
        box_w, box_h = ILLUST_BOX[2] - ILLUST_BOX[0], ILLUST_BOX[3] - ILLUST_BOX[1]
        scale = min(box_w / art.width, box_h / art.height)
        return art.resize((max(1, round(art.width * scale)), max(1, round(art.height * scale))), Image.Resampling.LANCZOS)
    except (OSError, SyntaxError, ValueError):
        return None


def render_cover(
    title: str,
    subtitle: str,
    out_path: Path,
    font_path: Path,
    bg_color: str = "#1E3A8A",
    bg_image: Path | None = None,
    illustration: Path | None = None,
) -> Path:
    """表紙（タイトル＋サブタイトルを中央に大きく）を 1920×1080 の PNG で描く。

    illustration（利用者の画像）があれば右側に収めて表示し、文字は左側に寄せる。読めない画像は無視する。
    """
    img = _cover_background(bg_color, bg_image)
    draw = ImageDraw.Draw(img)
    art = _load_illustration(illustration)
    shrink = art is not None
    if art is not None:
        cx, max_width = ILLUST_TEXT_CENTER_X, ILLUST_TEXT_WIDTH
        left = ILLUST_BOX[0] + (ILLUST_BOX[2] - ILLUST_BOX[0] - art.width) // 2
        top = ILLUST_BOX[1] + (ILLUST_BOX[3] - ILLUST_BOX[1] - art.height) // 2
        img.paste(art, (left, top), art)
    else:
        cx, max_width = WIDTH / 2, WIDTH - 240
    title_lines, title_size = fit_cover_lines(title, font_path, COVER_TITLE_SIZE, max_width, shrink=shrink)
    sub_lines, sub_size = (
        fit_cover_lines(subtitle, font_path, COVER_SUBTITLE_SIZE, max_width, shrink=shrink) if subtitle.strip() else ([], 0)
    )
    title_font = ImageFont.truetype(str(font_path), title_size)
    sub_font = ImageFont.truetype(str(font_path), sub_size) if sub_lines else None
    title_h = len(title_lines) * int(title_size * 1.3)
    sub_h = len(sub_lines) * int(sub_size * 1.4)
    gap = 70 if sub_lines else 0
    # 字幕の帯と重ならないよう、少し上寄せにする
    y = max(40, (HEIGHT - 160 - (title_h + gap + sub_h)) // 2)
    for line in title_lines:
        w = draw.textlength(line, font=title_font)
        draw.text((cx - w / 2, y), line, font=title_font, fill=COVER_TEXT)
        y += int(title_size * 1.3)
    if sub_lines and sub_font is not None:
        line_y = y + gap // 2 - 4
        draw.rectangle([cx - 90, line_y, cx + 90, line_y + 6], fill=COVER_TEXT)
        y += gap
        for line in sub_lines:
            w = draw.textlength(line, font=sub_font)
            draw.text((cx - w / 2, y), line, font=sub_font, fill=(226, 232, 240))
            y += int(sub_size * 1.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


_PREFERRED_FONTS = (
    "Yu Gothic",
    "Meiryo",
    "BIZ UD",
    "Noto Sans JP",
    "MS Gothic",
    "Yu Mincho",
    "Noto Serif JP",
)


@lru_cache(maxsize=1)
def list_japanese_fonts() -> list[dict[str, str]]:
    """インストール済みの日本語フォント（ひらがなと漢字を含むもの）を返す。value は「パス#面番号」。"""
    from fontTools.ttLib import TTCollection, TTFont

    def name_of(font: TTFont) -> str:
        table = font["name"]
        family = table.getName(1, 3, 1, 0x409) or table.getName(1, 1, 0, 0)
        style = table.getName(2, 3, 1, 0x409) or table.getName(2, 1, 0, 0)
        family_s, style_s = (str(family) if family else ""), (str(style) if style else "")
        return f"{family_s} {style_s}".strip() if style_s and style_s != "Regular" else family_s

    def is_japanese(font: TTFont) -> bool:
        cmap = font.getBestCmap() or {}
        return 0x3042 in cmap and 0x6F22 in cmap

    found: list[dict[str, str]] = []
    seen: set[str] = set()
    for d in _FONT_DIRS:
        if not d.is_dir():
            continue
        for path in sorted(d.iterdir()):
            suffix = path.suffix.lower()
            if suffix not in (".ttf", ".otf", ".ttc"):
                continue
            try:
                faces = (
                    list(TTCollection(str(path), lazy=True).fonts)
                    if suffix == ".ttc"
                    else [TTFont(str(path), lazy=True)]
                )
            except Exception:  # noqa: BLE001 - 読めないフォントは飛ばす
                continue
            for index, font in enumerate(faces):
                try:
                    if not is_japanese(font):
                        continue
                    name = name_of(font)
                except Exception:  # noqa: BLE001
                    continue
                if not name or name in seen:
                    continue
                seen.add(name)
                found.append({"name": name, "value": f"{path}#{index}", "path": str(path)})

    def rank(item: dict[str, str]) -> tuple[int, str]:
        for i, prefix in enumerate(_PREFERRED_FONTS):
            if item["name"].startswith(prefix):
                return i, item["name"]
        return len(_PREFERRED_FONTS), item["name"]

    return sorted(found, key=rank)
