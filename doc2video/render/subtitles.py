"""字幕のタイミング計算・折り返し・ASS 生成。

タイミングは render/compose.py の音声連結と同じ規則（シーン前後 0.5 秒、文間 0.3 秒、空シーン 3 秒）で
計算するので、字幕と音声はずれない。

見た目: 画面下部中央に「1行の文字数 × 文字の大きさ」で幅を固定した帯を置き、文字は帯の左端から並べる
（左揃え）。1行目を右端まで使い、あふれたら次の行へ送る。複数行でも帯は1つ（行数分の高さ）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from PIL import ImageFont

SENTENCE_GAP = 0.3
SCENE_PAD = 0.5
EMPTY_SCENE_SEC = 3.0
LINE_CHARS = 24
MAX_LINES = 2
VIDEO_W, VIDEO_H = 1920, 1080
SIDE_MARGIN = 60  # 帯と画面端の最小の余白
BOTTOM_MARGIN = 48  # 帯と画面下端の余白

# 行頭に来てはいけない文字（行頭禁則）。来る場合は前の行にぶら下げる。
_NO_LINE_START = set("、。，．,.！？!?」』）)】ー～…・ゃゅょっャュョッぁぃぅぇぉァィゥェォ")
_MAX_HANG = 2
# 途中で折り返さない英数字のまとまり（単語・数値・URL の一部など）
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.,'%&+\-/:@#]*")
# カード画像の折り返し（render/card.py）でも同じ規則を使う
NO_LINE_START = frozenset(_NO_LINE_START)
MAX_HANG = _MAX_HANG


@dataclass
class SubtitleEvent:
    start: float
    end: float
    text: str


@lru_cache(maxsize=32)
def _em_ratio(font_path: str, index: int) -> float:
    """ASS のフォントサイズに対する 1em の大きさ。

    libass はフォントの OS/2 の winAscent + winDescent をフォントサイズに合わせるので、
    実際の文字の大きさは「フォントサイズ × unitsPerEm / (winAscent + winDescent)」になる。
    """
    try:
        from fontTools.ttLib import TTFont

        font = TTFont(font_path, fontNumber=index, lazy=True)
        os2 = font["OS/2"]
        total = os2.usWinAscent + os2.usWinDescent
        if total > 0:
            return font["head"].unitsPerEm / total
    except Exception:  # noqa: BLE001 - 読めないフォントは Pillow の値で近似する
        pass
    pil = ImageFont.truetype(font_path, 1000, index=index)
    ascent, descent = pil.getmetrics()
    return 1000 / (ascent + descent)


@lru_cache(maxsize=32)
def _full_name(font_path: str, index: int) -> str:
    try:
        from fontTools.ttLib import TTFont

        table = TTFont(font_path, fontNumber=index, lazy=True)["name"]
        name = table.getName(4, 3, 1, 0x409) or table.getName(4, 1, 0, 0)
        if name and str(name).strip():
            return str(name).strip().replace(",", " ")
    except Exception:  # noqa: BLE001 - 読めなければ Pillow のファミリー名を使う
        pass
    family, style = ImageFont.truetype(font_path, 20, index=index).getname()
    full = f"{family} {style}" if style and style != "Regular" else family
    return (full or "Sans").replace(",", " ")


@lru_cache(maxsize=32)
def _measure_font(font_path: str, index: int, em_px: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(font_path, em_px, index=index)


@dataclass
class SubtitleStyle:
    """字幕の見た目。設定画面の値から作る。"""

    font_path: Path
    font_index: int = 0
    line_chars: int = LINE_CHARS
    font_size: int = 56
    bg_color: str = "#000000"
    bg_opacity: int = 50  # 0〜100（%）
    text_color: str = "#FFFFFF"  # 文字色
    max_lines: int = MAX_LINES
    _name: tuple[str, bool] | None = field(default=None, repr=False)

    @property
    def em(self) -> float:
        return self.font_size * _em_ratio(str(self.font_path), self.font_index)

    @property
    def pad_x(self) -> float:
        return round(self.em * 0.6)

    @property
    def pad_y(self) -> float:
        return round(self.font_size * 0.25)

    @property
    def box_width(self) -> float:
        wanted = self.line_chars * self.em + self.pad_x * 2
        return min(wanted, VIDEO_W - SIDE_MARGIN * 2)

    @property
    def inner_width(self) -> float:
        return self.box_width - self.pad_x * 2

    @property
    def line_height(self) -> float:
        # libass の行の高さはフォントサイズ（winAscent + winDescent を合わせた値）になる
        return float(self.font_size)

    def text_width(self, text: str) -> float:
        em_px = max(8, round(self.em * 4))  # 4 倍の大きさで測って丸め誤差を減らす
        return _measure_font(str(self.font_path), self.font_index, em_px).getlength(text) / 4

    def family(self) -> tuple[str, bool]:
        """ASS に書くフォント名と太字かどうか。

        ファミリー名（例 Yu Gothic）だけだと Light / Medium などの太さが選べないので、フォントの
        フルネーム（例 Yu Gothic Light）を使う。libass はフルネームでも一致させる。
        """
        if self._name is None:
            self._name = (_full_name(str(self.font_path), self.font_index), False)
        return self._name


def default_style() -> SubtitleStyle:
    from doc2video.render.card import find_font

    return SubtitleStyle(font_path=find_font())


def scene_duration(sentence_durations: list[float], lead: float = SCENE_PAD, tail: float = SCENE_PAD) -> float:
    """原稿のあるシーンの尺: ナレーションの前の間＋文の音声と文間＋読み終わった後の間。"""
    if not sentence_durations:
        return EMPTY_SCENE_SEC
    return lead + tail + sum(sentence_durations) + SENTENCE_GAP * (len(sentence_durations) - 1)


def tokens(text: str) -> list[str]:
    """折り返しの単位（英数字のまとまりは1つ、それ以外は1文字ずつ）。カード画像の折り返しでも使う。"""
    return _tokens(text)


def _tokens(text: str) -> list[str]:
    """英数字のまとまりは1つ、それ以外は1文字ずつに分ける。"""
    tokens: list[str] = []
    i = 0
    while i < len(text):
        m = _WORD_RE.match(text, i)
        if m:
            tokens.append(m.group())
            i = m.end()
        else:
            tokens.append(text[i])
            i += 1
    return tokens


def wrap_text(text: str, style: SubtitleStyle) -> list[str]:
    """帯の幅に合わせて左から詰めて折り返す（均等割りしない）。行頭禁則・英単語の途中で切らない。"""
    limit = style.inner_width + 0.5
    lines: list[str] = []
    current = ""
    hang = 0
    for token in _tokens(text):
        if not current and token.isspace():
            continue
        if style.text_width(current + token) <= limit:
            current += token
            continue
        if token in _NO_LINE_START and current:
            fits_in_padding = style.text_width(current + token) <= limit + style.pad_x * 0.9
            if len(current) == 1 or (hang < _MAX_HANG and fits_in_padding):
                current += token  # 行頭禁則: 帯の余白に収まる範囲で前の行にぶら下げる
                hang += 1
                continue
            # 余白に収まらないときは、前の行の最後の1字を次の行へ追い出して行頭禁則を守る
            lines.append(current[:-1])
            current = current[-1] + token
            hang = 0
            continue
        if style.text_width(token) > limit:
            # 1行に収まらない長い単語は文字単位で折り返す
            for ch in token:
                if style.text_width(current + ch) > limit and current:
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
    return lines or [""]


def split_caption(text: str, duration: float, style: SubtitleStyle) -> list[tuple[str, float]]:
    """折り返した行を max_lines 行ずつの字幕に分け、音声時間を文字数比で配分する（行は \\N でつなぐ）。"""
    return _chunk_lines(wrap_text(text, style), duration, style)


def split_unit(text: str, duration: float, style: SubtitleStyle) -> list[tuple[str, float]]:
    """字幕表示用原稿の1つの表示単位を字幕にする。

    改行はそのまま字幕の改行にし、改行のない行は帯の幅（設定の1行の文字数）で折り返す。
    max_lines 行を超えるときは max_lines 行ずつに分け、duration を文字数比で配分する。
    """
    lines = [
        wrapped for line in text.splitlines() if line.strip() for wrapped in wrap_text(line.strip(), style)
    ]
    return _chunk_lines(lines, duration, style) if lines else []


def _visible_len(text: str) -> int:
    return sum(1 for ch in text if not ch.isspace())


def _chunk_lines(lines: list[str], duration: float, style: SubtitleStyle) -> list[tuple[str, float]]:
    groups = [lines[i : i + style.max_lines] for i in range(0, len(lines), style.max_lines)]
    total = sum(_visible_len(line) for line in lines) or 1
    result: list[tuple[str, float]] = []
    used = 0.0
    for i, group in enumerate(groups):
        if i == len(groups) - 1:
            d = duration - used
        else:
            d = duration * sum(_visible_len(line) for line in group) / total
            used += d
        result.append(("\\N".join(group), d))
    return result


def subtitle_units(text: str) -> list[str]:
    """字幕表示用原稿を空白行（空行が1つ以上）で表示単位に分ける。"""
    units: list[str] = []
    current: list[str] = []
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if line.strip():
            current.append(line.rstrip())
        elif current:
            units.append("\n".join(current).strip())
            current = []
    if current:
        units.append("\n".join(current).strip())
    return units


def _custom_events(text: str, start: float, span: float, style: SubtitleStyle) -> list[SubtitleEvent]:
    """字幕表示用原稿を、start から span 秒の区間に、表示単位の文字数（空白を除く）の割合で配分する。"""
    units = subtitle_units(text)
    if not units or span <= 0:
        return []
    total = sum(_visible_len(u) for u in units) or len(units)
    events: list[SubtitleEvent] = []
    t = start
    for i, unit in enumerate(units):
        weight = _visible_len(unit) if total else 1
        d = (start + span - t) if i == len(units) - 1 else span * weight / total
        for chunk, cd in split_unit(unit, d, style):
            events.append(SubtitleEvent(t, t + cd, chunk))
            t += cd
    return events


def build_events(
    scenes: list[list[tuple[str, float]]],
    durations: list[float] | None = None,
    style: SubtitleStyle | None = None,
    subtitles: list[str | None] | None = None,
    pads: list[tuple[float, float]] | None = None,
) -> list[SubtitleEvent]:
    """シーンごとの (文, 音声秒) から字幕イベントを作る。

    pads はシーンごとの（ナレーションの前の間, 読み終わった後の間）。None なら全シーン SCENE_PAD。

    durations を渡すと、次のシーンの開始時刻をその尺で進める（動画シーンや空原稿の秒数指定のため）。
    subtitles はシーンごとの字幕表示用原稿。None のシーンは文ごとの音声に合わせて1文ずつ出し、
    文字列のシーンはアナウンスの区間（原稿がなければシーンの尺）に表示単位を文字数比で配分する。
    """
    if durations is not None and len(durations) != len(scenes):
        raise ValueError("シーン数と尺の数が一致していません")
    if subtitles is not None and len(subtitles) != len(scenes):
        raise ValueError("シーン数と字幕表示用原稿の数が一致していません")
    if pads is not None and len(pads) != len(scenes):
        raise ValueError("シーン数と前後の間の数が一致していません")
    style = style or default_style()
    events: list[SubtitleEvent] = []
    scene_start = 0.0
    for scene_no, sentences in enumerate(scenes):
        lead, tail = pads[scene_no] if pads is not None else (SCENE_PAD, SCENE_PAD)
        t = scene_start + lead
        custom = subtitles[scene_no] if subtitles is not None else None
        if custom is not None:
            if sentences:
                span = sum(d for _, d in sentences) + SENTENCE_GAP * (len(sentences) - 1)
            elif durations is not None:
                span = durations[scene_no] - lead - tail
            else:
                span = 0.0
            events.extend(_custom_events(custom, t, span, style))
        for sentence_no, (text, dur) in enumerate(sentences if custom is None else []):
            if sentence_no > 0:
                t += SENTENCE_GAP
            for chunk, d in split_caption(text, dur, style):
                events.append(SubtitleEvent(t, t + d, chunk))
                t += d
        if durations is not None:
            scene_start += durations[scene_no]
        else:
            scene_start += scene_duration([d for _, d in sentences], lead, tail)
    return events


def format_ass_time(sec: float) -> str:
    cs = int(round(max(sec, 0.0) * 100))
    h, rem = divmod(cs, 360_000)
    m, rem = divmod(rem, 6_000)
    s, c = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


def _escape(text: str) -> str:
    # ASS の制御文字（{ }）を全角にし、改行指定 \N 以外のバックスラッシュを無害化する
    text = text.replace("{", "｛").replace("}", "｝")
    return "\\N".join(part.replace("\\", "＼") for part in text.split("\\N"))


def ass_color(hex_color: str) -> str:
    """#RRGGBB を ASS の &HBBGGRR& にする。"""
    value = hex_color.lstrip("#")
    r, g, b = value[0:2], value[2:4], value[4:6]
    return f"&H{(b + g + r).upper()}&"


def ass_alpha(opacity_percent: int) -> str:
    """不透明度（%）を ASS のアルファ（00 = 不透明、FF = 透明）にする。"""
    alpha = round(255 * (1 - max(0, min(100, opacity_percent)) / 100))
    return f"&H{alpha:02X}&"


def build_ass(events: list[SubtitleEvent], style: SubtitleStyle | None = None) -> str:
    """背景の帯（レイヤー0の矩形）と文字（レイヤー1、左上基準）を別のイベントとして書く。"""
    style = style or default_style()
    name, bold = style.family()
    text_color = f"&H00{ass_color(style.text_color)[2:-1]}"  # 文字色（不透明）。&HAABBGGRR の形
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {VIDEO_W}\n"
        f"PlayResY: {VIDEO_H}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n"
        "\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{name},{style.font_size},{text_color},{text_color},&H00000000,&H00000000,"
        f"{-1 if bold else 0},0,0,0,100,100,0,0,1,0,0,7,0,0,0,1\n"
        "\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    width = round(style.box_width)
    x0 = round((VIDEO_W - width) / 2)
    color, alpha = ass_color(style.bg_color), ass_alpha(style.bg_opacity)
    lines: list[str] = []
    for e in events:
        rows = e.text.count("\\N") + 1
        height = round(rows * style.line_height + style.pad_y * 2)
        y0 = VIDEO_H - BOTTOM_MARGIN - height
        start, end = format_ass_time(e.start), format_ass_time(e.end)
        box = (
            f"{{\\an7\\pos({x0},{y0})\\p1\\bord0\\shad0\\1c{color}\\1a{alpha}}}"
            f"m 0 0 l {width} 0 l {width} {height} l 0 {height}{{\\p0}}"
        )
        text = f"{{\\an7\\pos({x0 + round(style.pad_x)},{y0 + round(style.pad_y)})}}{_escape(e.text)}"
        lines.append(f"Dialogue: 0,{start},{end},Default,,0,0,0,,{box}")
        lines.append(f"Dialogue: 1,{start},{end},Default,,0,0,0,,{text}")
    return header + "\n".join(lines) + "\n"
