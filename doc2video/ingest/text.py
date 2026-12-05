"""文章・台本の検証、文分割、台本のシーン分割。"""

from __future__ import annotations

import re

from doc2video.errors import InputError

MAX_TEXT_CHARS = 20_000
MAX_SENTENCE_CHARS = 120

# 「！！」「。」」のように終端記号や閉じ括弧が続く場合は、続く記号まで同じ文に含める。
_SENTENCE_END_RE = re.compile(r"(?<=[。！？!?])(?![。！？!?」』）)])|(?<=[」』）)])(?<=[。！？!?][」』）)])")
_BLANK_LINES_RE = re.compile(r"\n[ \t　]*\n(?:[ \t　]*\n)*")


def validate_text(text: str | None) -> str:
    """入力テキストを検証し、前後の空白を除いて返す。"""
    stripped = (text or "").strip()
    if not stripped:
        raise InputError("文章が入力されていません。内容を入力してください。")
    if len(stripped) > MAX_TEXT_CHARS:
        raise InputError(
            f"文章が長すぎます（{len(stripped):,} 字）。{MAX_TEXT_CHARS:,} 字以内にしてください。"
        )
    return stripped


def _split_long(sentence: str, max_len: int) -> list[str]:
    """max_len を超える文を読点で区切り、それでも長い部分は文字数で強制分割する。"""
    if len(sentence) <= max_len:
        return [sentence]
    pieces = [p for p in re.split(r"(?<=[、，,])", sentence) if p]
    result: list[str] = []
    current = ""
    for piece in pieces:
        if len(current) + len(piece) <= max_len:
            current += piece
            continue
        if current:
            result.append(current)
        while len(piece) > max_len:
            result.append(piece[:max_len])
            piece = piece[max_len:]
        current = piece
    if current:
        result.append(current)
    return result


def split_sentences(text: str, max_len: int = MAX_SENTENCE_CHARS) -> list[str]:
    """「。！？」の直後と改行で文に分ける。長すぎる文はさらに分ける。"""
    sentences: list[str] = []
    for line in text.splitlines():
        for raw in _SENTENCE_END_RE.split(line):
            sentence = raw.strip()
            if sentence:
                sentences.extend(_split_long(sentence, max_len))
    return sentences


# JavaScript の String.trim() が取る文字（画面と同じ結果にするため、Python の strip() は使わない。
# strip() は U+001C〜U+001F・U+0085 も取り、U+FEFF は取らない）
_JS_WS = r"\t\n\v\f\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
_JS_TRIM_RE = re.compile(f"^[{_JS_WS}]+|[{_JS_WS}]+$")


def _js_trim(text: str) -> str:
    return _JS_TRIM_RE.sub("", text)


_ASCII_WORD_END_RE = re.compile(r"[0-9A-Za-z.,!?;:]$")
_ASCII_WORD_START_RE = re.compile(r"^[0-9A-Za-z]")


def narration_from_subtitle(subtitle: str | None) -> str:
    """字幕表示用原稿から、連動するアナウンス原稿を作る。

    空白行で区切ったまとまりは改行（1 つ）でつなぎ、読み上げで文として分かれるようにする（句点のない見出しなどが
    次の文と融合しない）。まとまりの中の改行は取って続け（日本語は区切りなし。英数字・英文の句読点の後に英数字が
    続くときだけ半角空白を入れる）。画面（index.html の narrationFromSubtitle）も同じ規則。
    """
    blocks: list[str] = []
    out = ""
    for line in (subtitle or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        piece = _js_trim(line)
        if not piece:
            if out:
                blocks.append(out)
                out = ""
            continue
        if out and _ASCII_WORD_END_RE.search(out) and _ASCII_WORD_START_RE.match(piece):
            out += " "
        out += piece
    if out:
        blocks.append(out)
    return "\n".join(blocks)


def split_script_scenes(text: str) -> list[str]:
    """台本を空行（連続する空行は1つ）でシーンに分ける。"""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    blocks = _BLANK_LINES_RE.split(normalized)
    return [b.strip() for b in blocks if b.strip()]


# ---- TXT / MD ファイルの読み込み ----
TEXT_FILE_SUFFIXES = (".txt", ".md", ".markdown")
MARKDOWN_SUFFIXES = (".md", ".markdown")
MAX_TEXT_FILE_BYTES = 1024 * 1024


def decode_text_file(data: bytes) -> tuple[str, str]:
    """テキストファイルの中身を読む。(本文, "utf-8" | "shift_jis" | "utf-16") を返す。

    BOM 付きの UTF-16 はそのまま読む。UTF-8（BOM の有無を問わない）で読めなければ Shift_JIS（Windows の cp932）で読む。
    NUL を含む（バイナリ）・どちらでも読めないときは InputError。
    """
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        # メモ帳の「Unicode」（UTF-16・BOM 付き）で保存したファイル
        try:
            return data.decode("utf-16"), "utf-16"
        except UnicodeDecodeError:
            pass
    if b"\x00" in data:
        raise InputError("文字のファイルではないようです（画像などのファイルは読み込めません）。")
    try:
        return data.decode("utf-8-sig"), "utf-8"
    except UnicodeDecodeError:
        pass
    try:
        return data.decode("cp932"), "shift_jis"
    except UnicodeDecodeError:
        raise InputError(
            "ファイルの文字コードを読み取れませんでした。UTF-8 か Shift_JIS で保存したファイルを選んでください。"
        ) from None


_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_HR_RE = re.compile(r"^\s{0,3}([-*_])(\s*\1){2,}\s*$")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s*(.*?)\s*#*\s*$")
_QUOTE_RE = re.compile(r"^\s{0,3}(>\s?)+")
_LIST_RE = re.compile(r"^(\s*)(?:[-*+]|\d{1,9}[.)])\s+(?:\[[ xX]\]\s+)?")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_CODE_RE = re.compile(r"`([^`]*)`")
_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")
_STRONG_RE = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1")
_EM_STAR_RE = re.compile(r"(?<![*\\])\*(?=\S)(.+?)(?<=\S)\*")
_EM_UNDER_RE = re.compile(r"(?<![A-Za-z0-9_\\])_(?=\S)(.+?)(?<=\S)_(?![A-Za-z0-9_])")
_STRIKE_RE = re.compile(r"~~(?=\S)(.+?)(?<=\S)~~")
_ESCAPE_RE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|>~])")
_ESCAPED_PLACEHOLDER = "\x00{}\x00"


def _inline(text: str) -> str:
    # エスケープした記号は、記号の取り除きの対象にしないよう一時的に置き換えておく
    escaped: list[str] = []

    def keep(m: re.Match[str]) -> str:
        escaped.append(m.group(1))
        return _ESCAPED_PLACEHOLDER.format(len(escaped) - 1)

    text = _ESCAPE_RE.sub(keep, text)
    text = _IMAGE_RE.sub(r"\1", text)
    text = _LINK_RE.sub(r"\1", text)
    text = _CODE_RE.sub(r"\1", text)
    text = _TAG_RE.sub("", text)
    text = _STRONG_RE.sub(r"\2", text)
    text = _STRIKE_RE.sub(r"\1", text)
    text = _EM_STAR_RE.sub(r"\1", text)
    text = _EM_UNDER_RE.sub(r"\1", text)
    return re.sub(r"\x00(\d+)\x00", lambda m: escaped[int(m.group(1))], text)


def markdown_to_plain(md: str) -> str:
    """Markdown の記号を取り除き、読み上げ用の普通の文章にする。

    見出し・強調・取り消し線・リンク（文字だけ残す）・画像（代替テキスト）・コード（囲みの行を消して中身を残す）・
    引用・表（セルを空白で区切る。区切り行は消す）・箇条書きと番号・チェックボックス・水平線・HTML タグ・エスケープ。
    """
    lines: list[str] = []
    in_code = False
    for raw in md.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if _FENCE_RE.match(raw):
            in_code = not in_code
            continue
        if in_code:
            lines.append(raw.rstrip())
            continue
        line = raw.rstrip()
        if "|" in line and _TABLE_SEP_RE.match(line):
            continue  # 表の区切り行
        if _HR_RE.match(line):
            lines.append("")
            continue
        line = _QUOTE_RE.sub("", line)
        heading = _HEADING_RE.match(line)
        if heading:
            line = heading.group(1)
        line = _LIST_RE.sub("", line)
        stripped = line.strip()
        if stripped.startswith("|") and stripped.count("|") >= 2:
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            line = " ".join(c for c in cells if c)
        lines.append(_inline(line).strip())
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
