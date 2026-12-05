"""機能の追加 第6弾: カード画像の改行（2-10）・思考モード（8-7）・
制御用のトークン（8-11）・ログのファイル名（7-7）。"""

import logging
import re
from datetime import datetime

import pytest
from PIL import Image, ImageDraw, ImageFont
from test_usability_1122 import FakeLlama, fake_llama, gemma_gguf  # noqa: F401 - fake_llama はフィクスチャ

from doc2video import logfile
from doc2video.ai.local_llm import LocalLLM, strip_control_tokens
from doc2video.ai.script import Card
from doc2video.render import card as cardmod
from doc2video.render.card import find_font, render_card, wrap_for_card


def _measure(width_per_char: float = 1.0):
    """1文字＝幅1（英数字も1）で測る。"""
    return lambda s: len(s) * width_per_char


# --- 2-10 カード画像の折り返し ---


class TestWrap:
    def test_english_word_is_not_split(self):
        # 1行に収まる単語は途中で切らず、次の行へ送る（以前は「Generatio／n」と切れていた）
        assert wrap_for_card("あいうえ Generation です", _measure(), 11) == ["あいうえ", "Generation", "です"]
        assert wrap_for_card("生成AIとGeneration", _measure(), 12) == ["生成AIと", "Generation"]

    def test_no_punctuation_at_line_start(self):
        lines = wrap_for_card("あいうえお。かきくけこ", _measure(), 5)
        assert lines[0] == "あいうえお。" and not lines[1].startswith("。")

    def test_long_word_is_split_by_character(self):
        lines = wrap_for_card("https://example.com/very/long/path", _measure(), 10)
        assert (
            all(len(line) <= 10 for line in lines) and "".join(lines) == "https://example.com/very/long/path"
        )

    def test_hang_limit_moves_last_char(self):
        # ぶら下げは 2 文字まで。3 文字目は前の行の最後の 1 字と一緒に次の行へ
        lines = wrap_for_card("あいうえ」」」お", _measure(), 4)
        assert lines == ["あいう", "え」」」", "お"]
        assert all(not line.startswith("」") for line in lines)


def _font_size_of_title(title: str) -> tuple[list[str], int]:
    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    lines, _font, size = cardmod._fit_title(draw, title, find_font(), cardmod.WIDTH - cardmod.MARGIN_X * 2)
    return lines, size


class TestCard:
    def test_short_title_keeps_size(self):
        lines, size = _font_size_of_title("短い見出し")
        assert lines == ["短い見出し"] and size == cardmod.TITLE_SIZE

    def test_title_shrinks_to_two_lines_without_losing_text(self):
        title = "生成AIとRetrieval-Augmented Generationの違いを、業務での使い分けとあわせて理解する"
        lines, size = _font_size_of_title(title)
        assert len(lines) <= 2 and "".join(lines).replace(" ", "") == title.replace(" ", "")

    def test_very_long_title_is_ellipsized_and_logged(self, caplog):
        with caplog.at_level(logging.WARNING):
            lines, size = _font_size_of_title("とても長い見出し" * 10)
        assert len(lines) == 2 and lines[1].endswith("…") and size == cardmod.TITLE_MIN_SIZE
        assert "見出しが長く" in caplog.text

    def test_all_bullets_fit_by_shrinking(self, tmp_path, caplog):
        card = Card(title="見出し", bullets=["長い箇条書きの文です。" * 6] * 3)
        with caplog.at_level(logging.WARNING):
            out = render_card(card, tmp_path / "c.png", find_font())
        assert out.is_file() and "入りきらず" not in caplog.text

    def test_too_many_bullets_are_ellipsized_and_logged(self, tmp_path, caplog):
        card = Card(title="見出し", bullets=["とても長い箇条書きの文です。" * 12] * 3)
        with caplog.at_level(logging.WARNING):
            render_card(card, tmp_path / "c.png", find_font())
        assert "入りきらず" in caplog.text

    def test_cover_uses_same_wrap(self):
        draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        font = ImageFont.truetype(str(find_font()), 112)
        lines = cardmod._wrap(draw, "Retrieval-Augmented Generation とは何か", font, 900)
        assert all(not line.startswith(("eration", "neration")) for line in lines)


# --- 8-11 制御用のトークン ---


@pytest.mark.parametrize(
    "raw,expected",
    [
        ('<|channel>thought\n考え中…<channel|>{"a": 1}', '{"a": 1}'),
        ("<think>考え</think>[1]", "[1]"),
        ('<|turn>model\n{"a": 1}<turn|>', '{"a": 1}'),
        ('<start_of_turn>model\n{"a": 1}<end_of_turn><eos>', '{"a": 1}'),
        ('<|im_start|>assistant\n{"a": 1}<|im_end|>', '{"a": 1}'),
        ('{"a": 1}<|endoftext|><|eot_id|></s>', '{"a": 1}'),
        ('{"n": "A<B と C>D、model という語"}', '{"n": "A<B と C>D、model という語"}'),
        ("<|think|>", ""),
    ],
)
def test_strip_control_tokens(raw, expected):
    assert strip_control_tokens(raw) == expected


def test_local_llm_strips_tokens_and_does_not_enable_thinking(tmp_path, fake_llama, monkeypatch, caplog):  # noqa: F811
    seen = {}

    def chat(self, **kwargs):
        seen.update(kwargs)
        return iter(
            [
                {"choices": [{"delta": {"content": "<|channel>thought\n考え<channel|>"}}]},
                {"choices": [{"delta": {"content": '{"a": 1}<turn|>'}}]},
            ]
        )

    monkeypatch.setattr(FakeLlama, "create_chat_completion", chat)
    llm = LocalLLM(gemma_gguf(tmp_path / "m.gguf", 8192))
    with caplog.at_level(logging.INFO):
        assert llm.generate_json("p", {"type": "object"}) == '{"a": 1}'
    assert "取り除きました" in caplog.text
    # 8-7: 思考モードを入れる引数は渡さない（チャットテンプレートは enable_thinking が無ければ思考しない）
    assert "enable_thinking" not in seen and "chat_template_kwargs" not in seen


# --- 7-7 ログのファイル名 ---


@pytest.fixture
def clean_handlers():
    yield
    root = logging.getLogger()
    for h in list(root.handlers):
        if getattr(h, "_d2v_desktop", False):
            root.removeHandler(h)
            h.close()


class TestLogFile:
    def test_name_is_start_datetime(self, tmp_path, clean_handlers):
        path = logfile.setup_file_logging(tmp_path, now=datetime(2026, 11, 29, 10, 22, 31))
        assert path.name == "2026-11-29T10-22-31.log"
        logging.getLogger("doc2video").warning("書けたか")
        for h in logging.getLogger().handlers:
            h.flush()
        assert "書けたか" in path.read_text(encoding="utf-8")

    def test_not_configured_twice(self, tmp_path, clean_handlers):
        first = logfile.setup_file_logging(tmp_path, now=datetime(2026, 11, 29, 10, 0, 0))
        second = logfile.setup_file_logging(tmp_path, now=datetime(2026, 11, 29, 11, 0, 0))
        assert second == first and len(list(tmp_path.glob("*.log"))) == 1
        assert logfile.is_configured()

    def test_same_second_gets_suffix(self, tmp_path, clean_handlers):
        (tmp_path / "2026-11-29T10-22-31.log").write_text("前の起動", encoding="utf-8")
        path = logfile.setup_file_logging(tmp_path, now=datetime(2026, 11, 29, 10, 22, 31))
        assert path.name == "2026-11-29T10-22-31-2.log"

    def test_keeps_newest(self, tmp_path, clean_handlers):
        for i in range(25):
            (tmp_path / f"2026-11-{i + 1:02d}T00-00-00.log").write_text("x", encoding="utf-8")
        (tmp_path / "2026-11-01T00-00-00.log.1").write_text("回転した古いもの", encoding="utf-8")
        (tmp_path / "doc2video.log").write_text("前の版の名前は触らない", encoding="utf-8")
        logfile.setup_file_logging(tmp_path, now=datetime(2026, 11, 29, 12, 0, 0), keep=20)
        names = sorted(p.name for p in tmp_path.glob("2026-*"))
        assert len(names) == 20 and names[-1] == "2026-11-29T12-00-00.log"
        assert not (tmp_path / "2026-11-01T00-00-00.log.1").exists()
        assert (tmp_path / "doc2video.log").exists()

    def test_unwritable_returns_none(self, tmp_path, clean_handlers):
        blocker = tmp_path / "file"
        blocker.write_text("x", encoding="utf-8")
        assert logfile.setup_file_logging(blocker / "logs") is None


class TestAppLogging:
    def test_tests_with_settings_do_not_write_logs(self, tmp_path, monkeypatch, clean_handlers):
        from conftest import FakeClient
        from fastapi.testclient import TestClient

        from doc2video import paths
        from doc2video.app import create_app
        from doc2video.config import Settings

        monkeypatch.setattr(paths, "logs_dir", lambda *a, **k: tmp_path / "logs")
        settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data" / "projects")
        with TestClient(create_app(settings=settings, client_factory=FakeClient)):
            pass
        assert not (tmp_path / "logs").exists()

    def test_server_writes_start_datetime_log(self, tmp_path, monkeypatch, clean_handlers):
        from conftest import FakeClient
        from fastapi.testclient import TestClient

        from doc2video import paths
        from doc2video.app import create_app
        from doc2video.config import Settings

        monkeypatch.setattr(paths, "logs_dir", lambda *a, **k: tmp_path / "logs")
        settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data" / "projects")
        with TestClient(create_app(settings=settings, client_factory=FakeClient, file_logging=True)):
            pass
        files = list((tmp_path / "logs").glob("*.log"))
        assert len(files) == 1 and re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}\.log", files[0].name)
        assert "動作ログ" in files[0].read_text(encoding="utf-8")


# --- レビューの指摘 ---


def test_hang_stays_inside_right_margin():
    # 余白（hang_room）に収まらないぶら下げはせず、行頭禁則でない文字まで戻って次の行へ送る
    lines = wrap_for_card("あいうえ。", _measure(), 4, hang_room=0.5)
    assert lines == ["あいう", "え。"]
    assert wrap_for_card("あいうえ。", _measure(), 4, hang_room=1) == ["あいうえ。"]


def test_card_title_never_runs_past_canvas():
    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    font = ImageFont.truetype(str(find_font()), cardmod.TITLE_SIZE)
    max_width = cardmod.WIDTH - cardmod.MARGIN_X * 2
    for title in ["あ" * 19 + "。」", "あいうえおかきくけこさしすせそたちつてと。」なにぬ"]:
        for line in cardmod._wrap(draw, title, font, max_width):
            assert cardmod.MARGIN_X + draw.textlength(line, font=font) <= cardmod.WIDTH


@pytest.mark.parametrize(
    "raw",
    [
        '{"n": "<s>タグは取り消し線、<pad> も文字"}',
        '{"a": "<think>"}, {"b": "</think>"}',
    ],
)
def test_literal_tags_in_narration_are_kept(raw):
    assert strip_control_tokens(raw) == raw


def test_create_app_without_settings_writes_log(tmp_path, monkeypatch, clean_handlers):
    """設定を渡さずに作ったとき（uvicorn doc2video.app:app）は、起動時にログのファイルを用意する。"""
    from conftest import FakeClient
    from fastapi.testclient import TestClient

    from doc2video import app as app_module
    from doc2video import paths
    from doc2video.config import Settings

    monkeypatch.setattr(paths, "logs_dir", lambda *a, **k: tmp_path / "logs")
    settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data" / "projects")
    monkeypatch.setattr(app_module, "load_settings", lambda: settings)
    with TestClient(app_module.create_app(client_factory=FakeClient)):
        pass
    assert len(list((tmp_path / "logs").glob("*.log"))) == 1


def test_log_name_claimed_atomically(tmp_path, clean_handlers):
    # 別のプロセスがその秒の名前を先に作っていたら、-2 を使う（同じファイルを取り合わない）
    (tmp_path / "2026-11-29T10-22-31.log").touch()
    (tmp_path / "2026-11-29T10-22-31-2.log").touch()
    path = logfile.setup_file_logging(tmp_path, now=datetime(2026, 11, 29, 10, 22, 31))
    assert path.name == "2026-11-29T10-22-31-3.log"
