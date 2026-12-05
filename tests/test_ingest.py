from pathlib import Path

import pytest
from PIL import Image

from doc2video.errors import InputError
from doc2video.ingest.pdf import MAX_PDF_PAGES, inspect_pdf, render_pages
from doc2video.ingest.text import split_script_scenes, split_sentences, validate_text


class TestSplitSentences:
    def test_splits_on_japanese_terminators(self):
        assert split_sentences("今日は晴れです。明日は雨？本当に！やった") == [
            "今日は晴れです。",
            "明日は雨？",
            "本当に！",
            "やった",
        ]

    def test_splits_on_newlines_and_drops_empty(self):
        assert split_sentences("一行目\n\n二行目。\n  \n三行目") == ["一行目", "二行目。", "三行目"]

    def test_long_sentence_split_on_commas(self):
        part = "あ" * 70 + "、"
        text = part * 3 + "おわり。"
        result = split_sentences(text)
        assert len(result) >= 2
        assert all(len(s) <= 120 for s in result)
        assert "".join(result) == text

    def test_long_sentence_without_commas_is_force_split(self):
        text = "あ" * 300
        result = split_sentences(text)
        assert all(len(s) <= 120 for s in result)
        assert "".join(result) == text

    def test_symbol_only_sentence_kept(self):
        assert split_sentences("123。\n!!!") == ["123。", "!!!"]

    def test_terminator_runs_and_closing_brackets_stay_together(self):
        assert split_sentences("本当！？はい。「行く。」と言った。") == [
            "本当！？",
            "はい。",
            "「行く。」",
            "と言った。",
        ]

    def test_empty(self):
        assert split_sentences("   \n ") == []


class TestScriptScenes:
    def test_blank_lines_separate_scenes(self):
        text = "一つ目。\n続き。\n\n二つ目。\n\n\n\n三つ目。\n   \n四つ目。"
        assert split_script_scenes(text) == ["一つ目。\n続き。", "二つ目。", "三つ目。", "四つ目。"]

    def test_no_blank_line_is_single_scene(self):
        assert split_script_scenes("  全部で一つ。\nまだ一つ。 ") == ["全部で一つ。\nまだ一つ。"]


class TestValidateText:
    def test_strips(self):
        assert validate_text("  本文  ") == "本文"

    @pytest.mark.parametrize("text", ["", "   ", "\n\t "])
    def test_empty_rejected(self, text):
        with pytest.raises(InputError):
            validate_text(text)

    def test_too_long_rejected(self):
        with pytest.raises(InputError, match="20,?000"):
            validate_text("あ" * 20001)

    def test_limit_ok(self):
        assert len(validate_text("あ" * 20000)) == 20000


class TestPdf:
    def test_inspect_counts_pages(self, pdf_factory):
        assert inspect_pdf(pdf_factory(3)) == 3

    def test_render_three_pages(self, pdf_factory, tmp_path: Path):
        data = pdf_factory(3)
        src = tmp_path / "src.pdf"
        src.write_bytes(data)
        paths = render_pages(src, tmp_path / "pages")
        assert len(paths) == 3
        for p in paths:
            with Image.open(p) as im:
                assert max(im.size) == 1920

    def test_not_pdf(self):
        with pytest.raises(InputError):
            inspect_pdf(b"hello, this is not a pdf")

    def test_broken_pdf(self, pdf_factory):
        data = pdf_factory(2)
        with pytest.raises(InputError):
            inspect_pdf(data[: len(data) // 3])

    def test_encrypted_pdf(self, pdf_factory):
        with pytest.raises(InputError, match="パスワード"):
            inspect_pdf(pdf_factory(1, password="secret"))

    def test_too_many_pages(self, pdf_factory):
        with pytest.raises(InputError):
            inspect_pdf(pdf_factory(MAX_PDF_PAGES + 1))

    def test_too_large(self):
        from doc2video.ingest import pdf as pdfmod

        with pytest.raises(InputError):
            inspect_pdf(b"%PDF-" + b"0" * pdfmod.MAX_PDF_BYTES)
