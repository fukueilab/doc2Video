"""PDF の検証とページ画像化（PyMuPDF）。"""

from __future__ import annotations

from pathlib import Path

import pymupdf

from doc2video.errors import InputError

MAX_PDF_BYTES = 50 * 1024 * 1024
MAX_PDF_PAGES = 50


def inspect_pdf(data: bytes) -> int:
    """PDF として開けるかを確かめ、ページ数を返す。"""
    if len(data) > MAX_PDF_BYTES:
        raise InputError(f"PDF が大きすぎます。{MAX_PDF_BYTES // (1024 * 1024)}MB 以内にしてください。")
    if not data.lstrip()[:5].startswith(b"%PDF"):
        raise InputError("PDF ファイルではありません。PDF を選んでください。")
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # noqa: BLE001 - PyMuPDF は壊れ方によって様々な例外を出す
        raise InputError("PDF を開けませんでした。ファイルが壊れていないか確認してください。") from exc
    try:
        if doc.needs_pass or doc.is_encrypted:
            raise InputError(
                "パスワード付きの PDF には対応していません。パスワードを外してから入力してください。"
            )
        pages = doc.page_count
        if pages == 0:
            raise InputError("PDF にページがありません。")
        if pages > MAX_PDF_PAGES:
            raise InputError(
                f"PDF のページ数が多すぎます（{pages} ページ）。{MAX_PDF_PAGES} ページ以内にしてください。"
            )
        # 壊れた PDF はページを読むまで分からないことがあるので、全ページを読み込んでみる。
        try:
            for page in doc:
                page.get_text("text")
        except Exception as exc:  # noqa: BLE001
            raise InputError(
                "PDF を読み込めませんでした。ファイルが壊れていないか確認してください。"
            ) from exc
        if doc.is_repaired:
            raise InputError("PDF が壊れています。元のファイルを保存し直してから入力してください。")
        return pages
    finally:
        doc.close()


def page_texts(pdf_path: Path) -> list[str]:
    """各ページの文字を取り出す（PDF を直接読めないローカルの台本作成で使う）。"""
    doc = pymupdf.open(pdf_path)
    try:
        return [page.get_text("text").strip() for page in doc]
    finally:
        doc.close()


def render_pages(pdf_path: Path, out_dir: Path, long_edge: int = 1920) -> list[Path]:
    """各ページを長辺 long_edge px の PNG にする。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc, start=1):
            rect = page.rect
            zoom = long_edge / max(rect.width, rect.height)
            pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
            path = out_dir / f"page_{i:03d}.png"
            if max(pix.width, pix.height) != long_edge:
                # 丸め誤差で 1px ずれたときは Pillow で合わせる
                from PIL import Image

                img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                scale = long_edge / max(img.size)
                img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))))
                img.save(path)
            else:
                pix.save(path)
            paths.append(path)
    return paths
