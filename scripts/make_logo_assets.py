"""福栄ラボのロゴの縮小版（assets/）を作る。元ファイルは読むだけで、変更・移動しない。

元ファイルは透過が無く（クリーム色の背景）、暗い背景では四角く見える。そのため、角丸にして周りに透明の余白を付ける。
作るもの: 画面・README 用の PNG（128・256px）と、インストーラー用の BMP（Inno Setup の WizardImageFile / WizardSmallImageFile。
倍率違いを併記できる）。

使い方: `.venv/Scripts/python scripts/make_logo_assets.py <元ファイル>`（元ファイルは引数か環境変数 FUKUEI_LOGO_SOURCE で渡す）
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from doc2video.render.card import find_font  # noqa: E402

ASSETS = ROOT / "assets"
BRAND = "福栄ラボ(Fukuei Lab)"
UI_SIZES = (128, 256)
RADIUS_RATIO = 0.22  # 角丸の半径（ロゴの一辺に対する比）
PAD_RATIO = 0.05  # 透明の余白（全体の一辺に対する比）
WIZARD_BG = (30, 41, 82)  # スプラッシュと同じ紺色
WIZARD_SIZES = ((164, 314), (328, 628))
SMALL_SIZES = (55, 110)


def load_source(src: Path) -> Image.Image:
    with Image.open(src) as im:
        img = im.convert("RGBA")
    if img.width != img.height:
        raise ValueError(f"ロゴの元ファイルが正方形ではありません: {img.size}")
    return img


def rounded_logo(src: Image.Image, size: int) -> Image.Image:
    """角丸にしたロゴを、周りに透明の余白を付けた size×size の RGBA にする。"""
    pad = round(size * PAD_RATIO)
    inner = size - pad * 2
    scale = 4  # マスクを大きく描いてから縮め、角をなめらかにする
    mask = Image.new("L", (inner * scale, inner * scale), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        [0, 0, inner * scale - 1, inner * scale - 1], radius=round(inner * scale * RADIUS_RATIO), fill=255
    )
    mask = mask.resize((inner, inner), Image.Resampling.LANCZOS)
    logo = src.resize((inner, inner), Image.Resampling.LANCZOS)
    logo.putalpha(mask)
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(logo, (pad, pad), logo)
    return out


def _on_color(logo: Image.Image, size: int, color: tuple[int, int, int]) -> Image.Image:
    base = Image.new("RGB", (size, size), color)
    base.paste(logo, (0, 0), logo)
    return base


def wizard_large(src: Image.Image, size: tuple[int, int]) -> Image.Image:
    """インストーラーの左側の大きい画像（紺の地にロゴと表記）。"""
    w, h = size
    img = Image.new("RGB", size, WIZARD_BG)
    logo = rounded_logo(src, round(w * 0.86))
    img.paste(logo, ((w - logo.width) // 2, round(h * 0.12)), logo)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(str(find_font()), max(10, round(w * 0.1)))
    for i, text in enumerate(("福栄ラボ", "(Fukuei Lab)")):
        width = draw.textlength(text, font=font)
        draw.text(((w - width) / 2, round(h * 0.12) + logo.height + round(h * 0.04) + i * font.size * 1.4), text,
                  font=font, fill=(255, 255, 255))
    return img


def build(src: Path, out_dir: Path = ASSETS) -> list[Path]:
    img = load_source(src)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for size in UI_SIZES:
        path = out_dir / f"fukuei-logo-{size}.png"
        rounded_logo(img, size).save(path)
        outputs.append(path)
    for w, h in WIZARD_SIZES:
        path = out_dir / f"installer-wizard-{w}x{h}.bmp"
        wizard_large(img, (w, h)).save(path)
        outputs.append(path)
    for size in SMALL_SIZES:
        path = out_dir / f"installer-small-{size}.bmp"
        _on_color(rounded_logo(img, size), size, (255, 255, 255)).save(path)  # 小さい画像は白い地に出る
        outputs.append(path)
    return outputs


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("FUKUEI_LOGO_SOURCE", "")
    if not arg:
        sys.exit("元のロゴ画像を、引数か環境変数 FUKUEI_LOGO_SOURCE で指定してください。")
    for p in build(Path(arg)):
        print(p)
