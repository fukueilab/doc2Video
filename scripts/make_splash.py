"""インストール版のスプラッシュ画面の画像（assets/splash.png）を作る。

アイコン（assets/doc2video.png）と「doc2Video を起動中…」、右下に福栄ラボのロゴと表記を描く。起動の各段階の文言は、
PyInstaller の Splash が画像の下の方（TEXT_POS）に重ねて表示する（desktop.splash_update）。

使い方: `.venv/Scripts/python scripts/make_splash.py`
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from doc2video.render.card import find_font  # noqa: E402

SPLASH_PATH = ROOT / "assets" / "splash.png"
ICON_PATH = ROOT / "assets" / "doc2video.png"
LOGO_PATH = ROOT / "assets" / "fukuei-logo-128.png"
BRAND = "福栄ラボ(Fukuei Lab)"
SIZE = (520, 300)
BACKGROUND = (30, 41, 82)
TITLE = "doc2Video を起動中…"
# PyInstaller の Splash に渡す、段階の文言を出す位置（画像の左下からの座標ではなく、左上から）
TEXT_POS = (40, 262)


def build(out: Path = SPLASH_PATH, icon: Path = ICON_PATH, logo: Path = LOGO_PATH) -> Path:
    img = Image.new("RGB", SIZE, BACKGROUND)
    draw = ImageDraw.Draw(img)
    with Image.open(icon) as im:
        mark = im.convert("RGBA").resize((120, 120), Image.Resampling.LANCZOS)
    img.paste(mark, ((SIZE[0] - 120) // 2, 36), mark)
    font = ImageFont.truetype(str(find_font()), 30)
    width = draw.textlength(TITLE, font=font)
    draw.text(((SIZE[0] - width) / 2, 180), TITLE, font=font, fill=(255, 255, 255))
    draw.line([(40, 240), (SIZE[0] - 40, 240)], fill=(71, 85, 140), width=1)
    # 右下に福栄ラボのロゴ（角丸）と表記。左の段階の文言（TEXT_POS）と重ならない（表示のみでクリックはできない）
    with Image.open(logo) as im:
        brand = im.convert("RGBA").resize((40, 40), Image.Resampling.LANCZOS)
    brand_font = ImageFont.truetype(str(find_font()), 13)
    brand_width = draw.textlength(BRAND, font=brand_font)
    brand_x = SIZE[0] - 36 - 40 - 6 - brand_width
    img.paste(brand, (SIZE[0] - 36 - 40, 252), brand)
    draw.text((brand_x, 262), BRAND, font=brand_font, fill=(203, 213, 245))
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


if __name__ == "__main__":
    print(build())
