"""デスクトップ用アイコン（assets/doc2video.ico）を生成する。

デザイン: 青→紫のグラデーションの角丸四角に、白いカチンコ（撮影用クラッパーボード）と再生ボタン、
AI を表す小さなきらめきを描いた、動画作成を意識したオリジナルアイコン。外部素材は使っていない。

使い方: `.venv/Scripts/python scripts/make_icon.py`
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
ICON_PATH = ROOT / "assets" / "doc2video.ico"
PNG_PATH = ROOT / "assets" / "doc2video.png"
ICO_SIZES = [16, 24, 32, 48, 64, 128, 256]

CANVAS = 1024  # 大きく描いてから縮小し、輪郭をなめらかにする
TOP_COLOR = (59, 130, 246)  # 青
BOTTOM_COLOR = (124, 58, 237)  # 紫
WHITE = (255, 255, 255, 255)
DARK = (30, 27, 75, 255)
ACCENT = (250, 204, 21, 255)  # きらめきの黄色


def _gradient(size: int) -> Image.Image:
    grad = Image.new("RGBA", (size, size))
    draw = ImageDraw.Draw(grad)
    for y in range(size):
        t = y / (size - 1)
        color = tuple(round(a + (b - a) * t) for a, b in zip(TOP_COLOR, BOTTOM_COLOR, strict=True))
        draw.line([(0, y), (size, y)], fill=(*color, 255))
    return grad


def _sparkle(draw: ImageDraw.ImageDraw, cx: float, cy: float, r: float, fill) -> None:
    """4方向に尖ったきらめき。"""
    w = r * 0.28
    draw.polygon(
        [
            (cx, cy - r),
            (cx + w, cy - w),
            (cx + r, cy),
            (cx + w, cy + w),
            (cx, cy + r),
            (cx - w, cy + w),
            (cx - r, cy),
            (cx - w, cy - w),
        ],
        fill=fill,
    )


def draw_icon(size: int = CANVAS) -> Image.Image:
    s = size / 1024
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))

    # 背景: 角丸四角のグラデーション
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        [int(40 * s), int(40 * s), int(984 * s), int(984 * s)], radius=int(210 * s), fill=255
    )
    img.paste(_gradient(size), (0, 0), mask)
    draw = ImageDraw.Draw(img)

    # カチンコの本体
    body = [180 * s, 400 * s, 844 * s, 830 * s]
    draw.rounded_rectangle(body, radius=int(56 * s), fill=WHITE)

    # カチンコの上板（少し開いた状態）: 白黒の斜めストライプ
    clap = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    cd = ImageDraw.Draw(clap)
    top = [180 * s, 250 * s, 844 * s, 370 * s]
    cd.rounded_rectangle(top, radius=int(30 * s), fill=WHITE)
    stripe_w = 110 * s
    x = top[0] - 40 * s
    stripes = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    sd = ImageDraw.Draw(stripes)
    while x < top[2]:
        sd.polygon(
            [
                (x + 50 * s, top[1]),
                (x + 50 * s + stripe_w / 2, top[1]),
                (x + stripe_w / 2, top[3]),
                (x, top[3]),
            ],
            fill=DARK,
        )
        x += stripe_w
    smask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(smask).rounded_rectangle(top, radius=int(30 * s), fill=255)
    clap.paste(
        stripes, (0, 0), Image.composite(stripes, Image.new("RGBA", (size, size)), smask).getchannel("A")
    )
    clap = clap.rotate(-9, center=(184 * s, 370 * s), resample=Image.Resampling.BICUBIC)
    img.alpha_composite(clap)

    # 本体上部のストライプ帯
    band = [180 * s, 400 * s, 844 * s, 470 * s]
    bmask = Image.new("L", (size, size), 0)
    bm = ImageDraw.Draw(bmask)
    bm.rounded_rectangle(body, radius=int(56 * s), fill=255)
    bm.rectangle([0, band[3], size, size], fill=0)
    bstripes = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    bd = ImageDraw.Draw(bstripes)
    x = band[0] - 60 * s
    while x < band[2]:
        bd.polygon(
            [
                (x + 50 * s, band[1]),
                (x + 50 * s + stripe_w / 2, band[1]),
                (x + stripe_w / 2, band[3]),
                (x, band[3]),
            ],
            fill=DARK,
        )
        x += stripe_w
    img.paste(
        bstripes, (0, 0), Image.composite(bstripes, Image.new("RGBA", (size, size)), bmask).getchannel("A")
    )

    # 再生ボタン（グラデーション色の三角）
    cx, cy = 512 * s, 650 * s
    tri = [(cx - 85 * s, cy - 110 * s), (cx - 85 * s, cy + 110 * s), (cx + 120 * s, cy)]
    tmask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(tmask).polygon(tri, fill=255)
    img.paste(_gradient(size), (0, 0), tmask)

    # AI のきらめき（右上）
    _sparkle(draw, 850 * s, 175 * s, 105 * s, ACCENT)
    _sparkle(draw, 735 * s, 120 * s, 45 * s, WHITE)
    return img


def build(icon_path: Path = ICON_PATH, png_path: Path | None = PNG_PATH) -> Path:
    big = draw_icon()
    icon_path.parent.mkdir(parents=True, exist_ok=True)
    base = big.resize((256, 256), Image.Resampling.LANCZOS)
    base.save(icon_path, format="ICO", sizes=[(n, n) for n in ICO_SIZES])
    if png_path is not None:
        big.resize((512, 512), Image.Resampling.LANCZOS).save(png_path)
    return icon_path


if __name__ == "__main__":
    out = build(Path(sys.argv[1]) if len(sys.argv) > 1 else ICON_PATH)
    print(f"アイコンを作成しました: {out}")
