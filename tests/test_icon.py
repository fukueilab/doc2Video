import importlib.util
from pathlib import Path

from PIL import Image

_SPEC = importlib.util.spec_from_file_location(
    "make_icon", Path(__file__).resolve().parent.parent / "scripts" / "make_icon.py"
)
make_icon = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(make_icon)


def test_icon_has_all_sizes(tmp_path):
    out = make_icon.build(tmp_path / "app.ico", tmp_path / "app.png")
    with Image.open(out) as ico:
        assert set(ico.info["sizes"]) >= {(16, 16), (32, 32), (48, 48), (256, 256)}
    with Image.open(tmp_path / "app.png") as png:
        assert png.size == (512, 512)
        # 角は透明、中央は不透明（角丸の背景が描かれている）
        assert png.getpixel((0, 0))[3] == 0
        assert png.getpixel((256, 256))[3] == 255
