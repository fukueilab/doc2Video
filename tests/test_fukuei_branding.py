import hashlib
import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
_SPEC = importlib.util.spec_from_file_location("make_logo_assets", ROOT / "scripts" / "make_logo_assets.py")
make_logo = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(make_logo)

URL = "https://www.8asue.com/fukuei/"
BRAND = "福栄ラボ(Fukuei Lab)"


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "src" / "logo.png"
    path.parent.mkdir()
    Image.new("RGBA", (708, 708), (250, 230, 150, 255)).save(path)
    return path


def test_build_outputs_sizes_and_rounded_alpha(source, tmp_path):
    out = tmp_path / "out"
    make_logo.build(source, out)
    for size in (128, 256):
        with Image.open(out / f"fukuei-logo-{size}.png") as im:
            assert im.size == (size, size) and im.mode == "RGBA"
            assert im.getpixel((0, 0))[3] == 0  # 余白は透明
            assert im.getpixel((size // 2, size // 2))[3] == 255
            pad = round(size * make_logo.PAD_RATIO)
            assert im.getpixel((pad + 1, pad + 1))[3] < 255  # 角丸（四隅は欠ける）
    for name, size in (("installer-wizard-164x314.bmp", (164, 314)), ("installer-wizard-328x628.bmp", (328, 628)),
                       ("installer-small-55.bmp", (55, 55)), ("installer-small-110.bmp", (110, 110))):
        with Image.open(out / name) as im:
            assert im.format == "BMP" and im.size == size


def test_build_does_not_touch_source(source, tmp_path):
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    make_logo.build(source, tmp_path / "out")
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before


def test_non_square_source_rejected(tmp_path):
    path = tmp_path / "wide.png"
    Image.new("RGBA", (100, 80)).save(path)
    with pytest.raises(ValueError):
        make_logo.build(path, tmp_path / "out")


def test_committed_assets_exist():
    for name in ("fukuei-logo-128.png", "fukuei-logo-256.png", "installer-wizard-164x314.bmp", "installer-small-55.bmp"):
        assert (ROOT / "assets" / name).is_file()


@pytest.fixture
def client(tmp_path):
    from doc2video.app import create_app
    from doc2video.config import Settings

    return TestClient(create_app(settings=Settings(data_dir=tmp_path), run_sync=True))


def test_logo_served_and_unlisted_names_rejected(client):
    r = client.get("/assets/fukuei-logo-128.png")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    for bad in ("doc2video.ico", "splash.png", "..%2Fpyproject.toml", "nope.png"):
        assert client.get(f"/assets/{bad}").status_code == 404


@pytest.mark.parametrize("page", ["index", "setup"])
def test_pages_have_brand_link(page):
    html = (ROOT / "doc2video" / "static" / f"{page}.html").read_text(encoding="utf-8")
    assert f'href="{URL}" target="_blank" rel="noopener noreferrer"' in html
    assert BRAND in html and "/assets/fukuei-logo-128.png" in html


def test_installer_branding():
    raw = (ROOT / "packaging" / "installer.iss").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")  # Inno が読める BOM 付き UTF-8
    text = raw.decode("utf-8-sig")
    assert f"AppPublisher={BRAND}" in text
    assert f"AppPublisherURL={URL}" in text and f"AppSupportURL={URL}" in text
    assert "WizardImageFile=" in text and "WizardSmallImageFile=" in text


def test_readme_has_linked_logo_and_license_note():
    for name, note in (("README.md", "not covered"), ("README.ja.md", "対象外")):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert f'<a href="{URL}"><img src="assets/fukuei-logo-256.png"' in text, name
        assert note in text, name


def test_splash_builds_with_brand(tmp_path):
    spec = importlib.util.spec_from_file_location("make_splash", ROOT / "scripts" / "make_splash.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.build(tmp_path / "s.png")
    with Image.open(out) as im:
        assert im.size == (520, 300)


def test_installer_image_paths_exist_and_have_no_control_chars():
    raw = (ROOT / "packaging" / "installer.iss").read_bytes()
    assert not [c for c in raw if c < 32 and c not in (9, 10, 13)]  # "\a" がベル文字に化けた事故の再発防止
    text = raw.decode("utf-8-sig")
    for line in text.splitlines():
        if line.startswith(("WizardImageFile=", "WizardSmallImageFile=")):
            for item in line.split("=", 1)[1].split(","):
                path = item.replace("{#Root}", "..").replace("\\", "/")
                assert (ROOT / "packaging" / path).is_file(), path


def test_logo_script_has_no_personal_path():
    text = (ROOT / "scripts" / "make_logo_assets.py").read_text(encoding="utf-8")
    assert "Users" not in text
    spec = ROOT / "docs" / "spec" / "fukuei-branding.md"
    if spec.is_file():  # 公開用の木には仕様書が無い
        assert "Users" not in spec.read_text(encoding="utf-8")
