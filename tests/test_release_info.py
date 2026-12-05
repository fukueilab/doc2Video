"""配布物の記録（packaging/make_release_info.py）と、ビルドに使う依存の固定（requirements-build.txt）のテスト。"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from importlib import metadata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PACKAGING = ROOT / "packaging"


def _load(name: str):
    # packaging/ は PyPI の packaging と名前がぶつかるため、ファイルから直接読み込む
    spec = importlib.util.spec_from_file_location(f"d2v_{name}", PACKAGING / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rel = _load("make_release_info")


def test_sha256_file(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"doc2video" * 1000)
    assert rel.sha256_file(f) == hashlib.sha256(b"doc2video" * 1000).hexdigest()


def test_write_sums_format(tmp_path):
    a, b = tmp_path / "Setup.exe", tmp_path / "info.json"
    a.write_bytes(b"x")
    b.write_bytes(b"y")
    path = rel.write_sums(tmp_path, [a, b])
    lines = path.read_text(encoding="utf-8").splitlines()
    # sha256sum と同じ「<ハッシュ>  <ファイル名>」の形
    assert lines == [f"{hashlib.sha256(b'x').hexdigest()}  Setup.exe", f"{hashlib.sha256(b'y').hexdigest()}  info.json"]


def test_build_sbom_cyclonedx():
    dists = [metadata.distribution("fastapi"), metadata.distribution("pydantic")]
    sbom = rel.build_sbom(dists, "0.1.0-alpha.12", "2026-11-21T00:00:00+00:00")
    assert sbom["bomFormat"] == "CycloneDX" and sbom["specVersion"] == "1.5"
    assert sbom["metadata"]["component"] == {"type": "application", "name": "doc2Video", "version": "0.1.0-alpha.12"}
    names = {c["name"].lower(): c for c in sbom["components"]}
    assert names["fastapi"]["purl"] == f"pkg:pypi/fastapi@{metadata.version('fastapi')}"
    assert sbom["serialNumber"].startswith("urn:uuid:")
    json.dumps(sbom)  # JSON にできる


def test_build_info(tmp_path):
    exe = tmp_path / "doc2Video-Setup-0.1.0-alpha.12.exe"
    exe.write_bytes(b"installer")
    lock = tmp_path / "requirements-build.txt"
    lock.write_text("x==1 --hash=sha256:00\n", encoding="utf-8")
    info = rel.build_info(
        app_version="0.1.0-alpha.12",
        installer=exe,
        timestamp="2026-11-21T00:00:00+00:00",
        git={"commit": "abc", "dirty": False},
        inno_version="6.7.3",
        lock=lock,
        llama_wheel=None,
    )
    assert info["installer"] == {"file": exe.name, "size": 9, "sha256": hashlib.sha256(b"installer").hexdigest()}
    assert info["git_commit"] == "abc" and info["git_dirty"] is False
    assert info["lock_file"]["sha256"] == rel.sha256_file(lock)
    assert info["llama_cpp_python_wheel"] is None
    assert info["inno_setup"] == "6.7.3"


def test_bundled_dists_drops_build_tools():
    """SBOM には同梱するものだけを入れる（setuptools・PyInstaller などのビルドの道具は入れない）。"""
    names = ["fastapi", "setuptools", "pip", "pyinstaller", "pefile"]
    dists = [metadata.distribution(n) for n in names if _installed(n)]
    kept = {d.metadata["Name"].lower() for d in rel.bundled_dists(dists)}
    assert "fastapi" in kept
    assert not kept & {"setuptools", "pip", "pyinstaller", "pefile"}


def test_build_sbom_extra_components():
    sbom = rel.build_sbom([], "1.0.0", "t", [{"type": "platform", "name": "CPython", "version": "3.12.0"}])
    assert sbom["components"][0]["name"] == "CPython"


def _installed(name: str) -> bool:
    try:
        metadata.distribution(name)
        return True
    except metadata.PackageNotFoundError:
        return False


def test_git_info_counts_untracked(tmp_path):
    """追跡していない新しいファイルがあれば dirty（ビルドに入りうるため）。"""
    import subprocess

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "init")
    assert rel.git_info(tmp_path)["dirty"] is False
    (tmp_path / "new.py").write_text("x = 1\n", encoding="utf-8")
    assert rel.git_info(tmp_path)["dirty"] is True
    (tmp_path / ".gitignore").write_text("new.py\n.gitignore\n", encoding="utf-8")
    assert rel.git_info(tmp_path)["dirty"] is False


def test_git_info_in_repo():
    info = rel.git_info(ROOT)
    assert info["commit"] is None or re.fullmatch(r"[0-9a-f]{40}", info["commit"])


def test_main_missing_installer(tmp_path, capsys):
    assert rel.main(["--installer", str(tmp_path / "none.exe"), "--out", str(tmp_path), "--version", "0.0.0"]) == 1


# ---- 依存の固定 ----
def _lock_entries() -> dict[str, list[str]]:
    """requirements-build.txt を {パッケージ名==版: [ハッシュ…]} にする（build.ps1 と同じ lock_tools で読む）。"""
    entries = {}
    text = (PACKAGING / "requirements-build.txt").read_text(encoding="utf-8")
    for name, block in _load("lock_tools").parse_entries(text).items():
        version = re.match(r"[^=]+==([^\s\\;]+)", block).group(1)
        entries[f"{name}=={version}"] = re.findall(r"--hash=sha256:([0-9a-f]{64})", block)
    return entries


def test_lock_every_package_pinned_with_hash():
    entries = _lock_entries()
    assert len(entries) > 30
    missing = [name for name, hashes in entries.items() if not hashes]
    assert missing == []


@pytest.mark.parametrize("pin", ["llama-cpp-python==0.3.36", "pyinstaller==6.22.3", "pystray==", "fastapi==", "setuptools=="])
def test_lock_contains(pin):
    assert any(name.startswith(pin) for name in _lock_entries())


def test_lock_matches_pyproject_runtime_deps():
    """pyproject の実行時の依存（と extras の local・desktop）がすべて固定されている。"""
    import tomllib

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    reqs = project["dependencies"] + project["optional-dependencies"]["local"] + project["optional-dependencies"]["desktop"]
    names = {re.match(r"[A-Za-z0-9._-]+", r).group(0).lower().replace("_", "-") for r in reqs}
    locked = {n.split("==")[0].replace("_", "-") for n in _lock_entries()}
    assert names - locked == set()


def test_build_script_requires_hashes():
    text = (PACKAGING / "build.ps1").read_text(encoding="utf-8-sig")
    assert "--require-hashes" in text
    assert "--no-binary" in text and "pyinstaller" in text  # ブートローダーをソースからビルドする
    assert "make_release_info.py" in text


# ---- 固定の分割（build.ps1 の手順ごと） ----
lock_tools = _load("lock_tools")


def test_split_real_lock():
    files = lock_tools.split_lock((PACKAGING / "requirements-build.txt").read_text(encoding="utf-8"))
    assert set(files) == {"req-base.txt", "req-llama.txt", "req-pyinstaller.txt"}
    assert files["req-llama.txt"].startswith("llama-cpp-python==0.3.36")
    assert files["req-pyinstaller.txt"].startswith("pyinstaller==6.22.3")
    assert "llama-cpp-python==" not in files["req-base.txt"]
    assert "\npyinstaller==" not in "\n" + files["req-base.txt"]
    assert "pyinstaller-hooks-contrib==" in files["req-base.txt"]
    # 継続（\）の形が崩れていない: ファイルの最後は \ で終わらない
    for content in files.values():
        assert not content.rstrip().endswith("\\")


def test_split_rejects_unhashed():
    with pytest.raises(ValueError, match="ハッシュ"):
        lock_tools.parse_entries("foo==1.0\n")


def test_split_requires_source_built():
    with pytest.raises(ValueError, match="llama-cpp-python"):
        lock_tools.split_lock("foo==1.0 \\n    --hash=sha256:" + "0" * 64 + "\n")
