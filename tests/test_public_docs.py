"""公開リポジトリの規則を自動で確かめるテスト（版の表記・ライセンス・個人情報・開発者用ファイルへの言及・不要なファイル）。

開発者用の指示書や仕様書が無い公開用ツリーでも通る作りにしてある。
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from doc2video.version import pep440_to_semver

ROOT = Path(__file__).resolve().parent.parent
PUBLIC_DOCS = [
    "README.md",
    "README.ja.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "CODE_OF_CONDUCT.md",
    "CHANGELOG.md",
    "THIRD_PARTY_NOTICES.md",
    "LICENSE",
    "docs/RELEASING.md",
    "docs/dependency-audit.md",
    "docs/manual.md",
    ".github/PULL_REQUEST_TEMPLATE.md",
    ".github/ISSUE_TEMPLATE/bug_report.yml",
    ".github/ISSUE_TEMPLATE/feature_request.yml",
    ".github/ISSUE_TEMPLATE/config.yml",
    ".github/workflows/ci.yml",
    ".github/workflows/release.yml",
]
REPO_URL = "https://github.com/fukueilab/doc2Video"


def _text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _pyproject_version() -> str:
    m = re.search(r'^version = "(.+)"', _text("pyproject.toml"), re.M)
    assert m
    return m.group(1)


def test_download_links_match_app_version():
    semver = pep440_to_semver(_pyproject_version())
    base = "https://github.com/fukueilab/doc2Video/releases/download/"
    for rel in ("README.md", "README.ja.md"):
        text = _text(rel)
        assert f"{base}v{semver}/doc2Video-Setup-{semver}.exe" in text, rel
        assert f"{base}v{semver}/SHA256SUMS.txt" in text, rel
        # 版の違うダウンロードリンクが残っていないこと（releases/latest も使わない）
        assert set(re.findall(re.escape(base) + r"v([^/]+)/", text)) == {semver}, rel
        assert "releases/latest/download" not in text, rel


def test_intro_video_links_in_readmes():
    for rel in ("README.md", "README.ja.md"):
        text = _text(rel)
        assert "](https://youtu.be/-PLcsOlsMJo)" in text, rel
        assert "](https://youtu.be/BGUiKWZJm6M)" in text, rel


def test_public_documents_exist():
    for rel in PUBLIC_DOCS:
        assert (ROOT / rel).is_file(), rel


def test_version_is_consistent_in_public_docs():
    semver = pep440_to_semver(_pyproject_version())
    badge = semver.replace("-", "--")
    for rel in ("README.md", "README.ja.md"):
        assert f"version-{badge}-" in _text(rel), rel
    assert f"## [{semver}]" in _text("CHANGELOG.md")


def test_license_and_logo_exemption():
    assert _text("LICENSE").startswith("MIT License")
    for rel in ("README.md", "README.ja.md", "LICENSE"):
        text = _text(rel)
        assert "福栄ラボ" in text and ("MIT" in text), rel
    assert "not covered" in _text("README.md") and "対象外" in _text("README.ja.md")
    assert "対象外" in _text("LICENSE")


def test_public_docs_have_no_personal_information():
    patterns = [r"j66" + r"18", r"private" + r"Biz", r"@gmail\.com", r"C:\\Users\\[A-Za-z0-9_]+\\(?!me\\)"]
    for rel in PUBLIC_DOCS:
        text = _text(rel)
        for pat in patterns:
            assert not re.search(pat, text), f"{rel}: {pat}"


def test_public_docs_do_not_mention_developer_only_files():
    names = ["CLAUDE.md", ".claude/", "issue.md", "docs/spec/", "handoff.md", "improvement-plan", "feature-research", "SPEC_TEMPLATE"]
    for rel in PUBLIC_DOCS:
        text = _text(rel)
        for name in names:
            assert name not in text, f"{rel}: {name}"


def test_public_docs_have_repository_url():
    assert REPO_URL in _text("README.ja.md")
    assert REPO_URL in _text("CONTRIBUTING.md")
    assert "fukueilab/doc2Video/security/advisories/new" in _text("SECURITY.md")
    assert "Voice2Doc" not in "".join(_text(rel) for rel in PUBLIC_DOCS)


def test_third_party_notices_flag_agpl_pymupdf():
    text = _text("THIRD_PARTY_NOTICES.md")
    assert "PyMuPDF" in text and "AGPL" in text


def test_workflows_use_utf8_and_least_privilege():
    assert 'PYTHONUTF8: "1"' in _text(".github/workflows/ci.yml")
    assert "contents: read" in _text(".github/workflows/ci.yml")
    assert 'PYTHONUTF8: "1"' in _text(".github/workflows/release.yml")


BUNDLED_MEDIA = {"assets/bgm/Fukuei_BGM01.mp3"}  # 同梱を許す音声（CC0 の標準 BGM）


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="git のリポジトリではない")
def test_no_forbidden_files_tracked():
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
    ).stdout.decode("utf-8")
    files = [f for f in out.split("\0") if f]
    bad = re.compile(
        r"\.(gguf|bin|pt|wav|mp3|mp4|m4a|mov|mkv|exe|log)$|^(dist|build|data)/|(^|/)settings\.json$|(^|/)\.env$",
        re.I,
    )
    assert [f for f in files if bad.search(f) and f not in BUNDLED_MEDIA] == []
    # 大きいファイルを入れない（画像の素材など必要なものは 1MB 以内。同梱の標準 BGM だけ例外）
    for f in files:
        p = ROOT / f
        if p.is_file() and f not in BUNDLED_MEDIA:
            assert p.stat().st_size < 1_000_000, f
