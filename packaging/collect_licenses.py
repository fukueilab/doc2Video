"""インストーラーに同梱する Python パッケージのライセンス全文を1つのファイルにまとめる。

pyproject.toml の実行時の依存（dependencies と、インストール版に入れる extras の local・desktop）から
インストール済みの依存関係をたどり、各パッケージの dist-info にあるライセンスのファイルを書き出す。
Python 本体のライセンスと、PyInstaller（ブートローダーが成果物に入る）も含める。

使い方（ビルド用の venv の python で）: python packaging/collect_licenses.py <出力ファイル>
"""

from __future__ import annotations

import re
import sys
import tomllib
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXTRAS = ("local", "desktop")
EXTRA_ROOTS = ["pyinstaller"]
LICENSE_NAME = re.compile(r"(^|/)(LICEN[CS]E|COPYING|NOTICE|AUTHORS)[^/]*$", re.IGNORECASE)
_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
NOTES = (
    "llama-cpp-python の共有ライブラリには llama.cpp / ggml（MIT License, https://github.com/ggml-org/llama.cpp）が含まれます。\n"
    "PyMuPDF は AGPL-3.0 または商用ライセンスで提供されています（https://pymupdf.readthedocs.io/）。\n"
)


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def root_requirements() -> list[str]:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    reqs = list(project.get("dependencies", []))
    for extra in EXTRAS:
        reqs += project.get("optional-dependencies", {}).get(extra, [])
    names = [m.group(1) for r in reqs if (m := _NAME.match(r))]
    return names + EXTRA_ROOTS


def _marker_ok(req: str) -> bool:
    if ";" not in req:
        return True
    marker = req.split(";", 1)[1]
    if "extra" in marker:
        return False
    try:
        from packaging.markers import Marker

        return Marker(marker).evaluate()
    except Exception:  # noqa: BLE001 - 判定できなければ含める
        return True


def closure(roots: list[str]) -> list[metadata.Distribution]:
    seen: dict[str, metadata.Distribution] = {}
    stack = list(roots)
    while stack:
        name = normalize(stack.pop())
        if name in seen:
            continue
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        seen[name] = dist
        for req in dist.requires or []:
            m = _NAME.match(req)
            if m and _marker_ok(req):
                stack.append(m.group(1))
    return sorted(seen.values(), key=lambda d: normalize(d.metadata["Name"]))


def license_files(dist: metadata.Distribution) -> list[tuple[str, str]]:
    out = []
    for f in dist.files or []:
        path = str(f).replace("\\", "/")
        if ".dist-info/" not in path or not LICENSE_NAME.search(path):
            continue
        try:
            text = f.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if text and text.strip():
            out.append((path.split(".dist-info/", 1)[1], text.strip()))
    return out


def python_license() -> str:
    for candidate in (Path(sys.base_prefix) / "LICENSE.txt", Path(sys.base_prefix) / "LICENSE"):
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8", errors="replace").strip()
    return "Python Software Foundation License (https://docs.python.org/3/license.html)"


def build() -> str:
    parts = [
        "doc2Video に同梱しているサードパーティのソフトウェアのライセンス",
        "=" * 60,
        NOTES,
        f"Python {sys.version.split()[0]}\n" + "-" * 60 + "\n" + python_license(),
    ]
    for dist in closure(root_requirements()):
        name, version = dist.metadata["Name"], dist.version
        if normalize(name) == "doc2video":
            continue
        meta = dist.metadata.get("License-Expression") or dist.metadata.get("License") or ""
        header = f"{name} {version}" + (f"（{meta.splitlines()[0][:80]}）" if meta else "")
        texts = license_files(dist)
        body = "\n\n".join(f"[{fname}]\n{text}" for fname, text in texts) if texts else (
            f"ライセンスのファイルが同梱されていません。メタデータの表記: {meta or '不明'}"
        )
        parts.append(header + "\n" + "-" * 60 + "\n" + body)
    return "\n\n\n".join(parts) + "\n"


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("使い方: python packaging/collect_licenses.py <出力ファイル>")
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build(), encoding="utf-8")
    print(f"ライセンス一覧を書き出しました: {out}")
