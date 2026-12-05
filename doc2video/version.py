"""アプリのバージョンと、PEP 440 表記（pyproject.toml）→ SemVer 表記の変換。

`python -m doc2video.version [版]` で `<SemVer> <数字だけの版>` を1行に出す（packaging/build.ps1 が使う）。
"""

from __future__ import annotations

import importlib.metadata
import re
import sys
from pathlib import Path

_PEP440 = re.compile(r"^(\d+\.\d+\.\d+)(?:(a|b|rc)([1-9]\d*|0))?$")
_STAGES = {"a": "alpha", "b": "beta", "rc": "rc"}


def pep440_to_semver(value: str) -> str:
    """`0.1.0a11` → `0.1.0-alpha.11`、`0.2.0b1` → `0.2.0-beta.1`、`1.0.0rc2` → `1.0.0-rc.2`。"""
    m = _PEP440.match(value.strip())
    if not m:
        raise ValueError(f"PEP 440 の版として読めません: {value!r}")
    base, stage, num = m.groups()
    return f"{base}-{_STAGES[stage]}.{num}" if stage else base


def numeric_version(value: str) -> str:
    """数字だけの版（`0.1.0a11` → `0.1.0`）。exe のプロパティの数値欄に使う。"""
    pep440_to_semver(value)  # 形式の確認
    return _PEP440.match(value.strip()).group(1)


def app_version() -> str:
    try:
        return importlib.metadata.version("doc2video")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _pyproject_version() -> str:
    text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if not m:
        raise SystemExit("pyproject.toml に version がありません")
    return m.group(1)


if __name__ == "__main__":
    v = sys.argv[1] if len(sys.argv) > 1 else _pyproject_version()
    print(pep440_to_semver(v), numeric_version(v))
