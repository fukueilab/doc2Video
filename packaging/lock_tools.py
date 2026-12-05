"""requirements-build.txt（ハッシュ付きで固定した依存）を、build.ps1 の手順ごとのファイルに分ける。

ソースからビルドするもの（llama-cpp-python・pyinstaller）は、それ以外を入れた後に別の手順で入れるため。
使い方: python packaging/lock_tools.py split <requirements-build.txt> <出力フォルダー>
  → <出力フォルダー>/req-base.txt・req-llama.txt・req-pyinstaller.txt
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

SOURCE_BUILT = {"llama-cpp-python": "req-llama.txt", "pyinstaller": "req-pyinstaller.txt"}
BASE_FILE = "req-base.txt"
_ENTRY = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==")


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_entries(text: str) -> dict[str, str]:
    """{パッケージ名: 「名前==版 \\ --hash=… …」の固まり} にする（コメント行は捨てる）。"""
    entries: dict[str, list[str]] = {}
    current: str | None = None
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = _ENTRY.match(stripped)
        if m:
            current = normalize(m.group(1))
            entries[current] = []
        if current is None:
            raise ValueError(f"固定の形式ではない行があります: {raw!r}")
        entries[current].append(stripped.split(" #", 1)[0].rstrip())
    for name, lines in entries.items():
        if not any("--hash=sha256:" in line for line in lines):
            raise ValueError(f"ハッシュのないパッケージがあります: {name}")
    return {name: "\n".join(lines).rstrip(" \\") for name, lines in entries.items()}


def split_lock(text: str) -> dict[str, str]:
    """{出力ファイル名: 中身}。ソースからビルドするものが無ければ ValueError。"""
    entries = parse_entries(text)
    missing = [name for name in SOURCE_BUILT if name not in entries]
    if missing:
        raise ValueError(f"固定に含まれていません: {', '.join(missing)}")
    files = {fname: entries[name] + "\n" for name, fname in SOURCE_BUILT.items()}
    files[BASE_FILE] = "\n".join(v for k, v in entries.items() if k not in SOURCE_BUILT) + "\n"
    return files


def main(argv: list[str]) -> int:
    if len(argv) != 3 or argv[0] != "split":
        print("使い方: python packaging/lock_tools.py split <requirements-build.txt> <出力フォルダー>", file=sys.stderr)
        return 2
    out = Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for fname, content in split_lock(Path(argv[1]).read_text(encoding="utf-8")).items():
        (out / fname).write_text(content, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
