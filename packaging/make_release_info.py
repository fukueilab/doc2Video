"""配布物に付ける記録を作る: SHA256SUMS.txt・SBOM（CycloneDX 1.5 の JSON）・build-info.json。

受け取る側が `Get-FileHash` で照合でき、何がどの版で入っているか・どのコミットからビルドしたかを残すため。
ビルド用の venv の python で実行する（SBOM はその venv に入っているパッケージから作る）:

    python packaging/make_release_info.py --installer dist/installer/doc2Video-Setup-<版>.exe --out dist/installer \
        --version <SemVer> --inno-version 6.7.3 --lock packaging/requirements-build.txt --llama-wheel <wheel>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SUMS_FILE = "SHA256SUMS.txt"
SBOM_FILE = "doc2Video-sbom.cdx.json"
INFO_FILE = "build-info.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info(root: Path = ROOT) -> dict[str, Any]:
    """ビルドしたコミットと、コミットしていない変更があるか（dirty）。git が使えなければ None。"""

    def run(*args: str) -> str | None:
        try:
            out = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    commit = run("rev-parse", "HEAD")
    # 追跡していない新しいファイル（.gitignore の対象は除く）もビルドに入りうるので、変更として数える
    status = run("status", "--porcelain", "--untracked-files=normal")
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


def write_sums(out_dir: Path, files: list[Path]) -> Path:
    """`<sha256>  <ファイル名>`（sha256sum と同じ形）で書く。"""
    lines = [f"{sha256_file(p)}  {p.name}" for p in files]
    path = Path(out_dir) / SUMS_FILE
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _license_of(dist: metadata.Distribution) -> str | None:
    meta = dist.metadata
    value = meta.get("License-Expression") or ""
    if not value:
        lic = meta.get("License") or ""
        value = lic.splitlines()[0][:100] if lic.strip() else ""
    if not value:
        classifiers = [c.split("::")[-1].strip() for c in meta.get_all("Classifier") or [] if c.startswith("License ::")]
        value = classifiers[0] if classifiers else ""
    return value or None


# ビルドに使うだけで同梱しないもの（packaging/doc2video.spec の excludes と合わせる）
NOT_BUNDLED = {"setuptools", "pip", "wheel", "pyinstaller", "pyinstaller-hooks-contrib", "altgraph", "pefile",
               "pywin32-ctypes", "packaging", "hatchling"}


def _norm(name: str) -> str:
    return name.lower().replace("_", "-").replace(".", "-")


def bundled_dists(dists: list[metadata.Distribution]) -> list[metadata.Distribution]:
    return [d for d in dists if _norm(d.metadata["Name"]) not in NOT_BUNDLED | {"doc2video"}]


def build_sbom(
    dists: list[metadata.Distribution],
    app_version: str,
    timestamp: str,
    extra: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """同梱するパッケージの一覧（CycloneDX 1.5）。extra は Python 本体など、パッケージ以外に同梱するもの。"""
    components = list(extra or [])
    for dist in dists:
        name, version = dist.metadata["Name"], dist.version
        component: dict[str, Any] = {
            "type": "library",
            "name": name,
            "version": version,
            "purl": f"pkg:pypi/{name.lower().replace('_', '-')}@{version}",
        }
        lic = _license_of(dist)
        if lic:
            component["licenses"] = [{"license": {"name": lic}}]
        components.append(component)
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": f"urn:uuid:{uuid.uuid4()}",
        "version": 1,
        "metadata": {
            "timestamp": timestamp,
            "component": {"type": "application", "name": "doc2Video", "version": app_version},
        },
        "components": components,
    }


def build_info(
    *,
    app_version: str,
    installer: Path,
    timestamp: str,
    git: dict[str, Any],
    inno_version: str | None,
    lock: Path | None,
    llama_wheel: Path | None,
) -> dict[str, Any]:
    def ver(dist: str) -> str | None:
        try:
            return metadata.version(dist)
        except metadata.PackageNotFoundError:
            return None

    return {
        "app": "doc2Video",
        "version": app_version,
        "built_at": timestamp,
        "git_commit": git.get("commit"),
        "git_dirty": git.get("dirty"),
        "installer": {"file": installer.name, "size": installer.stat().st_size, "sha256": sha256_file(installer)},
        "python": platform.python_version(),
        "pyinstaller": ver("pyinstaller"),
        "inno_setup": inno_version,
        "lock_file": {"file": lock.name, "sha256": sha256_file(lock)} if lock else None,
        "llama_cpp_python_wheel": {"file": llama_wheel.name, "sha256": sha256_file(llama_wheel)} if llama_wheel else None,
        "windows_build_host": platform.platform(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="配布物の SHA256・SBOM・ビルドの記録を作る")
    parser.add_argument("--installer", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--version", required=True)
    parser.add_argument("--inno-version")
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--llama-wheel", type=Path)
    args = parser.parse_args(argv)

    if not args.installer.is_file():
        print(f"インストーラーが見つかりません: {args.installer}", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).isoformat(timespec="seconds")
    git = git_info()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    # 実行時の依存（pyproject の dependencies と extras）だけをたどる。PyInstaller はビルドの道具なので含めない
    from collect_licenses import EXTRA_ROOTS, closure, root_requirements  # 同じ「同梱するもの」の範囲で作る

    roots = [r for r in root_requirements() if r not in EXTRA_ROOTS]
    dists = bundled_dists(closure(roots))
    extra = [
        {"type": "platform", "name": "CPython", "version": platform.python_version(),
         "purl": f"pkg:generic/python@{platform.python_version()}"},
        {"type": "library", "name": "PyInstaller bootloader", "version": metadata.version("pyinstaller"),
         "purl": f"pkg:pypi/pyinstaller@{metadata.version('pyinstaller')}",
         "description": "doc2Video.exe の起動部分（ソースからビルド）"},
        {"type": "library", "name": "llama.cpp / ggml", "version": metadata.version("llama-cpp-python"),
         "description": "llama-cpp-python に含まれる共有ライブラリ（GGML_NATIVE=OFF でソースからビルド）",
         "licenses": [{"license": {"id": "MIT"}}]},
    ]
    sbom = build_sbom(dists, args.version, timestamp, extra)
    (args.out / SBOM_FILE).write_text(json.dumps(sbom, ensure_ascii=False, indent=2), encoding="utf-8")

    info = build_info(
        app_version=args.version,
        installer=args.installer,
        timestamp=timestamp,
        git=git,
        inno_version=args.inno_version,
        lock=args.lock,
        llama_wheel=args.llama_wheel,
    )
    (args.out / INFO_FILE).write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    write_sums(args.out, [args.installer, args.out / SBOM_FILE, args.out / INFO_FILE])
    if git.get("dirty"):
        print("注意: コミットしていない変更がある状態でビルドしました（build-info.json の git_dirty）。配布用には使わないでください。")
    print(f"記録を作りました: {args.out / SUMS_FILE}、{SBOM_FILE}、{INFO_FILE}（コンポーネント {len(dists)} 件）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
