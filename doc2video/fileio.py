"""ファイルの保存まわりの共通処理。"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from pathlib import Path

logger = logging.getLogger(__name__)

REPLACE_RETRIES = 20
REPLACE_WAIT_SEC = 0.1


def replace_with_retry(src: str | Path, dst: Path) -> None:
    """os.replace を、他のアプリ（ウイルス対策ソフトや別の読み込み）が一瞬ファイルを開いていても通るよう再試行する。

    Windows では置き換え先を誰かが開いていると「アクセスが拒否されました」（PermissionError）になるため。
    """
    for attempt in range(REPLACE_RETRIES):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == REPLACE_RETRIES - 1:
                raise
            time.sleep(REPLACE_WAIT_SEC)


BACKUP_SUFFIX = ".bak"


def backup_path(path: Path) -> Path:
    """`project.json` → `project.json.bak` のように、1世代前の内容を残すファイルの場所。"""
    return path.with_name(path.name + BACKUP_SUFFIX)


def keep_backup(path: Path) -> None:
    """置き換える前の `path` の内容を `<名前>.bak` に1世代残す。

    今のファイルが JSON として読めるときだけ残す（壊れた内容で、正しいバックアップを上書きしないため）。
    バックアップに失敗しても保存そのものは止めない（ログに残す）。
    """
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return
    except OSError as exc:
        logger.warning("%s のバックアップを作れませんでした: %s", path.name, exc)
        return
    try:
        json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        logger.warning("%s が読めない内容のため、バックアップを更新しません", path.name)
        return
    bak = backup_path(path)
    tmp: str | None = None
    try:
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.bak.", suffix=".tmp")
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        replace_with_retry(tmp, bak)
    except OSError as exc:
        if tmp is not None:
            Path(tmp).unlink(missing_ok=True)
        logger.warning("%s のバックアップを作れませんでした: %s", path.name, exc)
