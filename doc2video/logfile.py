"""動作ログのファイル。

起動ごとに `logs/<起動日時>.log`（例 `2026-11-29T10-22-31.log`）に書き、古いものは新しい順に KEEP_FILES 個まで残す。
インストール版（desktop.py）と、開発時の `uvicorn doc2video.app:app` の両方で使う。
"""

from __future__ import annotations

import logging
import logging.handlers
from datetime import datetime
from pathlib import Path

KEEP_FILES = 20
MAX_BYTES = 5_000_000  # 1つのファイルがこれを超えたら回転する（.1 .2）
BACKUP_COUNT = 2
_MARK = "_d2v_desktop"  # このモジュールが付けたハンドラーの印（二重に付けない・テストで外す）


def log_file_name(now: datetime) -> str:
    return now.strftime("%Y-%m-%dT%H-%M-%S") + ".log"


def is_configured() -> bool:
    """このプロセスで、すでにファイルのログを用意したか。"""
    return any(getattr(h, _MARK, False) for h in logging.getLogger().handlers)


def _remove_old(log_dir: Path, keep: int) -> None:
    """起動日時の名前のログ（と回転したもの）を、新しい順に keep 回分だけ残す。"""
    starts = sorted(
        {p.name.split(".log")[0] for p in log_dir.glob("????-??-??T??-??-??*.log*")}, reverse=True
    )
    for stem in starts[keep:]:
        for path in log_dir.glob(f"{stem}.log*"):
            try:
                path.unlink()
            except OSError:
                pass  # 開いたままのログなどは次の起動で消す


def setup_file_logging(log_dir: Path, now: datetime | None = None, keep: int = KEEP_FILES) -> Path | None:
    """ログをファイルに出す。書けなければ None（起動は続ける）。すでに用意していれば何もしない。"""
    for h in logging.getLogger().handlers:
        if getattr(h, _MARK, False):
            return Path(h.baseFilename) if isinstance(h, logging.FileHandler) else None
    now = now or datetime.now()
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        stem = log_file_name(now)[:-4]
        n = 1
        while True:
            path = log_dir / (f"{stem}.log" if n == 1 else f"{stem}-{n}.log")
            try:
                # 同じ秒に別のプロセスが起動しても同じファイルを取り合わないよう、無いときだけ作って名前を確保する
                with open(path, "x", encoding="utf-8"):
                    pass
                break
            except FileExistsError:
                n += 1
        handler = logging.handlers.RotatingFileHandler(
            path, maxBytes=MAX_BYTES, backupCount=BACKUP_COUNT, encoding="utf-8"
        )
    except OSError:
        return None
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    setattr(handler, _MARK, True)
    root = logging.getLogger()
    root.addHandler(handler)
    if root.level > logging.INFO or root.level == logging.NOTSET:
        root.setLevel(logging.INFO)
    _remove_old(log_dir, keep)
    return path
