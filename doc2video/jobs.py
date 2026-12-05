"""バックグラウンドジョブ（1プロセス1ジョブずつ）。"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

from doc2video import cancel
from doc2video.errors import ConflictError

logger = logging.getLogger(__name__)


class JobRunner:
    """同時に1件だけジョブを実行する。sync=True のときは呼び出し元のスレッドで実行する（テスト用）。"""

    def __init__(self, sync: bool = False) -> None:
        self.sync = sync
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.busy_project_id: str | None = None

    def busy(self) -> bool:
        return self.busy_project_id is not None

    def start(self, name: str, fn: Callable[[], None]) -> None:
        with self._lock:
            if self.busy_project_id is not None:
                raise ConflictError("別の生成処理が実行中です。終わってからもう一度実行してください。")
            self.busy_project_id = name
            cancel.reset()  # 前のジョブの中止の合図を消す（このジョブへの「中止」はこの後に届く）

        def run() -> None:
            cancel.begin()
            try:
                fn()
            except Exception:  # noqa: BLE001 - ジョブ側で状態を記録する。ここではログだけ残す
                logger.exception("ジョブ %s で予期しないエラーが発生しました", name)
            finally:
                cancel.end()
                with self._lock:
                    self.busy_project_id = None

        if self.sync:
            run()
            return
        self._thread = threading.Thread(target=run, name=f"job-{name}", daemon=True)
        self._thread.start()

    def cancel(self, name: str) -> bool:
        """実行中のジョブ name の中止を頼む。実行中でなければ False。"""
        with self._lock:
            if self.busy_project_id != name:
                return False
            cancel.request()
            return True

    def join(self, timeout: float | None = None) -> None:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
