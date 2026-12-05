"""GGUF 形式 AI モデルのダウンロード支援。

Hugging Face の決まった 2 つのモデルだけを、別スレッドでダウンロードする。公開されている SHA-256 で照合し、
合格したものだけを保存先に置く（途中のファイルは `<名前>.part`）。標準ライブラリの urllib だけを使う。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from doc2video.errors import ConflictError, InputError

logger = logging.getLogger(__name__)

HF_HOST = "https://huggingface.co/"
CHUNK_BYTES = 1024 * 1024
TIMEOUT_SEC = 30
DISK_MARGIN_BYTES = 256 * 1024 * 1024  # 保存先の空きは、ファイルの大きさに加えてこれだけ残す


@dataclass(frozen=True)
class ModelEntry:
    key: str
    repo: str
    filename: str
    label: str
    approx_bytes: int  # 画面に出す目安（実際の大きさは Hugging Face から取る）

    @property
    def url(self) -> str:
        return f"{HF_HOST}{self.repo}/resolve/main/{self.filename}"

    @property
    def page_url(self) -> str:
        return f"{HF_HOST}{self.repo}"


# 主に使うのは E4B。PC の性能が低いとき（空きメモリが足りない）は E2B を案内する
MODEL_CATALOG: tuple[ModelEntry, ...] = (
    ModelEntry(
        key="e4b",
        repo="unsloth/gemma-4-E4B-it-qat-GGUF",
        filename="gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf",
        label="Gemma 4 E4B（標準）",
        approx_bytes=4_215_695_776,
    ),
    ModelEntry(
        key="e2b",
        repo="unsloth/gemma-4-E2B-it-qat-GGUF",
        filename="gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf",
        label="Gemma 4 E2B（軽量・メモリが少ない PC 向け）",
        approx_bytes=2_620_370_976,
    ),
)


def find_entry(key: str) -> ModelEntry:
    for entry in MODEL_CATALOG:
        if entry.key == key:
            return entry
    raise InputError("ダウンロードできるモデルを選んでください。")


@dataclass(frozen=True)
class RemoteFile:
    size: int
    sha256: str


Opener = Callable[[str], AbstractContextManager[Any]]


def _urlopen(url: str) -> AbstractContextManager[Any]:
    if not url.startswith(HF_HOST):
        raise InputError("ダウンロードできるのは Hugging Face のモデルだけです。")
    request = urllib.request.Request(url, headers={"User-Agent": "doc2Video"})  # noqa: S310 - https のみ（上で確認）
    return urllib.request.urlopen(request, timeout=TIMEOUT_SEC)  # noqa: S310


def fetch_model_info(entry: ModelEntry, opener: Opener | None = None) -> RemoteFile:
    """Hugging Face が公開しているファイルの大きさと SHA-256（LFS の oid）を取る。"""
    url = f"{HF_HOST}api/models/{entry.repo}/tree/main"
    with (opener or _urlopen)(url) as response:
        data = json.loads(response.read().decode("utf-8"))
    for item in data if isinstance(data, list) else []:
        if item.get("path") != entry.filename:
            continue
        lfs = item.get("lfs") or {}
        size = lfs.get("size") or item.get("size")
        sha = lfs.get("oid")
        if isinstance(size, int) and size > 0 and isinstance(sha, str) and len(sha) == 64:
            return RemoteFile(size=size, sha256=sha.lower())
    raise RuntimeError(f"Hugging Face にモデルのファイル（{entry.filename}）が見つかりません。")


def _describe(exc: BaseException) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        return f"Hugging Face がエラー（{exc.code}）を返しました。しばらくしてからやり直してください。"
    if isinstance(exc, urllib.error.URLError):
        return f"Hugging Face に接続できませんでした。インターネットの接続を確かめてください。（{exc.reason}）"
    if isinstance(exc, TimeoutError):
        return "Hugging Face からの応答がありませんでした。インターネットの接続を確かめてください。"
    if isinstance(exc, OSError):
        return f"ファイルを書き込めませんでした: {exc.strerror or exc}"
    return str(exc) or exc.__class__.__name__


class _Cancelled(Exception):
    pass


RUNNING_STATES = ("preparing", "downloading", "verifying")


class ModelDownloader:
    """ダウンロードを 1 本だけ、別スレッドで行う。状態は snapshot() で読む。"""

    def __init__(
        self,
        opener: Opener | None = None,
        free_bytes: Callable[[Path], int] | None = None,
        sync: bool = False,
    ) -> None:
        self._opener = opener
        self._free_bytes = free_bytes or (lambda path: shutil.disk_usage(path).free)
        self._sync = sync
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._state: dict[str, Any] = {"state": "idle"}

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def running(self) -> bool:
        return self.snapshot()["state"] in RUNNING_STATES

    def _set(self, **values: Any) -> None:
        with self._lock:
            self._state.update(values)

    def start(self, entry: ModelEntry, dest_dir: Path) -> dict[str, Any]:
        with self._lock:
            if self._state["state"] in RUNNING_STATES:
                raise ConflictError("モデルをダウンロード中です。終わるか、中止してからやり直してください。")
            self._cancel.clear()
            self._state = {
                "state": "preparing",
                "key": entry.key,
                "filename": entry.filename,
                "done_bytes": 0,
                "total_bytes": entry.approx_bytes,
                "message": "Hugging Face に問い合わせています…",
                "path": None,
            }
        if self._sync:
            self._run(entry, dest_dir)
        else:
            threading.Thread(target=self._run, args=(entry, dest_dir), name="model-download", daemon=True).start()
        return self.snapshot()

    def cancel(self) -> dict[str, Any]:
        if self.running():
            self._cancel.set()
        return self.snapshot()

    def _run(self, entry: ModelEntry, dest_dir: Path) -> None:
        part = dest_dir / f"{entry.filename}.part"
        # 終わった状態（done / failed / cancelled）は、途中のファイルを消した後で公開する
        # （画面が終わりを知った時点で .part が残っていたり、次の開始と消去が重なったりしないように）
        outcome: dict[str, Any] = {}
        try:
            info = fetch_model_info(entry, self._opener)
            if self._cancel.is_set():
                raise _Cancelled
            dest = dest_dir / entry.filename
            if dest.is_file() and dest.stat().st_size == info.size:
                outcome = {"state": "done", "path": str(dest), "done_bytes": info.size,
                           "total_bytes": info.size, "message": "このモデルはすでに保存先にあります。"}
                return
            dest_dir.mkdir(parents=True, exist_ok=True)
            free = self._free_bytes(dest_dir)
            if free < info.size + DISK_MARGIN_BYTES:
                raise RuntimeError(
                    f"保存先の空き容量が足りません（必要 約 {(info.size + DISK_MARGIN_BYTES) / 1024**3:.1f} GB"
                    f" / 空き {free / 1024**3:.1f} GB）: {dest_dir}"
                )
            self._remove_stale_parts(dest_dir)
            self._set(state="downloading", total_bytes=info.size, done_bytes=0,
                      message="ダウンロードしています…")
            digest = hashlib.sha256()
            done = 0
            with (self._opener or _urlopen)(entry.url) as response, part.open("wb") as out:
                while chunk := response.read(CHUNK_BYTES):
                    if self._cancel.is_set():
                        raise _Cancelled
                    done += len(chunk)
                    if done > info.size:  # 公開されている大きさより多い。書き続けない
                        raise RuntimeError("ダウンロードしたファイルが Hugging Face の公開値より大きくなりました。やり直してください。")
                    out.write(chunk)
                    digest.update(chunk)
                    self._set(done_bytes=done)
            if self._cancel.is_set():
                raise _Cancelled
            self._set(state="verifying", message="ファイルを確かめています…")
            if done != info.size:
                raise RuntimeError(f"ダウンロードしたファイルの大きさが合いません（{done:,} / {info.size:,} バイト）。やり直してください。")
            if digest.hexdigest() != info.sha256:
                raise RuntimeError("ダウンロードしたファイルが Hugging Face の公開値と一致しません（SHA-256）。やり直してください。")
            if self._cancel.is_set():
                raise _Cancelled
            os.replace(part, dest)
            outcome = {"state": "done", "path": str(dest), "message": "ダウンロードして、ファイルを確かめました。"}
            logger.info("モデルをダウンロードしました: %s", dest)
        except _Cancelled:
            outcome = {"state": "cancelled", "message": "ダウンロードを中止しました。"}
        except Exception as exc:  # noqa: BLE001 - 理由を画面に出す
            logger.warning("モデルのダウンロードに失敗しました: %s", exc)
            outcome = {"state": "failed", "message": _describe(exc)}
        finally:
            try:
                part.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("途中のファイルを消せませんでした: %s（%s）", part, exc)
            self._set(**(outcome or {"state": "failed", "message": "ダウンロードが途中で止まりました。"}))

    @staticmethod
    def _remove_stale_parts(dest_dir: Path) -> None:
        """前の途中のファイル（アプリを閉じて残ったもの。どのモデルのものも）を消す。"""
        for e in MODEL_CATALOG:
            try:
                (dest_dir / f"{e.filename}.part").unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("前の途中のファイルを消せませんでした: %s（%s）", e.filename, exc)
