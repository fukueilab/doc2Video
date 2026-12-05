"""実行中のジョブ（原稿作成・動画生成）の中止。

ジョブは1度に1つしか動かないので、中止の合図はプロセスで1つ持つ。合図を確かめるのはジョブのスレッドだけで、
同じときに画面から行う短い処理（挿入した動画の確認など）は止めない。
"""

from __future__ import annotations

import threading
from typing import Any

_event = threading.Event()
_job_thread: int | None = None


class JobCancelled(BaseException):
    """利用者が中止した。

    BaseException にするのは、AI の呼び出しの失敗を許す処理（`except Exception` で別の値に切り替える、長さの調整・
    見出し・表紙など）に中止を飲み込ませないため。run_scripting / run_rendering が名前で受け止める。
    """

    def __init__(self) -> None:
        super().__init__("中止しました。")


def reset() -> None:
    """前の中止の合図を消す。ジョブを始める前に、JobRunner のロックの中で呼ぶ
    （スレッドが動き出す前に届いた「中止」を、begin() で消してしまわないため）。"""
    _event.clear()


def begin() -> None:
    """ジョブの開始（ジョブのスレッドで呼ぶ）。このスレッドが中止の合図を確かめるようにする。"""
    global _job_thread
    _job_thread = threading.get_ident()


def end() -> None:
    global _job_thread
    _job_thread = None
    _event.clear()


def request() -> None:
    """中止を頼む（画面の「中止」）。ジョブは次に確かめたところで止まる。"""
    _event.set()


def requested() -> bool:
    """ジョブのスレッドで、中止を頼まれているか。"""
    return _event.is_set() and threading.get_ident() == _job_thread


def check() -> None:
    """ジョブのスレッドで中止を頼まれていたら JobCancelled を出す。"""
    if requested():
        raise JobCancelled()


class Guarded:
    """AI の接続先の呼び出しの前（原稿の AI は後も）で中止を確かめる。1回の呼び出しの途中では止められない（Google・VOICEVOX）。

    音声（synthesize）は呼び出しの後では確かめない。できた音声を保存して、次の動画生成で使い回すため
    （次の文の呼び出しの前で止まる）。
    """

    _CHECK_AFTER = ("generate_json", "generate_text")
    _CHECK_BEFORE = (*_CHECK_AFTER, "synthesize")

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        value = getattr(self._inner, name)
        if name in self._CHECK_BEFORE and callable(value):
            after = name in self._CHECK_AFTER

            def call(*args: Any, **kwargs: Any) -> Any:
                check()
                result = value(*args, **kwargs)
                if after:
                    check()
                return result

            return call
        return value
