"""画面表示用の書式。"""

from __future__ import annotations


def format_length(seconds: float) -> str:
    """動画の長さを「mm分ss秒」にする。1時間以上のときだけ「1時間1分1秒」のように時・分・秒で表す。"""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}時間{minutes}分{secs}秒"
    return f"{minutes:02d}分{secs:02d}秒"


def format_elapsed(seconds: float) -> str:
    """かかった時間を「1分23秒」「45秒」「1時間2分3秒」のように表す。"""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}時間{minutes}分{secs}秒"
    if minutes:
        return f"{minutes}分{secs}秒"
    return f"{secs}秒"


def format_estimate(seconds: float) -> str:
    """動画の長さの見込みを「約 1 分 30 秒」「約 45 秒」のように表す。"""
    total = max(0, int(round(seconds)))
    minutes, secs = divmod(total, 60)
    if minutes:
        return f"約 {minutes} 分 {secs} 秒"
    return f"約 {secs} 秒"
