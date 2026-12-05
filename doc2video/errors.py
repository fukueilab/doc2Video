"""アプリ共通の例外。API 層で HTTP ステータスに対応させる。"""


class InputError(ValueError):
    """利用者の入力に問題がある（HTTP 400）。"""


class ConflictError(RuntimeError):
    """別のジョブが実行中など、今は受け付けられない（HTTP 409）。"""


class AIError(RuntimeError):
    """AI 呼び出しの失敗。メッセージは利用者向けの日本語。"""
