"""Google の AI 呼び出しの接続先（Vertex AI / Google AI Studio）を切り替える。"""

from __future__ import annotations

from typing import Any

from google import genai
from google.auth.exceptions import DefaultCredentialsError
from google.genai import types

from doc2video.errors import AIError
from doc2video.settings_store import AppSettings

REQUEST_TIMEOUT_MS = 180_000

ADC_HELP = (
    "Vertex AI の認証情報が見つかりません。`gcloud auth application-default login` を実行してから"
    "サーバーを再起動してください（または設定画面の「AI 設定」で Google AI Studio を選んでください）。"
)
API_KEY_HELP = "Google AI Studio を使うには、設定画面の「AI 設定」で API キーを入力してください。"


def get_client(backend: str, app: AppSettings) -> genai.Client:
    """接続先（vertex / aistudio）と設定画面の AI 設定から genai.Client を作る。"""
    if backend == "aistudio":
        if not app.aistudio_api_key:
            raise AIError(API_KEY_HELP)
        # AI Studio の TTS（speechConfig）は v1 では受け付けられないため v1beta を使う。
        return genai.Client(
            api_key=app.aistudio_api_key,
            http_options=types.HttpOptions(api_version="v1beta", timeout=REQUEST_TIMEOUT_MS),
        )
    if backend != "vertex":
        raise ValueError(f"Google の接続先ではありません: {backend}")
    try:
        kwargs: dict = {
            "vertexai": True,
            "location": app.gcp_location or "global",
            "http_options": types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),
        }
        if app.gcp_project:
            kwargs["project"] = app.gcp_project
        return genai.Client(**kwargs)
    except DefaultCredentialsError as exc:
        raise AIError(ADC_HELP) from exc


_MODEL_PREFIXES = ("publishers/google/models/", "models/")
_NOT_SCRIPT = ("tts", "embedding", "image", "live", "audio")


def _model_id(name: str) -> str:
    for prefix in _MODEL_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name.rsplit("/", 1)[-1]


def list_models(client: Any, target: str) -> list[str]:
    """接続先で使えるモデルの ID を、台本作成向け（script）か音声合成向け（tts）に絞って返す。"""
    if target not in ("script", "tts"):
        raise ValueError(f"target は script か tts です: {target}")
    ids: set[str] = set()
    for model in client.models.list():
        name = _model_id(str(getattr(model, "name", "") or ""))
        lower = name.lower()
        if not name:
            continue
        actions = getattr(model, "supported_actions", None)
        if actions and "generateContent" not in actions:
            continue
        if target == "tts":
            if "tts" in lower:
                ids.add(name)
        elif "gemini" in lower and not any(word in lower for word in _NOT_SCRIPT):
            ids.add(name)
    return sorted(ids)


def describe_error(exc: BaseException) -> str:
    """AI 呼び出しの例外を、対処方法付きの日本語メッセージにする。"""
    if isinstance(exc, AIError):
        return str(exc)
    if isinstance(exc, DefaultCredentialsError):
        return ADC_HELP
    text = str(exc)
    lower = text.lower()
    if "429" in text or "resource_exhausted" in lower or "quota" in lower:
        return (
            "AI の利用上限（クォータ）に達しました。しばらく待ってから再実行するか、"
            f"Google Cloud コンソールでクォータを確認してください。（詳細: {text[:200]}）"
        )
    if (
        "401" in text
        or "403" in text
        or "permission" in lower
        or "api key" in lower
        or "unauthenticated" in lower
    ):
        return (
            "AI の認証または権限に問題があります。Vertex AI の場合は `gcloud auth application-default login` と"
            "プロジェクトの Vertex AI API の有効化を、AI Studio の場合は AI 設定の API キーを確認してください。"
            f"（詳細: {text[:200]}）"
        )
    if "404" in text and "model" in lower:
        return f"指定した AI モデルが見つかりません。設定画面の「AI 設定」でモデルを確認してください。（詳細: {text[:200]}）"
    return f"AI の呼び出しに失敗しました: {text[:300]}"
