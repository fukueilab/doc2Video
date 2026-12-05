"""環境変数 / `.env` から設定を読み込む。"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from doc2video import paths

DEFAULT_TEXT_MODEL = "gemini-3.8-flash"
DEFAULT_TTS_MODEL = "gemini-3.8-flash-tts"


@dataclass
class Settings:
    ai_backend: str = "vertex"
    project: str | None = None
    location: str = "global"
    api_key: str | None = None
    text_model: str = DEFAULT_TEXT_MODEL
    tts_model: str = DEFAULT_TTS_MODEL
    font_path: str | None = None
    data_dir: Path = field(default_factory=paths.default_projects_dir)


def _read_dotenv(path: Path) -> dict[str, str]:
    """シンプルな KEY=VALUE 形式の .env を読む（# はコメント）。"""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """設定を読み込む。env を省略すると `.env` → 環境変数の順で上書きする。"""
    if env is None:
        merged = _read_dotenv(paths.dotenv_path())
        merged.update(os.environ)
        env = merged

    def get(key: str) -> str | None:
        value = env.get(key)
        return value.strip() if value and value.strip() else None

    backend = (get("D2V_AI_BACKEND") or "vertex").lower()
    if backend not in ("vertex", "aistudio", "local"):
        raise ValueError(
            f"D2V_AI_BACKEND は vertex / aistudio / local のいずれかを指定してください（現在: {backend}）"
        )
    return Settings(
        ai_backend=backend,
        project=get("GOOGLE_CLOUD_PROJECT"),
        location=get("GOOGLE_CLOUD_LOCATION") or "global",
        api_key=get("GEMINI_API_KEY") or get("GOOGLE_API_KEY"),
        text_model=get("D2V_TEXT_MODEL") or DEFAULT_TEXT_MODEL,
        tts_model=get("D2V_TTS_MODEL") or DEFAULT_TTS_MODEL,
        font_path=get("D2V_FONT_PATH"),
        data_dir=Path(get("D2V_DATA_DIR") or paths.default_projects_dir(env)),
    )


def ai_defaults(settings: Settings) -> dict[str, Any]:
    """設定画面の AI 設定の初期値（settings.json にまだ値がないときに使う）。環境変数・.env から作る。"""
    from doc2video.ai.voicevox import default_exe

    return {
        "script_backend": settings.ai_backend,
        "tts_backend": settings.ai_backend,
        "gcp_project": settings.project or "",
        "gcp_location": settings.location,
        "aistudio_api_key": settings.api_key or "",
        "text_model": settings.text_model,
        "tts_model": settings.tts_model,
        "voicevox_exe": default_exe(),
    }
