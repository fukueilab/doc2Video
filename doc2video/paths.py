"""データの置き場所を1か所で決める。

- 開発時: リポジトリの `data/`（相対パス。今までと同じ）と `.env`
- インストール版（PyInstaller で固めたもの）: `%LOCALAPPDATA%\\doc2Video\\`
- 環境変数 `D2V_DATA_DIR`（プロジェクトの置き場所）があれば、config.load_settings がそれを優先する
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path

APP_NAME = "doc2Video"


def is_frozen() -> bool:
    """PyInstaller で固めたインストール版として動いているか。"""
    return bool(getattr(sys, "frozen", False))


def _resolve(env: Mapping[str, str] | None, frozen: bool | None) -> tuple[Mapping[str, str], bool]:
    return (os.environ if env is None else env), (is_frozen() if frozen is None else frozen)


def bundled_assets_dir() -> Path:
    """同梱した画像・標準 BGM の置き場所（インストール版は PyInstaller の展開先、開発時はリポジトリの assets/）。"""
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1])) / "assets"


def app_data_dir(env: Mapping[str, str] | None = None, frozen: bool | None = None) -> Path:
    env, frozen = _resolve(env, frozen)
    if not frozen:
        return Path("data")
    base = env.get("LOCALAPPDATA")
    root = Path(base) if base else Path.home() / "AppData" / "Local"
    return root / APP_NAME


def default_projects_dir(env: Mapping[str, str] | None = None, frozen: bool | None = None) -> Path:
    return app_data_dir(env, frozen) / "projects"


def dotenv_path(env: Mapping[str, str] | None = None, frozen: bool | None = None) -> Path:
    env, frozen = _resolve(env, frozen)
    return app_data_dir(env, frozen) / ".env" if frozen else Path(".env")


def logs_dir(env: Mapping[str, str] | None = None, frozen: bool | None = None) -> Path:
    return app_data_dir(env, frozen) / "logs"


def models_dir(env: Mapping[str, str] | None = None, frozen: bool | None = None) -> Path:
    return app_data_dir(env, frozen) / "models"


def default_model_dirs(env: Mapping[str, str] | None = None, frozen: bool | None = None) -> list[str]:
    env, frozen = _resolve(env, frozen)
    return [str(models_dir(env, frozen))] if frozen else ["data/models"]
