# Contributing to doc2Video

doc2Video is a personal project. Issues and suggestions can be posted in English or Japanese, but replies may take a long
time, and we may not be able to answer every one. Pull requests are not refused either, but depending on the direction of the
project and what we can maintain, we may not be able to merge them. For larger changes, please open an issue to discuss the
idea first.
（doc2Video は個人開発のプロジェクトです。Issue や提案は日本語でも英語でも投稿できますが、お返事に時間がかかったり、
すべてにはお答えできなかったりします。プルリクエストも拒否はしませんが、プロジェクトの方針や保守の都合により、取り込めない場合が
あります。大きな変更は、事前に Issue でご相談ください。）

## Reporting bugs / requesting features

- Search [existing issues](https://github.com/fukueilab/doc2Video/issues) first.
- Use the issue templates. For bugs, include your Windows version, the app version (bottom-left bar of the window), the AI
  connections and models you use (Settings → AI), the type of input, and the error message shown in the app.
- Please remove personal information (names, paths, document contents, API keys) from logs and screenshots.
- Security problems: do **not** open a public issue. See [SECURITY.md](SECURITY.md).

## Development setup

```powershell
git clone https://github.com/fukueilab/doc2Video.git
cd doc2Video
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -e .[dev]
.venv\Scripts\python -m uvicorn doc2video.app:app --port 8000
```

- Python 3.12, Windows 10/11, and [FFmpeg](https://ffmpeg.org/) on `PATH` (for example `winget install Gyan.FFmpeg`).
- Back end: `doc2video/` (FastAPI; AI calls are gathered in `doc2video/ai/`). Front end: `doc2video/static/` (plain HTML/JS/CSS).
  Installed-app entry point: `doc2video/desktop.py` (pywebview window and tray icon).
- Comments, log messages and UI text in the code are written in Japanese; follow the surrounding code.

## Before opening a pull request

```powershell
.venv\Scripts\python -m pytest
.venv\Scripts\ruff check .
```

- **Tests**: add or update tests for your change. AI calls must be mocked (see `tests/conftest.py`); tests must never use real
  API keys, your real settings or data folder, or download models. Tests that need a real API, a local GGUF model or VOICEVOX
  Nemo are marked `live` and are excluded by default (`pytest -m live`; set `DOC2VIDEO_LIVE_GEMMA` to the `.gguf` path).
- **Never commit** model files (`*.gguf`), recordings, `settings.json`, `data/` or `.env`.
- Add an entry under `[Unreleased]` in [CHANGELOG.md](CHANGELOG.md), and update the README if user-visible behavior changes.
- Use a branch named `feature/<slug>` or `fix/<slug>`, keep one task per commit, and explain *why* in the commit message.

By contributing, you agree that your contributions are licensed under the [MIT License](LICENSE).
