<div align="center">

# doc2Video

**Turn a document — text, a script or a PDF — into a narrated, subtitled explainer video (MP4) on your own Windows PC.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Version](https://img.shields.io/badge/version-1.0.0--beta.3-orange)
![Platform](https://img.shields.io/badge/platform-Windows%2010%20%7C%2011-blue)

English | [日本語](README.ja.md)

</div>

doc2Video takes a document, has an AI write the explanation scene by scene, reads it aloud with a synthetic voice, and renders a
1920×1080 MP4 with slides and subtitles (burned in with FFmpeg). Before the video is made you can review and edit every scene.
The user interface is in **Japanese**; this README is a summary, and the detailed feature description is in [README.ja.md](README.ja.md).

> **Pre-release.** The current version is `1.0.0-beta.3`, a test build before the stable 1.0.0. Features are in place, but expect rough edges.
>
> **Narration and subtitles are written for Japanese.** The built-in prompts, voices (Gemini voices, VOICEVOX Nemo) and subtitle
> layout target Japanese content. The on-PC speech engine **VOICEVOX Nemo Engine reads Japanese only**.
>
> **Tested only on Japanese Windows.** doc2Video has been checked only on a Japanese-language Windows PC. Other OS or display
> languages and non-Japanese documents are untested: expect garbled text, broken subtitles or parts that do not work.

## Intro video
Click a thumbnail to watch on YouTube.

| 日本語 (Japanese) | English |
|:---:|:---:|
| [![doc2Video intro video (Japanese)](https://img.youtube.com/vi/NyIodEm1H1E/hqdefault.jpg)](https://youtu.be/NyIodEm1H1E) | [![doc2Video intro video (English)](https://img.youtube.com/vi/BGUiKWZJm6M/hqdefault.jpg)](https://youtu.be/BGUiKWZJm6M) |
| [YouTube で見る](https://youtu.be/NyIodEm1H1E) | [Watch on YouTube](https://youtu.be/BGUiKWZJm6M) |

## Features

- **One input box**: paste text, or drop / open a PDF, TXT or Markdown file. Three reading modes: the AI writes the explanation,
  the script is read as it is, or the AI rewrites your script.
- **Review screen before rendering**: edit narration and subtitles per scene (subtitles first; the announcement text can follow
  them), slide cards, pauses; insert images and videos; duplicate, reorder and delete scenes; search and replace; choose BGM.
  Audio is regenerated only for sentences that changed.
- **Cover** (with your own illustration), **table of contents**, **ending**, **BGM** with automatic loudness and fade-out (a default track, `Fukuei_BGM01`, is bundled — no registration needed).
- **Choose where the AI runs**, separately for script writing and speech synthesis:
  Google Cloud (Vertex AI), Google AI Studio, or **on your PC** (a GGUF model such as Gemma 4 through llama-cpp-python, and
  [VOICEVOX Nemo Engine](https://github.com/VOICEVOX/voicevox_nemo_engine)).
- **Windows desktop app**: own window (WebView2), tray icon, setup wizard that checks the prerequisites, dark mode, settings
  backup / restore, history of created videos, cancel for running jobs.

## Install (Windows 10 / 11, 64-bit)

1. Download [doc2Video-Setup-1.0.0-beta.3.exe](https://github.com/fukueilab/doc2Video/releases/download/v1.0.0-beta.3/doc2Video-Setup-1.0.0-beta.3.exe) (click to download) and [SHA256SUMS.txt](https://github.com/fukueilab/doc2Video/releases/download/v1.0.0-beta.3/SHA256SUMS.txt)
   (see all files on the [Releases page](https://github.com/fukueilab/doc2Video/releases)). Check the installer:
   ```powershell
   Get-FileHash .\doc2Video-Setup-<version>.exe -Algorithm SHA256
   ```
   The value must match the one in `SHA256SUMS.txt`.
2. Run the installer (no administrator rights needed; it installs per user). Python is not required.
3. The first start opens a **setup wizard** that checks what you need and tells you where to get anything missing.
   It does not download or install other software for you (except the GGUF model when you press its download button).

**Install these first (the installer does not include them):**
- **FFmpeg** — for example `winget install Gyan.FFmpeg`. The wizard can also be pointed at the `bin` folder.
- **A Japanese font** — Windows' Yu Gothic / Meiryo or Noto Sans JP are found automatically.
- For on-PC script writing: a **GGUF model** (the wizard can download Gemma 4 E4B, about 4.2 GB, or E2B, about 2.6 GB, from Hugging Face).
- For on-PC speech: **VOICEVOX Nemo Engine** (Japanese only; unzip the Windows build; the app finds `run.exe` in the usual places). If you
  publish videos with VOICEVOX voices, [credit notation](https://voicevox.hiroshiba.jp/term/) is required.
- For Google: a Google Cloud project with `gcloud auth application-default login` (Vertex AI) or an API key (Google AI Studio).

### Warnings from Windows (the installer is not code-signed yet)

The installer has no code-signing certificate yet, so Windows or your antivirus software may warn about it. This does not
mean it contains a virus; code signing is the real fix and is not done yet.
- **SmartScreen** ("Windows protected your PC"): click **More info → Run anyway**.
- **Smart App Control**: blocks unsigned installers even for administrators. You have to turn it off (on most Windows 11 PCs it cannot
  be turned on again): Settings → Privacy & security → Windows Security → App & browser control → Smart App Control.
- **Edge "isn't commonly downloaded"**: a reputation check, not a virus verdict. Choose **… → Keep**.
- If your antivirus flags it, please do not add an exclusion; tell us in an [issue](https://github.com/fukueilab/doc2Video/issues).

## Privacy

Your documents and videos stay on your PC. With **Vertex AI or Google AI Studio**, the text of your document (script writing)
and the narration text (speech synthesis) are sent to Google; with the on-PC options nothing is sent. The free tier of Google AI
Studio may use inputs to improve Google's products, so use a paid key or Vertex AI for confidential documents. The app goes online
only for Google AI calls and for downloading the GGUF model from Hugging Face when you ask it to. API keys stay in the local
`settings.json` (`%LOCALAPPDATA%\doc2Video`) and are not included in the settings backup.

## Run from source

```powershell
git clone https://github.com/fukueilab/doc2Video.git
cd doc2Video
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -e .[dev]
copy .env.example .env     # set GOOGLE_CLOUD_PROJECT etc. if you use Google
.venv\Scripts\python -m uvicorn doc2video.app:app --port 8000
```

Open http://localhost:8000. For on-PC script writing add `.[local]` (see `pyproject.toml`; a prebuilt CPU wheel index is documented in
[README.ja.md](README.ja.md)). Tests: `.venv\Scripts\python -m pytest`; lint: `.venv\Scripts\ruff check .`.
Build the installer (Inno Setup 6, Visual Studio Build Tools with C++): `powershell -ExecutionPolicy Bypass -File packaging\build.ps1`.
See [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/RELEASING.md](docs/RELEASING.md).

## Limits

Text and scripts up to 20,000 characters; PDFs up to 50 MB / 50 pages (no password-protected PDFs); inserted images up to 30 MB and
videos up to 500 MB / 10 minutes; one generation at a time.

## Acknowledgements and AI use

doc2Video builds on [FFmpeg](https://ffmpeg.org/), [PyMuPDF](https://pymupdf.readthedocs.io/), [FastAPI](https://fastapi.tiangolo.com/),
[llama.cpp](https://github.com/ggml-org/llama.cpp) / [llama-cpp-python](https://github.com/abetlen/llama-cpp-python),
[VOICEVOX](https://voicevox.hiroshiba.jp/), [pywebview](https://pywebview.flowrl.com/) and more
([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). This app was developed with the help of AI (Claude).

## License

The code is licensed under the [MIT License](LICENSE). **The Fukuei Lab logo and name are not covered by it** and may not be used
without permission. The bundled default BGM `assets/bgm/Fukuei_BGM01.mp3` is released by Fukuei Lab under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) (public domain dedication). **PyMuPDF, which the installer bundles for reading PDFs, is AGPL-3.0** — see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

<p align="center">
  <a href="https://www.8asue.com/fukuei/"><img src="assets/fukuei-logo-256.png" alt="福栄ラボ(Fukuei Lab)" width="96"></a><br>
  <a href="https://www.8asue.com/fukuei/">福栄ラボ(Fukuei Lab)</a>
</p>
