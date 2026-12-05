# Security Policy

## Supported versions

Security fixes are provided for the latest release only. doc2Video is currently a pre-release (`1.0.0-beta.x`).

## Reporting a vulnerability

Please **do not** open a public issue for security problems.
Report them privately through GitHub's
[private vulnerability reporting](https://github.com/fukueilab/doc2Video/security/advisories/new).

We aim to acknowledge reports within 7 days. Please include the version, steps to reproduce and the impact.

## Scope notes

- doc2Video runs a local web server bound to `127.0.0.1` only (port 8000, or the next free port up to 8010 if that one is taken)
  that is used by its own window. The endpoint that brings the window to the front accepts JSON requests from `127.0.0.1` only.
- Your documents and generated videos stay on your PC. Depending on the AI connection you choose in Settings → AI, the
  text of your document (script writing) and the narration text (speech synthesis) is sent to **Google Cloud (Vertex AI) or
  Google AI Studio**; if you choose the on-PC options (GGUF model, VOICEVOX Nemo Engine) nothing is sent anywhere. The app
  also goes online to download the GGUF model from Hugging Face when you ask it to. API keys are stored in the local
  `settings.json` and are not included in the settings backup ZIP, and the code is written not to put them in logs.
- The Fukuei Lab logo and name in the window are ordinary links to https://www.8asue.com/fukuei/ that open in your default browser.
- The installer is not code-signed yet (see the [README](README.md)); compare its SHA-256 with `SHA256SUMS.txt` on the release.
- FFmpeg, VOICEVOX Nemo Engine, GGUF models and other [third-party software](THIRD_PARTY_NOTICES.md) belong to their own
  projects; please report issues in them to those projects.
