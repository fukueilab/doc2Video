"""実際の Google API・ローカル Gemma・VOICEVOX Nemo を使うテスト。既定では実行しない（`pytest -m live`）。"""

import os
from pathlib import Path

import pytest

from doc2video.config import load_settings

pytestmark = pytest.mark.live

# ローカルの Gemma（GGUF）の場所は環境変数 DOC2VIDEO_LIVE_GEMMA で渡す（未設定ならそのテストは飛ばす）
GEMMA_PATH = Path(os.environ.get("DOC2VIDEO_LIVE_GEMMA", ""))


def _google_app():
    from doc2video.config import ai_defaults
    from doc2video.settings_store import AppSettings

    settings = load_settings()
    return settings, AppSettings(**ai_defaults(settings))


def test_live_script_generation():
    from doc2video.ai.client import get_client
    from doc2video.ai.providers import GoogleScriptProvider
    from doc2video.ai.script import generate_scenes

    settings, app = _google_app()
    provider = GoogleScriptProvider(
        get_client(settings.ai_backend, app), settings.text_model, backend=settings.ai_backend
    )
    scenes = generate_scenes(
        provider,
        kind="text",
        text="社内の新しい経費精算システムは来月から使えます。申請はスマホから行えます。",
        target_minutes=1,
    )
    assert scenes and all(s.narration for s in scenes)


def test_live_tts_one_sentence():
    from doc2video.ai.client import get_client
    from doc2video.ai.tts import synthesize_sentence, wav_duration

    settings, app = _google_app()
    wav = synthesize_sentence(
        get_client(settings.ai_backend, app), settings.tts_model, "これはテストです。", "Kore", "normal"
    )
    assert wav[:4] == b"RIFF"
    assert wav_duration(wav) > 0.3


def test_live_local_gemma_generation():
    if not GEMMA_PATH.is_file():
        pytest.skip("ローカルの Gemma がありません（環境変数 DOC2VIDEO_LIVE_GEMMA に .gguf のパスを入れる）")
    from doc2video.ai.local_llm import LocalLLM
    from doc2video.ai.providers import LocalScriptProvider
    from doc2video.ai.script import generate_scenes

    llm = LocalLLM(GEMMA_PATH)
    try:
        scenes = generate_scenes(
            LocalScriptProvider(llm),
            kind="text",
            text="社内の新しい経費精算システムは来月から使えます。申請はスマホから行えます。",
            target_minutes=1,
        )
    finally:
        llm.close()
    assert scenes and all(s.narration for s in scenes)


def test_live_voicevox_one_sentence():
    from doc2video.ai import voicevox
    from doc2video.ai.tts import wav_duration

    exe = voicevox.default_exe()
    if not exe:
        pytest.skip("VOICEVOX Nemo Engine の run.exe がありません")
    engine = voicevox.VoicevoxEngine(voicevox.DEFAULT_URL, exe)
    try:
        styles = engine.list_styles()
        assert styles
        wav = engine.synthesize("これはテストです。", styles[0]["id"], "normal")
    finally:
        engine.stop()
    assert wav[:4] == b"RIFF"
    assert wav_duration(wav) > 0.3
