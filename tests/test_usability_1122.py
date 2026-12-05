"""使い勝手の改善 第3弾のテスト。

ローカル（GGUF）の長さの上限・扱える量・メモリの見積もりと、画面（index.html）の動画・音声の停止と
「新しく作る」の確認。AI 呼び出し（llama_cpp）と空きメモリはすべて差し替える。
"""

from __future__ import annotations

import inspect
import re
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import FakeProviders, FakeScriptProvider, FakeTTSProvider
from fastapi.testclient import TestClient

from doc2video import winapi
from doc2video.ai import local_llm, script
from doc2video.ai.local_llm import (
    CHAT_TEMPLATE_MARGIN_TOKENS,
    CONTEXT_BYTES_PER_TOKEN,
    DEFAULT_MAX_TOKENS,
    DEFAULT_N_CTX,
    MIN_OUTPUT_TOKENS,
    LocalLLM,
    effective_n_ctx,
    read_context_length,
    required_memory_bytes,
)
from doc2video.ai.script import (
    LOCAL_PROMPT_OVERHEAD_TOKENS,
    auto_max_minutes,
    generate_scenes,
    provider_auto_max_minutes,
)
from doc2video.app import create_app
from doc2video.config import Settings
from doc2video.errors import AIError

INDEX_HTML = Path(__file__).resolve().parents[1] / "doc2video" / "static" / "index.html"


# ---- GGUF のヘッダーを組み立てる ----
def _gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _kv(key: str, vtype: int, value: object) -> bytes:
    out = _gguf_str(key) + struct.pack("<I", vtype)
    if vtype == 8:
        out += _gguf_str(str(value))
    elif vtype == 4:
        out += struct.pack("<I", value)
    elif vtype == 10:
        out += struct.pack("<Q", value)
    elif vtype == 6:
        out += struct.pack("<f", value)
    elif vtype == 9:  # 文字列の配列
        items = list(value)  # type: ignore[call-overload]
        out += struct.pack("<IQ", 8, len(items)) + b"".join(_gguf_str(i) for i in items)
    else:
        raise ValueError(vtype)
    return out


def write_gguf(path: Path, kvs: list[bytes], *, truncate: int | None = None) -> Path:
    data = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs) + b"\0" * 64
    if truncate is not None:
        data = data[:truncate]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def gemma_gguf(path: Path, context_length: int = 8192, *, with_tokens: bool = True) -> Path:
    kvs = [
        _kv("general.architecture", 8, "gemma3"),
        _kv("general.name", 8, "テスト"),
        _kv("gemma3.rope.freq_base", 6, 10000.0),
    ]
    if with_tokens:
        kvs.append(_kv("tokenizer.ggml.tokens", 9, [f"tok{i}" for i in range(500)]))
    kvs.append(_kv("gemma3.context_length", 4, context_length))
    return write_gguf(path, kvs)


class FakeLlama:
    """llama_cpp.Llama の代わり（tokenize は 1 バイト = 1 トークン）。"""

    instances: list[FakeLlama] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.chat_calls: list[dict] = []
        FakeLlama.instances.append(self)

    def tokenize(self, text: bytes, add_bos: bool = True, special: bool = False) -> list[int]:
        return list(range(len(text)))

    def create_chat_completion(self, **kwargs):
        self.chat_calls.append(kwargs)
        assert kwargs.get("stream") is True
        return iter([{"choices": [{"delta": {"content": '{"a": 1}'}}]}])

    def close(self) -> None:
        pass


@pytest.fixture
def fake_llama(monkeypatch):
    FakeLlama.instances = []
    monkeypatch.setattr(local_llm, "_import_llama", lambda: FakeLlama)
    return FakeLlama


# ---- 1. 値 ----
class TestConstants:
    def test_values(self):
        assert DEFAULT_N_CTX == 32768
        assert DEFAULT_MAX_TOKENS == 20480
        assert script.LOCAL_TOKENS_PER_CHAR == 1.0

    def test_same_values_in_both_files(self):
        assert script.LOCAL_DEFAULT_MAX_TOKENS == local_llm.DEFAULT_MAX_TOKENS
        assert script.LOCAL_DEFAULT_N_CTX == local_llm.DEFAULT_N_CTX
        params = inspect.signature(LocalLLM.__init__).parameters
        assert params["n_ctx"].default == DEFAULT_N_CTX
        assert params["max_tokens"].default == DEFAULT_MAX_TOKENS


# ---- 2. おまかせの上限 ----
class TestAutoMaxMinutes:
    def test_local_default_is_60(self):
        assert auto_max_minutes("local") == 60

    def test_google_is_60(self):
        assert auto_max_minutes("vertex") == 60
        assert auto_max_minutes("aistudio", input_tokens=10**6) == 60

    def test_long_input_lowers_limit(self):
        want = (32768 - 20000 - LOCAL_PROMPT_OVERHEAD_TOKENS) // 300
        assert LOCAL_PROMPT_OVERHEAD_TOKENS == 1500
        assert auto_max_minutes("local", input_tokens=20000) == want == 37

    def test_tiny_is_one(self):
        assert auto_max_minutes("local", max_tokens=10, n_ctx=20) == 1
        assert auto_max_minutes("local", input_tokens=10**6) == 1

    def test_small_context(self):
        assert auto_max_minutes("local", n_ctx=8192) == (8192 - LOCAL_PROMPT_OVERHEAD_TOKENS) // 300 == 22


# ---- 3. 接続先から上限を出す ----
class TestProviderAutoMax:
    def test_uses_count_tokens(self):
        p = FakeScriptProvider(backend="local")
        seen = []
        p.llm = SimpleNamespace(
            max_tokens=DEFAULT_MAX_TOKENS,
            n_ctx=DEFAULT_N_CTX,
            count_tokens=lambda text: seen.append(text) or 20000,
        )
        assert provider_auto_max_minutes(p, source="本文") == 37
        assert seen == ["本文"]

    def test_falls_back_to_chars(self):
        p = FakeScriptProvider(backend="local")
        p.llm = SimpleNamespace(max_tokens=DEFAULT_MAX_TOKENS, n_ctx=DEFAULT_N_CTX)
        assert provider_auto_max_minutes(p, source="あ" * 20000) == 37

    def test_no_llm(self):
        assert provider_auto_max_minutes(FakeScriptProvider(backend="local")) == 60
        assert provider_auto_max_minutes(FakeScriptProvider(backend="local"), source="あ" * 20000) == 37

    def test_google_ignores_source(self):
        assert provider_auto_max_minutes(FakeScriptProvider(backend="vertex"), source="あ" * 10**6) == 60


# ---- 4. プロンプトの「最大 N 分」 ----
class TestPrompt:
    def _run(self, text: str) -> str:
        p = FakeScriptProvider(
            lambda prompt, n: [{"title": "a", "bullets": [], "narration": "原稿。"}], backend="local"
        )
        generate_scenes(p, kind="text", text=text, target_minutes=None)
        return p.calls[0]["prompt"]

    def test_short_text_60(self):
        assert "最大 60 分" in self._run("短い本文です。")

    def test_long_text_lower(self):
        prompt = self._run("あ" * 20000)
        m = re.search(r"最大 (\d+) 分", prompt)
        assert m is not None
        assert int(m.group(1)) == 37


# ---- 5. GGUF の context_length ----
class TestReadContextLength:
    def test_reads(self, tmp_path):
        assert read_context_length(gemma_gguf(tmp_path / "m.gguf", 8192)) == 8192

    def test_reads_after_string_array(self, tmp_path):
        assert read_context_length(gemma_gguf(tmp_path / "m.gguf", 131072, with_tokens=True)) == 131072

    def test_uint64_value(self, tmp_path):
        path = write_gguf(
            tmp_path / "m.gguf",
            [_kv("general.architecture", 8, "llama"), _kv("llama.context_length", 10, 4096)],
        )
        assert read_context_length(path) == 4096

    def test_not_gguf(self, tmp_path):
        path = tmp_path / "m.gguf"
        path.write_bytes(b"NOTGGUF" + b"\0" * 64)
        assert read_context_length(path) is None

    def test_truncated(self, tmp_path):
        full = gemma_gguf(tmp_path / "full.gguf")
        cut = tmp_path / "cut.gguf"
        cut.write_bytes(full.read_bytes()[:60])
        assert read_context_length(cut) is None

    def test_missing_key(self, tmp_path):
        path = write_gguf(tmp_path / "m.gguf", [_kv("general.architecture", 8, "gemma3")])
        assert read_context_length(path) is None

    def test_missing_file(self, tmp_path):
        assert read_context_length(tmp_path / "none.gguf") is None


# ---- 6. 扱える量 ----
class TestEffectiveNCtx:
    def test_small_model(self, tmp_path):
        assert effective_n_ctx(gemma_gguf(tmp_path / "m.gguf", 8192)) == 8192

    def test_large_model(self, tmp_path):
        assert effective_n_ctx(gemma_gguf(tmp_path / "m.gguf", 131072)) == 32768

    def test_unreadable(self, tmp_path):
        path = tmp_path / "m.gguf"
        path.write_bytes(b"GGUF")
        assert effective_n_ctx(path) == 32768
        assert effective_n_ctx(path, 4096) == 4096


# ---- 7. LocalLLM ----
class TestLocalLLM:
    def test_n_ctx_follows_model(self, tmp_path, fake_llama):
        llm = LocalLLM(gemma_gguf(tmp_path / "m.gguf", 8192))
        assert llm.n_ctx == 8192
        llm.generate_json("p", {}, strict=True)
        assert fake_llama.instances[0].kwargs["n_ctx"] == 8192

    def test_short_input_uses_full_max_tokens(self, tmp_path, fake_llama):
        llm = LocalLLM(gemma_gguf(tmp_path / "m.gguf", 131072))
        llm.generate_json("p", {}, strict=True)
        assert fake_llama.instances[0].chat_calls[0]["max_tokens"] == DEFAULT_MAX_TOKENS

    def test_long_input_shrinks_max_tokens(self, tmp_path, fake_llama):
        llm = LocalLLM(gemma_gguf(tmp_path / "m.gguf", 131072))
        prompt = "a" * 20000  # FakeLlama は 1 バイト = 1 トークン
        llm.generate_json(prompt, {}, strict=True)
        call = fake_llama.instances[0].chat_calls[0]
        assert call["max_tokens"] == 32768 - 20000 - CHAT_TEMPLATE_MARGIN_TOKENS
        assert call["max_tokens"] < DEFAULT_MAX_TOKENS

    def test_too_long_is_error(self, tmp_path, fake_llama):
        llm = LocalLLM(gemma_gguf(tmp_path / "m.gguf", 131072))
        with pytest.raises(AIError, match="尺"):
            llm.generate_json(
                "a" * (32768 - CHAT_TEMPLATE_MARGIN_TOKENS - MIN_OUTPUT_TOKENS + 1), {}, strict=True
            )
        assert all(not i.chat_calls for i in fake_llama.instances)

    def test_count_tokens(self, tmp_path, fake_llama):
        llm = LocalLLM(gemma_gguf(tmp_path / "m.gguf", 131072))
        assert llm.count_tokens("abc") == 3
        assert llm.count_tokens("あ") == 3  # UTF-8 のバイト数


# ---- 8. メモリ ----
class TestMemory:
    def test_required_bytes_default(self):
        assert required_memory_bytes(0) == 32768 * CONTEXT_BYTES_PER_TOKEN

    def test_memory_check_uses_model_context(self, tmp_path, monkeypatch):
        settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data" / "projects")
        app = create_app(settings=settings, providers=FakeProviders(FakeScriptProvider(), FakeTTSProvider()))
        model = gemma_gguf(tmp_path / "m.gguf", 8192)
        size = model.stat().st_size
        monkeypatch.setattr(winapi, "available_memory_bytes", lambda kernel32=None: 64 * 1024**3)
        with TestClient(app) as client:
            body = client.get("/api/ai/memory-check", params={"path": str(model)}).json()
        assert body["required_bytes"] == int(size * 1.2) + 8192 * CONTEXT_BYTES_PER_TOKEN


# ---- 9. /api/health ----
class TestHealth:
    def _client(self, tmp_path):
        settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data" / "projects")
        app = create_app(settings=settings, providers=FakeProviders(FakeScriptProvider(), FakeTTSProvider()))
        return app

    def test_google(self, tmp_path):
        with TestClient(self._client(tmp_path)) as client:
            body = client.get("/api/health").json()
        assert body["local_budget"] is None
        assert body["auto_max_minutes"] == 60

    def test_local(self, tmp_path):
        app = self._client(tmp_path)
        model = gemma_gguf(tmp_path / "models" / "m.gguf", 8192)
        app.state.settings_store.update(
            {
                "script_backend": "local",
                "local_model_dirs": [str(model.parent)],
                "local_model_file": str(model),
            }
        )
        with TestClient(app) as client:
            body = client.get("/api/health").json()
        budget = body["local_budget"]
        assert budget == {
            "max_tokens": DEFAULT_MAX_TOKENS,
            "n_ctx": 8192,
            "tokens_per_char": 1.0,
            "overhead_tokens": LOCAL_PROMPT_OVERHEAD_TOKENS,
        }
        assert body["auto_max_minutes"] == 22


# ---- 10. 画面 ----
@pytest.fixture(scope="module")
def html():
    return INDEX_HTML.read_text(encoding="utf-8")


class TestIndexHtml:
    def _func(self, html: str, name: str) -> str:
        start = html.index(f"function {name}(")
        end = html.index("\n}\n", start)
        return html[start:end]

    def test_show_pauses_media(self, html):
        assert "pauseMediaIn(" in self._func(html, "show")

    def test_pause_media_in(self, html):
        body = self._func(html, "pauseMediaIn")
        assert '"video, audio"' in body
        assert ".pause()" in body

    def test_start_new_checks_input_view(self, html):
        body = self._func(html, "startNew")
        assert 'view-input").classList.contains("hidden")' in body
        assert "入力中の内容を消して、新しく作りますか？" in body

    def test_long_note(self, html):
        assert "長い原稿は数十分かかることがあります" in html
