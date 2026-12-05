"""この PC の中で動かす台本作成（llama-cpp-python で GGUF 形式 AI モデルを読み込む）。"""

from __future__ import annotations

import importlib.util
import json
import logging
import re
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from doc2video import cancel, paths
from doc2video.errors import AIError

logger = logging.getLogger(__name__)

# 主に使うモデルと、PC の性能が低いときの軽いモデル（doc2video/model_download.py のダウンロード候補と同じ名前）
DEFAULT_MODEL_FILE = "gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf"
LIGHT_MODEL_FILE = "gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf"
# 扱える量（n_ctx）と出力の上限。60 分の原稿（約 18,000 字・1 字約 1 トークン＋JSON）を一度に書ける大きさにする。
# script.py の LOCAL_DEFAULT_* はここの値を使う（2026-11-22 に 16,384 / 6,144 から増やした）
DEFAULT_N_CTX = 32768
DEFAULT_MAX_TOKENS = 20480
# 資料が長くて出力に回せる量がこれより少ないときは、書き始めずにエラーにする
MIN_OUTPUT_TOKENS = 1024
# 数えた入力（メッセージの本文）に入らない、チャットの書式（BOS・発言の区切り）の分として空けておく量
CHAT_TEMPLATE_MARGIN_TOKENS = 64
# メモリの見込み: モデルのファイルの大きさ × 1.2 ＋ コンテキスト（1 トークンあたりの見込み × n_ctx）
MODEL_MEMORY_FACTOR = 1.2
CONTEXT_BYTES_PER_TOKEN = 32 * 1024
GIB = 1024**3
TEMPERATURE = 0.7
# 出力の形の制限（response_format）を使わないときに、プロンプトの最後に付ける指示
JSON_INSTRUCTION = "次の JSON schema に従う JSON だけを出力してください。説明文や ``` は付けないでください。"
_FENCE_RE = re.compile(r"^```[A-Za-z]*\s*(.*?)\s*```$", re.DOTALL)

INSTALL_COMMAND = (
    ".venv/Scripts/python -m pip install -e .[local] --extra-index-url "
    "https://abetlen.github.io/llama-cpp-python/whl/cpu"
)
INSTALL_HELP_FROZEN = (
    "この版には、この PC の中で台本を作る AI エンジン（llama-cpp-python）が含まれていません。"
    "doc2Video を入れ直すか、設定の「AI」タブで台本の接続先を Google の接続先に切り替えてください。"
)
INSTALL_HELP_DEV = (
    "ローカルの台本作成には llama-cpp-python（0.3.25 以降・GGUF 形式 AI モデル対応版）が必要です。"
    f"`{INSTALL_COMMAND}` を実行してからサーバーを再起動してください。"
)


def install_help() -> str:
    """llama-cpp-python が無いときの案内。インストール版と開発時で出し分ける。"""
    return INSTALL_HELP_FROZEN if paths.is_frozen() else INSTALL_HELP_DEV


def llama_cpp_available() -> bool:
    """llama-cpp-python を入れてあるか。重い読み込みを避けるため import せずに調べる。"""
    try:
        return importlib.util.find_spec("llama_cpp") is not None
    except (ImportError, ValueError):
        return False


def list_gguf(dirs: list[str | Path]) -> list[dict[str, Any]]:
    """登録したフォルダー以下の GGUF を再帰的に探す（画像入力用の mmproj は除く）。"""
    found: dict[str, dict[str, Any]] = {}
    for d in dirs:
        root = Path(d)
        if not root.is_dir():
            continue
        for path in root.rglob("*.gguf"):
            if "mmproj" in path.name.lower() or not path.is_file():
                continue
            key = str(path.resolve())
            if key in found:
                continue
            try:
                size = path.stat().st_size
            except OSError:
                continue
            found[key] = {"path": key, "name": path.name, "size": size, "dir": str(d)}
    return sorted(found.values(), key=lambda m: (m["name"].lower(), m["path"]))


# ---- GGUF のヘッダー（モデルが扱える量 context_length を読む）----
_GGUF_SCALAR = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_GGUF_STRING, _GGUF_ARRAY = 8, 9
_GGUF_MAX_STRING = 1 << 20  # 1 つの文字列の長さの上限（壊れたファイルで大きな値を読まないため）


class _GGUFReader:
    def __init__(self, f: Any) -> None:
        self.f = f

    def read(self, n: int) -> bytes:
        data = self.f.read(n)
        if len(data) != n:
            raise EOFError
        return data

    def unpack(self, fmt: str) -> Any:
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        n = self.unpack("<Q")
        if n > _GGUF_MAX_STRING:
            raise ValueError("文字列が長すぎます")
        return self.read(n).decode("utf-8", errors="replace")

    def value(self, vtype: int) -> Any:
        if vtype == _GGUF_STRING:
            return self.string()
        if vtype == _GGUF_ARRAY:
            item_type = self.unpack("<I")
            count = self.unpack("<Q")
            if item_type in _GGUF_SCALAR:  # 数値の配列は読み飛ばす
                self.f.seek(struct.calcsize(_GGUF_SCALAR[item_type]) * count, 1)
            else:
                for _ in range(count):
                    self.value(item_type)
            return None
        fmt = _GGUF_SCALAR.get(vtype)
        if fmt is None:
            raise ValueError(f"知らない値の型です: {vtype}")
        return self.unpack(fmt)


def read_context_length(path: str | Path) -> int | None:
    """GGUF のヘッダーから、モデルが扱える量（<architecture>.context_length）を読む。読めなければ None。"""
    try:
        with open(path, "rb") as f:
            r = _GGUFReader(f)
            if r.read(4) != b"GGUF":
                return None
            version = r.unpack("<I")
            if version < 2:
                return None
            r.unpack("<Q")  # テンソルの数
            kv_count = r.unpack("<Q")
            arch: str | None = None
            lengths: dict[str, int] = {}
            for _ in range(kv_count):
                key = r.string()
                value = r.value(r.unpack("<I"))
                if key == "general.architecture" and isinstance(value, str):
                    arch = value
                elif key.endswith(".context_length") and isinstance(value, int) and value > 0:
                    lengths[key] = value
                if arch is not None and f"{arch}.context_length" in lengths:
                    return lengths[f"{arch}.context_length"]
    except (OSError, EOFError, ValueError, struct.error) as exc:
        logger.debug("GGUF の context_length を読めませんでした（%s）: %s", path, exc)
        return None
    return None


def effective_n_ctx(path: str | Path, n_ctx: int = DEFAULT_N_CTX) -> int:
    """実際に使う扱える量。モデルの context_length が n_ctx より小さければ、それに合わせる。"""
    limit = read_context_length(path)
    return min(n_ctx, limit) if limit else n_ctx


def required_memory_bytes(model_size: int, n_ctx: int = DEFAULT_N_CTX) -> int:
    """モデルを動かすのに必要なメモリの目安（バイト）。"""
    return int(model_size * MODEL_MEMORY_FACTOR) + n_ctx * CONTEXT_BYTES_PER_TOKEN


def memory_warning(model_size: int, available: int | None, n_ctx: int = DEFAULT_N_CTX) -> str | None:
    """空きメモリが必要の目安より少なければ注意の文言。空きが分からない・足りていれば None（読み込みは止めない）。"""
    if available is None:
        return None
    required = required_memory_bytes(model_size, n_ctx)
    if required <= available:
        return None
    return f"このPCでは重い可能性があります（必要の目安 約 {required / GIB:.1f} GB / 空き {available / GIB:.1f} GB）"


def resolve_model(dirs: list[str | Path], chosen: str) -> Path | None:
    """使うモデルを決める。選んだもの → 既定のモデル名（E4B）→ 軽いモデル（E2B）→ 一覧の先頭 の順。見つからなければ None。"""
    models = list_gguf(dirs)
    if chosen:
        try:
            want = str(Path(chosen).resolve())
        except OSError:
            want = chosen
        for m in models:
            if m["path"] == want:
                return Path(m["path"])
    for preferred in (DEFAULT_MODEL_FILE, LIGHT_MODEL_FILE):
        for m in models:
            if m["name"] == preferred:
                return Path(m["path"])
    return Path(models[0]["path"]) if models else None


def _import_llama() -> type:
    """llama_cpp.Llama を読み込む（テストでは差し替える）。"""
    try:
        from llama_cpp import Llama
    except ImportError as exc:
        raise AIError(install_help()) from exc
    return Llama


@dataclass(frozen=True)
class CallStats:
    """1回の呼び出しのトークン数と秒数（トークン数は応答に usage がなければ None）。"""

    prompt_tokens: int | None
    completion_tokens: int | None
    seconds: float

    @property
    def tokens_per_second(self) -> float | None:
        if self.completion_tokens is None or self.seconds <= 0:
            return None
        return self.completion_tokens / self.seconds


def _call_stats(
    usage: Any, seconds: float, prompt_tokens: int | None = None, completion_tokens: int | None = None
) -> CallStats:
    """usage があればその値、なければ数えた値（prompt_tokens / completion_tokens）を使う。"""
    if not isinstance(usage, dict):
        return CallStats(prompt_tokens, completion_tokens, seconds)

    def _int(key: str) -> int | None:
        value = usage.get(key)
        return value if isinstance(value, int) else None

    return CallStats(_int("prompt_tokens"), _int("completion_tokens"), seconds)


# モデルが出力に混ぜることがある、思考の出力とチャットの制御用のトークン。
# 思考の出力は、チャットテンプレートによって <|channel>…<channel|>（Gemma の新しい版など）か <think>…</think>。
# 思考は答えの前に出るので、出力の先頭にあるものだけを取り除く（原稿の中の「<think>」という文字は残す）
_LEADING_THINKING_RE = re.compile(r"^\s*(?:<\|channel>.*?<channel\|>|<think>.*?</think>)", re.DOTALL)
_CONTROL_TOKEN_RE = re.compile(
    # ターンの始まり（役割名ごと）: <|turn>model / <start_of_turn>model / <|im_start|>assistant
    r"(?:<\|turn>|<start_of_turn>|<\|im_start\|>)(?:model|user|system|developer|assistant)?\n?"
    r"|<\|[a-z_]{1,32}\|?>"  # <|think|> <|channel> <|im_end|> <|endoftext|> <|eot_id|> など（ふつうの文には現れない）
    r"|<[a-z_]{1,32}\|>"  # <turn|> <channel|> など
    r"|<(?:start_of_turn|end_of_turn|eos|bos)>"  # Gemma 2・3 の制御用のトークン
)
# 出力の最後にだけ付く終わりの印（Llama 系の </s> など。原稿の中の「<s>タグ」のような文字は消さない）
_TRAILING_END_RE = re.compile(r"(?:</s>|<pad>)+\s*$")


def strip_control_tokens(text: str) -> str:
    """ローカルの AI の出力から、思考の出力と制御用のトークンを取り除く。ふつうの「<」「>」（例: A<B）は残す。"""
    while True:
        stripped = _LEADING_THINKING_RE.sub("", text, count=1)
        if stripped == text:
            break
        text = stripped
    text = _CONTROL_TOKEN_RE.sub("", text)
    return _TRAILING_END_RE.sub("", text).strip()


def _read_stream(chunks: Any) -> tuple[str | None, Any]:
    """ストリーミングの応答を読み、(本文, usage) を返す。中止を頼まれたらそこで読むのをやめる。

    llama-cpp-python の create_chat_completion は stopping_criteria を受け付けないため、
    stream=True で 1 トークンずつ受け取り、途中で打ち切ることで生成を止める。
    本文の断片が 1 つも来なければ本文は None。
    """
    parts: list[str] = []
    got_choice = False
    usage: Any = None
    try:
        for chunk in chunks:
            if cancel.requested():
                break  # 生成器を閉じると、モデルはそれ以上トークンを作らない
            if not isinstance(chunk, dict):
                continue
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                got_choice = True
                delta = choice.get("delta") if isinstance(choice, dict) else None
                text = delta.get("content") if isinstance(delta, dict) else None
                if isinstance(text, str):
                    parts.append(text)
    finally:
        close = getattr(chunks, "close", None)
        if callable(close):
            close()
    return ("".join(parts) if got_choice else None), usage


def extract_json(text: str) -> str:
    """モデルの応答から JSON の部分を取り出す。読めなければ元の文字列をそのまま返す（判断は呼び出し側）。

    制限なしで書かせると、``` で囲んだり前後に説明文を付けたりすることがあるため。
    """
    if not isinstance(text, str):
        return text
    stripped = text.strip()
    fenced = _FENCE_RE.match(stripped)
    if fenced:
        stripped = fenced.group(1).strip()
    try:
        json.loads(stripped)
        return stripped
    except json.JSONDecodeError:
        pass
    # 先に出てくるほうの括弧から試し、だめならもう一方も試す（前置きの説明文に「[回答]」などがある場合）
    starts = sorted((i, c) for i, c in ((stripped.find("["), "]"), (stripped.find("{"), "}")) if i >= 0)
    for start, close in starts:
        end = stripped.rfind(close)
        if end <= start:
            continue
        candidate = stripped[start : end + 1]
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            continue
    return text


def _fmt_count(value: int | None) -> str:
    return f"{value:,}" if value is not None else "不明"


class LocalLLM:
    """GGUF のモデル。初回の生成で読み込み、close するまで使い回す。"""

    def __init__(
        self,
        model_path: Path,
        n_ctx: int = DEFAULT_N_CTX,
        n_gpu_layers: int = -1,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = TEMPERATURE,
    ) -> None:
        self.model_path = Path(model_path)
        self.temperature = temperature  # 設定画面の「この PC の中の AI の温度」
        # モデルが扱える量（GGUF の context_length）が小さければ、それに合わせる
        self.n_ctx = effective_n_ctx(self.model_path, n_ctx)
        self.n_gpu_layers = n_gpu_layers
        self.max_tokens = max_tokens
        self._model: Any = None
        self._lock = threading.Lock()
        self.load_seconds: float | None = None  # モデルの読み込みにかかった秒数（読み込み前は None）
        self.last_stats: CallStats | None = None  # 直前の呼び出しのトークン数と秒数

    @property
    def name(self) -> str:
        return self.model_path.name

    def load(self) -> None:
        """モデルを読み込んでおく（セットアップウィザードの読み込みテスト用）。失敗は AIError。"""
        with self._lock:
            self._load()

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        if not self.model_path.is_file():
            raise AIError(
                f"ローカルのモデルファイルが見つかりません: {self.model_path}。"
                "AI 設定でモデルを選び直してください。"
            )
        llama = _import_llama()
        logger.info("ローカルのモデルを読み込んでいます: %s", self.model_path)
        started = time.perf_counter()
        try:
            self._model = llama(
                model_path=str(self.model_path),
                n_ctx=self.n_ctx,
                n_gpu_layers=self.n_gpu_layers,
                verbose=False,
            )
        except Exception as exc:  # noqa: BLE001 - 対応していない GGUF は ValueError などになる
            raise AIError(
                f"ローカルのモデルを読み込めませんでした（{self.model_path.name}）。"
                "llama-cpp-python が古く、この GGUF 形式 AI モデルに対応していない可能性があります。"
                f"{'' if paths.is_frozen() else INSTALL_HELP_DEV}（詳細: {str(exc)[:200]}）"
            ) from exc
        self.load_seconds = time.perf_counter() - started
        logger.info(
            "ローカルのモデルを読み込みました（%.1f 秒）: %s", self.load_seconds, self.model_path.name
        )
        return self._model

    def _tokens(self, model: Any, text: str) -> int | None:
        tokenize = getattr(model, "tokenize", None)
        if tokenize is None:
            return None
        return len(tokenize(text.encode("utf-8"), add_bos=False))

    def count_tokens(self, text: str) -> int:
        """文字列のトークン数（モデルを読み込んで数える。数えられないモデルは字数で見込む）。"""
        with self._lock:
            tokens = self._tokens(self._load(), text)
        return tokens if tokens is not None else len(text)

    def _output_limit(self, model: Any, messages: list[dict[str, str]]) -> int:
        """この呼び出しの出力の上限。扱える量から入力を引いた残りが max_tokens より少なければ減らす。"""
        tokens = self._tokens(model, "\n".join(m["content"] for m in messages))
        if tokens is None:
            return self.max_tokens
        available = self.n_ctx - tokens - CHAT_TEMPLATE_MARGIN_TOKENS
        if available < min(MIN_OUTPUT_TOKENS, self.max_tokens):
            raise AIError(
                f"入力が長すぎてローカルのモデルで扱えません（約 {tokens:,} トークン・上限 {self.n_ctx:,}）。"
                "目標の尺を短くするか、入力を減らしてください。"
            )
        if available < self.max_tokens:
            logger.info(
                "資料が長いため、出力の上限を %s から %s トークンに減らします（入力 %s トークン）",
                f"{self.max_tokens:,}",
                f"{available:,}",
                f"{tokens:,}",
            )
        return min(self.max_tokens, available)

    def generate_json(
        self, prompt: str, schema: dict[str, Any], system: str | None = None, *, strict: bool = False
    ) -> str:
        """JSON の文字列を作る。

        strict=False（既定）は出力の形の制限（response_format）を使わず、schema をプロンプトで指示する。
        llama-cpp-python の文法による制限は出力が数倍遅くなるため。strict=True は制限ありで書かせる
        （制限なしで読めなかったときの最後の保険）。
        """
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        if strict:
            messages.append({"role": "user", "content": prompt})
        else:
            schema_text = json.dumps(schema, ensure_ascii=False)
            messages.append({"role": "user", "content": f"{prompt}\n\n{JSON_INSTRUCTION}\n{schema_text}"})
        options: dict[str, Any] = {}
        if strict:
            options["response_format"] = {"type": "json_object", "schema": schema}
        with self._lock:
            model = self._load()
            max_tokens = self._output_limit(model, messages)
            started = time.perf_counter()
            # 中止を頼まれたら生成の途中（次のトークン）で止められるよう、ストリーミングで受け取る
            chunks = model.create_chat_completion(
                messages=messages,
                temperature=self.temperature,
                max_tokens=max_tokens,
                stream=True,
                **options,
            )
            content, usage = _read_stream(chunks)
            seconds = time.perf_counter() - started
            cancel.check()  # 途中で止めた出力は使わない
            if usage is None:
                # ストリーミングの応答には usage が付かないため、トークン数は数えて求める
                prompt_tokens = self._tokens(model, "\n".join(m["content"] for m in messages))
                completion_tokens = self._tokens(model, content) if content else None
            else:
                prompt_tokens = completion_tokens = None
            stats = _call_stats(usage, seconds, prompt_tokens, completion_tokens)
            self.last_stats = stats
        logger.info(
            "ローカルのモデルの呼び出し（%s）: 入力 %s トークン・出力 %s トークン・%.1f 秒（出力 %s トークン/秒）: %s",
            "制限あり" if strict else "制限なし",
            _fmt_count(stats.prompt_tokens),
            _fmt_count(stats.completion_tokens),
            stats.seconds,
            f"{stats.tokens_per_second:.1f}" if stats.tokens_per_second is not None else "不明",
            self.model_path.name,
        )
        if content is None:
            raise AIError("ローカルのモデルから応答が返ってきませんでした。")
        cleaned = strip_control_tokens(content)
        if cleaned != content:
            logger.info(
                "ローカルのモデルの出力から、思考の出力・制御用のトークンを取り除きました（%d 字 → %d 字）",
                len(content),
                len(cleaned),
            )
        return cleaned

    def close(self) -> None:
        with self._lock:
            if self._model is not None:
                try:
                    self._model.close()
                except Exception:  # noqa: BLE001 - 解放の失敗は無視してよい
                    pass
                self._model = None
