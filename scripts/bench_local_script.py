"""ローカル（Gemma 4 の GGUF）で PDF から原稿を作り、工程ごとの所要時間を測る。

画面から原稿を作るときと同じ処理（generate_scenes → generate_cover）を動かし、最後に
工程ごとの回数・秒数・トークン数を表で出す。プロジェクトのデータは書き換えない。

使い方:
    .venv/Scripts/python scripts/bench_local_script.py <PDF> <モデルの GGUF> [--minutes 10] [--no-cover]
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from doc2video.ai.local_llm import LocalLLM
from doc2video.ai.providers import LocalScriptProvider
from doc2video.ai.script import generate_cover, generate_scenes, target_chars
from doc2video.ingest.pdf import inspect_pdf, page_texts

STEPS = ("下書き", "長さの調整", "表紙", "その他")


def step_of(schema: dict[str, Any]) -> str:
    """呼び出しの schema から、どの工程の呼び出しかを見分ける。"""
    props = schema.get("properties") or {}
    if schema.get("type") == "array" or "items" in schema:
        return "下書き"
    if set(props) == {"narration"}:
        return "長さの調整"
    if "intro" in props:
        return "表紙"
    return "その他"


class Recorder:
    """LocalLLM.generate_json を包んで、呼び出しごとの工程・秒数・トークン数を記録する。"""

    def __init__(self, llm: LocalLLM) -> None:
        self.llm = llm
        self.calls: list[tuple[str, float, int | None, int | None]] = []
        self.strict_calls = 0  # 出力の形を制限した（制限あり）呼び出しの回数
        self._inner = llm.generate_json
        llm.generate_json = self._wrapped  # type: ignore[method-assign]

    def _wrapped(
        self, prompt: str, schema: dict[str, Any], system: str | None = None, *, strict: bool = False
    ) -> str:
        step = step_of(schema)
        if strict:
            self.strict_calls += 1
        started = time.perf_counter()
        try:
            return self._inner(prompt, schema, system=system, strict=strict)
        finally:
            stats = self.llm.last_stats
            seconds = stats.seconds if stats is not None else time.perf_counter() - started
            prompt_tokens = stats.prompt_tokens if stats is not None else None
            completion_tokens = stats.completion_tokens if stats is not None else None
            self.calls.append((step, seconds, prompt_tokens, completion_tokens))
            self.llm.last_stats = None


def _sum(values: list[int | None]) -> str:
    known = [v for v in values if v is not None]
    return f"{sum(known):,}" if known else "不明"


def report(recorder: Recorder, total_seconds: float, chars: int, target: int) -> None:
    by_step: dict[str, list[tuple[str, float, int | None, int | None]]] = defaultdict(list)
    for call in recorder.calls:
        by_step[call[0]].append(call)
    print()
    print(f"モデル: {recorder.llm.name}")
    load = recorder.llm.load_seconds
    print(f"モデルの読み込み: {load:.1f} 秒" if load is not None else "モデルの読み込み: 不明")
    print(f"{'工程':<8}{'回数':>6}{'秒数':>10}{'入力トークン':>14}{'出力トークン':>14}{'出力/秒':>10}")
    for step in STEPS:
        calls = by_step.get(step)
        if not calls:
            continue
        seconds = sum(c[1] for c in calls)
        outs = [c[3] for c in calls]
        # 出力の速さは、出力トークン数が分かった呼び出しだけで計算する
        known = [(c[3], c[1]) for c in calls if c[3] is not None]
        known_seconds = sum(s for _, s in known)
        speed = f"{sum(t for t, _ in known) / known_seconds:.1f}" if known and known_seconds > 0 else "不明"
        print(
            f"{step:<8}{len(calls):>6}{seconds:>10.1f}{_sum([c[2] for c in calls]):>14}"
            f"{_sum(outs):>14}{speed:>10}"
        )
    print(f"うち制限あり: {recorder.strict_calls} 回（全 {len(recorder.calls)} 回）")
    print(f"全体: {total_seconds:.1f} 秒（{total_seconds / 60:.1f} 分）")
    print(f"原稿の合計: {chars} 字（目標 {target} 字・差 {chars - target:+d} 字）")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ローカルの原稿作成の所要時間を測る")
    parser.add_argument("pdf", type=Path, help="原稿を作る PDF")
    parser.add_argument("model", type=Path, help="使うモデル（GGUF）")
    parser.add_argument("--minutes", type=int, default=10, help="目標の尺（分）。既定は 10")
    parser.add_argument("--no-cover", action="store_true", help="表紙を作らない")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    data = args.pdf.read_bytes()
    pages = inspect_pdf(data)
    texts = page_texts(args.pdf)
    llm = LocalLLM(args.model)
    recorder = Recorder(llm)
    provider = LocalScriptProvider(llm)
    target = target_chars(args.minutes)
    print(
        f"PDF: {args.pdf}（{pages} ページ）・尺 {args.minutes} 分（目標 {target} 字）・モデル {args.model.name}"
    )

    started = time.perf_counter()
    try:
        drafts = generate_scenes(
            provider,
            kind="pdf",
            page_count=pages,
            target_minutes=args.minutes,
            page_texts=texts,
            on_progress=lambda step: print(f"  … {step}", flush=True),
        )
        if not args.no_cover:
            generate_cover(provider, text="\n\n".join(texts), fallback_title=args.pdf.stem)
    finally:
        total = time.perf_counter() - started
        chars = sum(len(d.narration) for d in drafts) if "drafts" in locals() else 0
        report(recorder, total, chars, target)
        llm.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
