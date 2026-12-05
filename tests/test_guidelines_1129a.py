"""機能の追加 第5弾: 表記ゆれ（2-5）・折り返しと1画面（2-6）・
試聴の停止（3-11）・作成中の表示（3-12）。"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# 利用者が見る文言とその説明（過去の記録の CHANGELOG は対象外）
USER_FACING = [
    *sorted((ROOT / "doc2video").rglob("*.py")),
    *sorted((ROOT / "doc2video" / "static").glob("*.html")),
    ROOT / "README.ja.md",
    ROOT / "packaging" / "installer.iss",
]


@pytest.mark.parametrize("path", USER_FACING, ids=lambda p: str(p.relative_to(ROOT)))
def test_wording_is_unified(path):
    text = path.read_text(encoding="utf-8-sig")
    # 2-5: 「フォルダー」にそろえる（2026-11-29 ユーザーの決定。Windows の表記と同じ）、「原稿生成」は「原稿作成」
    assert not re.findall(r"フォルダ(?!ー)", text), f"{path.name} に「フォルダ」が残っています"
    assert "原稿生成" not in text, f"{path.name} に「原稿生成」が残っています"


def _html() -> str:
    return (ROOT / "doc2video" / "static" / "index.html").read_text(encoding="utf-8")


def test_list_short_cells_do_not_wrap():
    html = _html()
    # 2-6: 種類・状態・見出しは途中で折り返さない
    assert "#view-list th, td.nowrap, td.length { white-space: nowrap; }" in html
    assert '<td class="nowrap">${KIND_LABEL[r.kind] || r.kind}</td>' in html


def test_ai_settings_two_columns_on_wide_screens():
    html = _html()
    assert (
        '.settings-pane[data-pane="ai"]:not(.hidden) { display: grid; grid-template-columns: 1fr 1fr;' in html
    )


def test_sample_button_can_stop_and_shows_progress():
    html = _html()
    # 3-11: 再生中は「停止」で止められる。3-12: 音声を作っている間は「作成中…」
    assert '$("sample-btn").textContent = "停止";' in html
    assert '$("sample-btn").textContent = "作成中…";' in html
    assert "if (!audio.paused) { audio.pause(); audio.currentTime = 0; resetSampleButton(); return; }" in html
    # 作っている間にほかの画面へ移ったら鳴らさない・2回目の作成を受け付けない（レビューの指摘）
    assert 'if ($("view-input").classList.contains("hidden")) { resetSampleButton(); return; }' in html
    assert "if (sampleBusy) return;" in html
