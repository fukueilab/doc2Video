"""ダークモードとマニュアル・使い方動画の台本（9-5）のテスト"""

import re
from pathlib import Path

import pytest

from doc2video.ingest.text import MAX_TEXT_CHARS, split_script_scenes

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "doc2video" / "static"
PAGES = ["index.html", "setup.html"]


def _css(name: str) -> str:
    text = (STATIC / name).read_text(encoding="utf-8")
    return text[text.index("<style>") : text.index("</style>")]


def _split_dark(css: str) -> tuple[str, str]:
    m = re.search(r"@media \(prefers-color-scheme: dark\) \{(.*?)\n  \}\n", css, re.S)
    assert m, "ダークモードの @media がありません"
    return css[: m.start()] + css[m.end() :], m.group(1)


@pytest.mark.parametrize("name", PAGES)
class TestDarkMode:
    def test_follows_os_setting(self, name):
        css = _css(name)
        assert "color-scheme: light dark" in css
        assert "prefers-color-scheme: dark" in css

    def test_dark_overrides_every_light_variable(self, name):
        light, dark = _split_dark(_css(name))
        root = re.search(r":root \{(.*?)\}", light, re.S).group(1)
        light_vars = set(re.findall(r"(--[\w-]+):", root))
        dark_vars = set(re.findall(r"(--[\w-]+):", dark))
        assert light_vars <= dark_vars, light_vars - dark_vars

    def test_every_used_variable_is_defined(self, name):
        css = _css(name)
        used = set(re.findall(r"var\((--[\w-]+)\)", css))
        defined = set(re.findall(r"(--[\w-]+):", css))
        assert used <= defined, used - defined

    def test_no_hardcoded_colors_outside_variables(self, name):
        light, _ = _split_dark(_css(name))
        rules = re.sub(r":root \{.*?\}", "", light, flags=re.S)
        for line in rules.splitlines():
            for color in re.findall(r"#[0-9a-fA-F]{3,8}|rgba?\(|hsla?\(|white|black", line):
                # 動画の黒い背景とコマンド表示（もともと暗い）は、ライト・ダークで変えない
                allowed = (line.lstrip().startswith(("video {", ".scene video {")) and color == "#000") or (
                    line.lstrip().startswith(".cmd code") and color in ("#0f172a", "#e2e8f0")
                )
                assert allowed or color == "rgba(", f"直書きの色 {color}: {line.strip()}"

    def test_light_values_are_pinned(self, name):
        """ライトの配色が変わっていないこと。"""
        light, _ = _split_dark(_css(name))
        root = dict(re.findall(r"(--[\w-]+): ([^;]+);", re.search(r":root \{(.*?)\}", light, re.S).group(1)))
        for var, value in LIGHT.items():
            assert root[var] == value, var


LIGHT = {
    "--bg": "#f5f7fb", "--panel": "#fff", "--text": "#111827", "--muted": "#6b7280", "--line": "#e5e7eb",
    "--accent": "#2563eb", "--accent-weak": "#dbeafe", "--danger": "#b91c1c", "--warn": "#92400e",
    "--warn-bg": "#fef3c7", "--ok": "#166534", "--ok-bg": "#dcfce7", "--field": "#fff",
    "--field-line": "#cbd5e1", "--soft": "#eef2f7", "--soft2": "#e5e7eb", "--error-bg": "#fee2e2",
    "--info": "#1e40af", "--violet": "#6d28d9", "--violet-bg": "#ede9fe", "--selected": "#fef2f2",
    "--panel-alt": "#f8fafc", "--on-accent": "#fff", "--dash-line": "#94a3b8", "--row-hover": "#eff6ff",
    "--row-hover-line": "#93c5fd", "--text-sub": "#4b5563",
}  # fmt: skip


class TestManual:
    def test_manual_exists_and_links_script(self):
        manual = (ROOT / "docs" / "manual.md").read_text(encoding="utf-8")
        assert "usage-video-script.txt" in manual
        for heading in ("セットアップ", "動画を作る", "原稿を確認", "完成した動画", "設定"):
            assert heading in manual
        assert (ROOT / "docs" / "usage-video-script.txt").is_file()

    def test_usage_script_splits_into_scenes_the_app_accepts(self):
        text = (ROOT / "docs" / "usage-video-script.txt").read_text(encoding="utf-8")
        scenes = split_script_scenes(text)
        assert len(scenes) == 11  # README・仕様書の「11 シーン」
        assert len(text) <= MAX_TEXT_CHARS
        assert all(30 <= len(s) <= 400 for s in scenes)

    def test_readme_points_to_manual(self):
        assert "docs/manual.md" in (ROOT / "README.ja.md").read_text(encoding="utf-8")

    def test_usage_script_goes_through_verbatim_scripting(self, tmp_path):
        from conftest import FakeClient
        from fastapi.testclient import TestClient

        from doc2video.app import create_app
        from doc2video.config import Settings

        text = (ROOT / "docs" / "usage-video-script.txt").read_text(encoding="utf-8")

        def handler(prompt, n):
            return [{"title": f"見出し{i}", "bullets": ["要点"]} for i in range(1, 12)]

        fake = FakeClient(handler, tts_seconds=0.3)
        settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data")
        client = TestClient(create_app(settings=settings, client_factory=lambda: fake, run_sync=True))
        r = client.post(
            "/api/projects",
            data={"kind": "script", "script_mode": "verbatim", "text": text, "target_minutes": "1",
                  "voice": "Kore", "speed": "normal"},
        )
        assert r.status_code == 200, r.text
        p = client.get(f"/api/projects/{r.json()['id']}").json()
        assert p["status"] == "script_ready", p["error"]
        assert len(p["scenes"]) == 11
