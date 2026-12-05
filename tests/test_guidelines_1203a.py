"""機能の追加 第8弾: 資料の取り込み口を1つに（4-7）・一覧の大きさと
右クリックのメニュー（4-8）・一括削除（4-9）。"""

from pathlib import Path

from test_project_app import _create_text, env  # noqa: F401 - env はフィクスチャ

ROOT = Path(__file__).resolve().parents[1]


def _row(client, pid: str) -> dict:
    return next(r for r in client.get("/api/projects").json() if r["id"] == pid)


class TestListApi:
    def test_not_rendered_points_to_folder(self, env, tmp_path):  # noqa: F811
        client, _, _ = env
        pid = _create_text(client)
        row = _row(client, pid)
        assert row["video_bytes"] is None
        assert Path(row["copy_path"]) == (tmp_path / "data" / pid).resolve()

    def test_done_points_to_video(self, env, tmp_path):  # noqa: F811
        client, _, _ = env
        pid = _create_text(client)
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        p = client.get(f"/api/projects/{pid}").json()
        assert p["status"] == "done", p["error"]
        video = tmp_path / "data" / pid / p["output_file"]
        row = _row(client, pid)
        assert row["video_bytes"] == video.stat().st_size > 0
        assert Path(row["copy_path"]) == video.resolve()
        # 完成した動画を手で消したら、フォルダーを指す
        video.unlink()
        row = _row(client, pid)
        assert row["video_bytes"] is None
        assert Path(row["copy_path"]) == (tmp_path / "data" / pid).resolve()


def _page() -> str:
    return (ROOT / "doc2video" / "static" / "index.html").read_text(encoding="utf-8")


def test_input_has_single_source_area():
    html = _page()
    assert 'id="kind-tabs"' not in html and 'id="script-mode-area"' not in html
    assert 'name="read_mode"' in html
    for value in ("text", "verbatim", "rewrite"):
        assert f'name="read_mode" value="{value}"' in html
    assert 'id="pdf-clear"' in html
    assert ".pdf,application/pdf" in html  # 「ファイルを開く…」で PDF も選べる


def test_list_has_bulk_delete_and_context_menu():
    html = _page()
    assert 'id="bulk-delete-btn"' in html and 'id="select-all"' in html
    assert 'id="list-menu"' in html and "contextmenu" in html
    for item in ("open", "folder", "copy-path", "duplicate"):
        assert f'data-menu="{item}"' in html
    assert "data-delete=" not in html  # 行ごとの削除ボタンはなくした
    assert "<th>大きさ</th>" in html
