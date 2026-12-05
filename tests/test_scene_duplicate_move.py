"""シーンの複製と並べ替えのテスト。"""

import pytest
from conftest import FakeClient
from fastapi.testclient import TestClient
from test_scene_editing import _create_pdf, _pdf_handler, make_video, png_bytes

from doc2video.app import create_app
from doc2video.config import Settings


@pytest.fixture
def api(tmp_path):
    fake = FakeClient(tts_seconds=0.4)
    settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data")
    client = TestClient(create_app(settings=settings, client_factory=lambda: fake, run_sync=True))
    return client, fake


def _proj(client, pid):
    return client.get(f"/api/projects/{pid}").json()


def _dup(client, pid, index):
    return client.post(f"/api/projects/{pid}/scenes/duplicate", json={"index": index})


def _move(client, pid, index, to):
    return client.post(f"/api/projects/{pid}/scenes/move", json={"index": index, "to": to})


def _insert_image(client, pid, position):
    r = client.post(
        f"/api/projects/{pid}/scenes/insert",
        data={"position": str(position), "silent_sec": "4"},
        files={"file": ("p.png", png_bytes(), "image/png")},
    )
    assert r.status_code == 200, r.text
    return r.json()


class TestDuplicate:
    def test_duplicate_goes_right_after_and_copies_content(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 3)
        before = _proj(client, pid)
        r = _dup(client, pid, 1)
        assert r.status_code == 200, r.text
        p = r.json()
        assert [s["index"] for s in p["scenes"]] == [0, 1, 2, 3]
        orig, copy = p["scenes"][1], p["scenes"][2]
        assert orig["id"] == before["scenes"][1]["id"]
        assert copy["id"] != orig["id"]
        assert copy["narration"] == orig["narration"]
        assert copy["page"] == orig["page"]
        assert copy["is_copy"] is True and orig["is_copy"] is False
        assert copy["image_file"] != orig["image_file"]
        assert client.get(f"/api/projects/{pid}/scenes/2/image").status_code == 200
        assert p["status"] == "script_ready"

    def test_duplicate_video_scene_copies_media(self, api, pdf_factory, tmp_path):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 2)
        video = make_video(tmp_path / "v.mp4", 1.0)
        r = client.post(
            f"/api/projects/{pid}/scenes/insert",
            data={"position": "1"},
            files={"file": ("v.mp4", video.read_bytes(), "video/mp4")},
        )
        assert r.status_code == 200, r.text
        p = _dup(client, pid, 1).json()
        a, b = p["scenes"][1], p["scenes"][2]
        assert a["source"] == b["source"] == "video"
        assert a["media_file"] != b["media_file"]
        assert b["media_duration_sec"] == a["media_duration_sec"]
        assert client.get(f"/api/projects/{pid}/scenes/2/media").status_code == 200

    def test_duplicate_out_of_range(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 2)
        assert _dup(client, pid, 5).status_code == 400
        assert _dup(client, pid, -1).status_code == 400

    def test_deleting_copy_does_not_exclude_page(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 3)
        _dup(client, pid, 1)
        r = client.post(f"/api/projects/{pid}/scenes/delete", json={"indices": [2]})
        assert r.status_code == 200
        p = r.json()
        assert p["excluded_pages"] == []
        assert [s["page"] for s in p["scenes"]] == [1, 2, 3]

    def test_deleting_original_excludes_page_but_copy_stays(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 3)
        _dup(client, pid, 1)
        p = client.post(f"/api/projects/{pid}/scenes/delete", json={"indices": [1]}).json()
        assert p["excluded_pages"] == [2]
        assert p["scenes"][1]["is_copy"] is True
        assert client.get(f"/api/projects/{pid}/scenes/1/image").status_code == 200

    def test_duplicate_then_render(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 2)
        _dup(client, pid, 0)
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        p = _proj(client, pid)
        assert p["status"] == "done", p.get("error")
        assert len(p["scenes"]) == 3

    def test_duplicate_conflicts_while_running(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 2)
        store = client.app.state.store
        p = store.load(pid)
        p.status = "rendering"
        store.save(p)
        assert _dup(client, pid, 0).status_code == 409
        assert _move(client, pid, 0, 1).status_code == 409


class TestMove:
    def test_move_first_to_last(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 4)
        ids = [s["id"] for s in _proj(client, pid)["scenes"]]
        p = _move(client, pid, 0, 3).json()
        assert [s["id"] for s in p["scenes"]] == [ids[1], ids[2], ids[3], ids[0]]
        assert [s["index"] for s in p["scenes"]] == [0, 1, 2, 3]
        assert p["status"] == "script_ready"

    def test_move_last_to_first(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 4)
        ids = [s["id"] for s in _proj(client, pid)["scenes"]]
        p = _move(client, pid, 3, 0).json()
        assert [s["id"] for s in p["scenes"]] == [ids[3], ids[0], ids[1], ids[2]]

    def test_move_swap_neighbours(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 3)
        ids = [s["id"] for s in _proj(client, pid)["scenes"]]
        p = _move(client, pid, 1, 2).json()
        assert [s["id"] for s in p["scenes"]] == [ids[0], ids[2], ids[1]]

    def test_move_to_same_position_is_noop(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 3)
        ids = [s["id"] for s in _proj(client, pid)["scenes"]]
        r = _move(client, pid, 1, 1)
        assert r.status_code == 200
        assert [s["id"] for s in r.json()["scenes"]] == ids

    def test_move_out_of_range(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 3)
        assert _move(client, pid, 3, 0).status_code == 400
        assert _move(client, pid, 0, 3).status_code == 400
        assert _move(client, pid, 0, -1).status_code == 400

    def test_images_follow_scenes_after_move(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 3)
        before = client.get(f"/api/projects/{pid}/scenes/0/image").content
        _move(client, pid, 0, 2)
        assert client.get(f"/api/projects/{pid}/scenes/2/image").content == before

    def test_move_then_render(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 3)
        _move(client, pid, 2, 0)
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        assert _proj(client, pid)["status"] == "done"


class TestRegenerateKeepsOrder:
    def test_rescript_keeps_copy_and_moved_inserted(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 3)
        _insert_image(client, pid, 1)  # [g1, img, g2, g3]
        _dup(client, pid, 2)  # [g1, img, g2, g2copy, g3]
        _move(client, pid, 1, 3)  # [g1, g2, g2copy, img, g3]
        fake.text_handler = _pdf_handler(3)
        assert client.post(f"/api/projects/{pid}/script", json={}).status_code == 200
        p = _proj(client, pid)
        assert p["status"] == "script_ready"
        assert [s["source"] for s in p["scenes"]] == ["generated", "generated", "generated", "image", "generated"]
        assert [s["is_copy"] for s in p["scenes"]] == [False, False, True, False, False]
        assert [s["page"] for s in p["scenes"]] == [1, 2, 2, None, 3]


def _create_text(client, fake, count, **extra):
    fake.text_handler = lambda prompt, n: [
        {"title": f"T{i + 1}", "bullets": [], "narration": f"{i + 1}番目。"} for i in range(count)
    ]
    data = {"kind": "text", "text": "本文です。", "target_minutes": "1", "voice": "Kore", "speed": "normal"}
    data.update(extra)
    r = client.post("/api/projects", data=data)
    assert r.status_code == 200, r.text
    return r.json()["id"]


class TestRegenerateWithMovedEnding:
    def test_ending_moved_to_middle_keeps_following_scenes(self, api):
        client, fake = api
        pid = _create_text(client, fake, 3, ending="true")  # [g1, g2, g3, ending]
        _dup(client, pid, 1)  # [g1, g2, g2copy, g3, ending]
        _move(client, pid, 4, 1)  # [g1, ending, g2, g2copy, g3]
        before = [s["source"] for s in _proj(client, pid)["scenes"]]
        assert before == ["generated", "ending", "generated", "generated", "generated"]
        fake.text_handler = lambda prompt, n: [
            {"title": f"N{i + 1}", "bullets": [], "narration": f"新{i + 1}。"} for i in range(3)
        ]
        assert client.post(f"/api/projects/{pid}/script", json={}).status_code == 200
        p = _proj(client, pid)
        assert [s["source"] for s in p["scenes"]] == before
        assert [s["is_copy"] for s in p["scenes"]] == [False, False, False, True, False]

    def test_ending_at_end_stays_at_end_after_moves(self, api):
        client, fake = api
        pid = _create_text(client, fake, 2, ending="true")  # [g1, g2, ending]
        _insert_image(client, pid, 3)  # エンディングの後ろ
        fake.text_handler = lambda prompt, n: [
            {"title": f"N{i + 1}", "bullets": [], "narration": f"新{i + 1}。"} for i in range(4)
        ]
        assert client.post(f"/api/projects/{pid}/script", json={}).status_code == 200
        sources = [s["source"] for s in _proj(client, pid)["scenes"]]
        assert sources == ["generated"] * 4 + ["ending", "image"]


class TestRegenerateChangesSceneCount:
    def test_copy_survives_when_scene_count_grows_and_shrinks(self, api):
        client, fake = api
        pid = _create_text(client, fake, 3)
        _dup(client, pid, 2)  # [g1, g2, g3, g3copy]
        for count in (5, 2):
            fake.text_handler = lambda prompt, n, c=count: [
                {"title": f"N{i + 1}", "bullets": [], "narration": f"新{i + 1}。"} for i in range(c)
            ]
            assert client.post(f"/api/projects/{pid}/script", json={}).status_code == 200
            p = _proj(client, pid)
            copies = [s for s in p["scenes"] if s["is_copy"]]
            # 前にある AI のシーンの数（3）の位置に戻る。AI のシーンがそれより少なくなれば末尾になる
            assert len(copies) == 1 and copies[0]["index"] == min(3, count)
            assert len(p["scenes"]) == count + 1
            # 複製のカード画像は複製自身の画像で、表示できる
            idx = copies[0]["index"]
            assert client.get(f"/api/projects/{pid}/scenes/{idx}/image").status_code == 200
