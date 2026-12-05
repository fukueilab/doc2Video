"""シーン編集（削除・挿入・空原稿の秒数・長さを変えて作り直し）のテスト。"""

import io
import json
import subprocess
from pathlib import Path

import pytest
from conftest import FakeClient
from fastapi.testclient import TestClient
from PIL import Image

from doc2video import tools
from doc2video.app import create_app
from doc2video.config import Settings
from doc2video.project import Project
from doc2video.render.subtitles import build_events

# ---- 素材 ----


def make_video(path: Path, seconds: float = 2.0, audio: bool = True, size: str = "320x240") -> Path:
    cmd = [
        tools.require_tool("ffmpeg"),
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size={size}:rate=30:duration={seconds}",
    ]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if audio:
        cmd += ["-c:a", "aac", "-shortest"]
    cmd.append(str(path))
    subprocess.run(cmd, check=True)
    return path


def png_bytes(size=(800, 600), color=(200, 50, 50)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def ffprobe_duration(path: Path) -> float:
    out = subprocess.run(
        [
            tools.require_tool("ffprobe"),
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        check=True,
    )
    return float(json.loads(out.stdout)["format"]["duration"])


# ---- 単体 ----


class TestMedia:
    def test_probe_video(self, tmp_path):
        from doc2video.media import probe_video

        info = probe_video(make_video(tmp_path / "v.mp4", 2.0))
        assert info.duration == pytest.approx(2.0, abs=0.1)
        assert info.has_audio is True
        silent = probe_video(make_video(tmp_path / "s.mp4", 1.0, audio=False))
        assert silent.has_audio is False

    def test_probe_rejects_non_video(self, tmp_path):
        from doc2video.errors import InputError
        from doc2video.media import probe_video

        p = tmp_path / "x.mp4"
        p.write_bytes(b"not a video")
        with pytest.raises(InputError):
            probe_video(p)

    def test_extract_audio_exact_length(self, tmp_path):
        from doc2video.ai.tts import wav_duration
        from doc2video.media import extract_audio_wav

        v = make_video(tmp_path / "v.mp4", 1.5)
        assert wav_duration(extract_audio_wav(v, 2.0)) == pytest.approx(2.0, abs=0.001)
        assert wav_duration(extract_audio_wav(v, 1.0)) == pytest.approx(1.0, abs=0.001)
        silent = make_video(tmp_path / "s.mp4", 1.0, audio=False)
        assert wav_duration(extract_audio_wav(silent, 1.0)) == pytest.approx(1.0, abs=0.001)


def test_build_events_with_explicit_durations():
    events = build_events([[("一。", 1.0)], [("二。", 1.0)]], durations=[10.0, 2.0])
    assert events[0].start == pytest.approx(0.5)
    assert events[1].start == pytest.approx(10.5)


def test_build_events_durations_with_multiple_sentences_and_empty_scene():
    # 1シーン目が複数文でも、2シーン目（空）・3シーン目の開始はそれぞれの尺で進む
    events = build_events([[("一。", 1.0), ("二。", 1.0)], [], [("三。", 1.0)]], durations=[10.0, 5.0, 2.0])
    assert [e.text for e in events] == ["一。", "二。", "三。"]
    assert events[2].start == pytest.approx(10.0 + 5.0 + 0.5)


def test_compose_image_and_video(tmp_path):
    from doc2video.render.compose import compose_video, silence_wav

    img = tmp_path / "a.png"
    Image.new("RGB", (1920, 1080), (0, 0, 120)).save(img)
    video = make_video(tmp_path / "v.mp4", 1.0, size="480x640")  # 縦長
    audio = tmp_path / "a.wav"
    audio.write_bytes(silence_wav(3.5))
    out = compose_video([img, video], [1.5, 2.0], audio, None, tmp_path / "o.mp4")
    assert ffprobe_duration(out) == pytest.approx(3.5, abs=0.15)


def test_old_project_json_loads():
    old = {
        "id": "abc",
        "title": "t",
        "created_at": "2026-11-17T00:00:00+00:00",
        "status": "script_ready",
        "input": {"kind": "pdf", "target_minutes": 3},
        "voice": {"name": "Kore"},
        "scenes": [{"index": 0, "image_file": "images/scene_000.png", "narration": "x"}],
    }
    p = Project.model_validate(old)
    assert p.scenes[0].source == "generated"
    assert p.scenes[0].silent_sec == 3.0
    assert p.scenes[0].id
    assert p.excluded_pages == []


# ---- API ----


def _pdf_handler(pages):
    def handler(prompt, n):
        return [{"page": i + 1, "narration": f"{i + 1}ページ目の説明です。"} for i in range(pages)]

    return handler


@pytest.fixture
def api(tmp_path):
    fake = FakeClient(tts_seconds=0.4)
    settings = Settings(ai_backend="vertex", project="p", data_dir=tmp_path / "data")
    client = TestClient(create_app(settings=settings, client_factory=lambda: fake, run_sync=True))
    return client, fake


def _create_pdf(client, fake, pdf_factory, pages=4):
    fake.text_handler = _pdf_handler(pages)
    r = client.post(
        "/api/projects",
        data={"kind": "pdf", "target_minutes": "1", "voice": "Kore", "speed": "normal"},
        files={"file": ("doc.pdf", pdf_factory(pages), "application/pdf")},
    )
    assert r.status_code == 200, r.text
    pid = r.json()["id"]
    assert client.get(f"/api/projects/{pid}").json()["status"] == "script_ready"
    return pid


def _scenes_payload(p):
    return [
        {"index": s["index"], "narration": s["narration"], "card": s["card"], "silent_sec": s["silent_sec"]}
        for s in p["scenes"]
    ]


class TestDelete:
    def test_delete_renumbers_and_keeps_page(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 4)
        r = client.post(f"/api/projects/{pid}/scenes/delete", json={"indices": [1, 2]})
        assert r.status_code == 200, r.text
        p = client.get(f"/api/projects/{pid}").json()
        assert [s["index"] for s in p["scenes"]] == [0, 1]
        assert [s["page"] for s in p["scenes"]] == [1, 4]
        assert sorted(p["excluded_pages"]) == [2, 3]
        assert client.get(f"/api/projects/{pid}/scenes/1/image").status_code == 200

    def test_delete_all_rejected(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 2)
        r = client.post(f"/api/projects/{pid}/scenes/delete", json={"indices": [0, 1]})
        assert r.status_code == 400

    def test_delete_out_of_range(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 2)
        assert client.post(f"/api/projects/{pid}/scenes/delete", json={"indices": [5]}).status_code == 400

    def test_delete_while_running_409(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 2)
        store = client.app.state.store
        p = store.load(pid)
        p.status = "rendering"
        store.save(p)
        assert client.post(f"/api/projects/{pid}/scenes/delete", json={"indices": [0]}).status_code == 409


class TestInsert:
    def test_insert_image_and_silent_seconds(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 2)
        r = client.post(
            f"/api/projects/{pid}/scenes/insert",
            data={"position": "1", "narration": "", "silent_sec": "5"},
            files={"file": ("pic.png", png_bytes((600, 900)), "image/png")},
        )
        assert r.status_code == 200, r.text
        p = client.get(f"/api/projects/{pid}").json()
        assert [s["source"] for s in p["scenes"]] == ["generated", "image", "generated"]
        assert [s["index"] for s in p["scenes"]] == [0, 1, 2]
        with Image.open(io.BytesIO(client.get(f"/api/projects/{pid}/scenes/1/image").content)) as im:
            assert im.size == (1920, 1080)
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        p = client.get(f"/api/projects/{pid}").json()
        assert p["status"] == "done", p["error"]
        assert p["scenes"][1]["duration_sec"] == pytest.approx(5.0)

    def test_insert_video_without_narration_uses_video_audio(self, api, pdf_factory, tmp_path):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 1)
        video = make_video(tmp_path / "clip.mp4", 2.0)
        r = client.post(
            f"/api/projects/{pid}/scenes/insert",
            data={"position": "1", "narration": ""},
            files={"file": ("clip.mp4", video.read_bytes(), "video/mp4")},
        )
        assert r.status_code == 200, r.text
        p = client.get(f"/api/projects/{pid}").json()
        assert p["scenes"][1]["source"] == "video"
        assert p["scenes"][1]["media_duration_sec"] == pytest.approx(2.0, abs=0.1)
        assert client.get(f"/api/projects/{pid}/scenes/1/media").status_code == 200
        before = len(fake.tts_texts)
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        p = client.get(f"/api/projects/{pid}").json()
        assert p["status"] == "done", p["error"]
        assert len(fake.tts_texts) - before == 1  # PDF の1文だけ
        assert p["scenes"][1]["duration_sec"] == pytest.approx(2.0, abs=0.1)
        total = sum(s["duration_sec"] for s in p["scenes"])
        video_path = client.app.state.store.dir(pid) / p["output_file"]
        assert ffprobe_duration(video_path) == pytest.approx(total, abs=0.15)

    def test_insert_video_with_long_narration_extends(self, api, pdf_factory, tmp_path):
        client, fake = api
        fake.tts_seconds = 1.5
        pid = _create_pdf(client, fake, pdf_factory, 1)
        video = make_video(tmp_path / "clip.mp4", 1.0)
        r = client.post(
            f"/api/projects/{pid}/scenes/insert",
            data={"position": "0", "narration": "一文目です。二文目です。"},
            files={"file": ("clip.mp4", video.read_bytes(), "video/mp4")},
        )
        assert r.status_code == 200, r.text
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        p = client.get(f"/api/projects/{pid}").json()
        assert p["status"] == "done", p["error"]
        # ナレーション 0.5 + 1.5 + 0.3 + 1.5 + 0.5 = 4.3 秒 > 動画 1 秒
        assert p["scenes"][0]["duration_sec"] == pytest.approx(4.3, abs=0.05)

    def test_insert_rejects_unknown_file(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 1)
        r = client.post(
            f"/api/projects/{pid}/scenes/insert",
            data={"position": "0"},
            files={"file": ("x.txt", b"hello", "text/plain")},
        )
        assert r.status_code == 400

    def test_insert_bad_position(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 1)
        r = client.post(
            f"/api/projects/{pid}/scenes/insert",
            data={"position": "5"},
            files={"file": ("p.png", png_bytes(), "image/png")},
        )
        assert r.status_code == 400

    def test_only_video_scenes_without_narration_can_render(self, api, pdf_factory, tmp_path):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 1)
        video = make_video(tmp_path / "clip.mp4", 1.0)
        client.post(
            f"/api/projects/{pid}/scenes/insert",
            data={"position": "1"},
            files={"file": ("clip.mp4", video.read_bytes(), "video/mp4")},
        )
        p = client.get(f"/api/projects/{pid}").json()
        payload = _scenes_payload(p)
        payload[0]["narration"] = ""
        assert client.put(f"/api/projects/{pid}/scenes", json={"scenes": payload}).status_code == 200
        assert client.post(f"/api/projects/{pid}/render").status_code == 200


class TestSilentSeconds:
    def test_silent_sec_applies_to_empty_generated_scene(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 2)
        p = client.get(f"/api/projects/{pid}").json()
        payload = _scenes_payload(p)
        payload[0]["narration"] = ""
        payload[0]["silent_sec"] = 5
        assert client.put(f"/api/projects/{pid}/scenes", json={"scenes": payload}).status_code == 200
        assert client.post(f"/api/projects/{pid}/render").status_code == 200
        p = client.get(f"/api/projects/{pid}").json()
        assert p["scenes"][0]["duration_sec"] == pytest.approx(5.0)

    @pytest.mark.parametrize("value", [0, 61])
    def test_silent_sec_out_of_range(self, api, pdf_factory, value):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 1)
        payload = _scenes_payload(client.get(f"/api/projects/{pid}").json())
        payload[0]["silent_sec"] = value
        assert client.put(f"/api/projects/{pid}/scenes", json={"scenes": payload}).status_code == 400


class TestRegenerate:
    def test_regenerate_keeps_inserted_and_excluded(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 3)
        client.post(f"/api/projects/{pid}/scenes/delete", json={"indices": [1]})
        client.post(
            f"/api/projects/{pid}/scenes/insert",
            data={"position": "1", "silent_sec": "4"},
            files={"file": ("p.png", png_bytes(), "image/png")},
        )
        seen = {}

        def handler(prompt, n):
            seen.setdefault("prompt", prompt)  # 最初の生成のプロンプト
            return [{"page": i + 1, "narration": f"新しい{i + 1}ページ目。"} for i in range(3)]

        fake.text_handler = handler
        r = client.post(f"/api/projects/{pid}/script", json={"target_minutes": 5})
        assert r.status_code == 200, r.text
        p = client.get(f"/api/projects/{pid}").json()
        assert p["status"] == "script_ready"
        assert p["input"]["target_minutes"] == 5
        assert [s["source"] for s in p["scenes"]] == ["generated", "image", "generated"]
        assert [s["page"] for s in p["scenes"]] == [1, None, 3]
        assert p["scenes"][0]["narration"] == "新しい1ページ目。"
        assert p["scenes"][1]["silent_sec"] == 4
        assert "1500" in seen["prompt"]

    def test_regenerate_text_keeps_inserted_position(self, api):
        client, fake = api
        fake.text_handler = lambda prompt, n: [
            {"title": f"T{i}", "bullets": [], "narration": f"旧{i}。"} for i in range(3)
        ]
        r = client.post(
            "/api/projects",
            data={
                "kind": "text",
                "text": "本文です。",
                "target_minutes": "1",
                "voice": "Kore",
                "speed": "normal",
            },
        )
        pid = r.json()["id"]
        client.post(
            f"/api/projects/{pid}/scenes/insert",
            data={"position": "3"},
            files={"file": ("p.png", png_bytes(), "image/png")},
        )
        fake.text_handler = lambda prompt, n: [
            {"title": f"N{i}", "bullets": [], "narration": f"新{i}。"} for i in range(2)
        ]
        assert client.post(f"/api/projects/{pid}/script", json={"target_minutes": 2}).status_code == 200
        p = client.get(f"/api/projects/{pid}").json()
        assert [s["narration"] for s in p["scenes"]] == ["新0。", "新1。", ""]
        assert p["scenes"][2]["source"] == "image"

    def test_regenerate_bad_minutes(self, api, pdf_factory):
        client, fake = api
        pid = _create_pdf(client, fake, pdf_factory, 1)
        assert client.post(f"/api/projects/{pid}/script", json={"target_minutes": 11}).status_code == 400


# ---- レビュー指摘の回帰テスト ----


def test_segment_frames_do_not_accumulate_drift():
    from doc2video.render.compose import segment_frames

    durations = [1.0167] * 50 + [2.345, 0.51]
    frames = segment_frames(durations)
    assert sum(frames) == round(sum(durations) * 30)
    elapsed = 0.0
    done = 0
    for d, f in zip(durations, frames, strict=True):
        elapsed += d
        done += f
        assert abs(done / 30 - elapsed) <= 0.5 / 30 + 1e-9


def test_fit_image_applies_exif_orientation(tmp_path):
    from doc2video.render.card import fit_image

    src = tmp_path / "phone.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # 90 度回転（縦向きで撮った写真）
    Image.new("RGB", (800, 400), (255, 0, 0)).save(src, exif=exif)
    with Image.open(fit_image(src, tmp_path / "out.png")) as im:
        rgb = im.convert("RGB")
        # 回転後は縦長なので左右に余白が付く
        assert rgb.getpixel((960, 540))[0] > 200
        assert rgb.getpixel((100, 540)) == (255, 255, 255)


def test_old_pdf_project_gets_page_numbers():
    old = {
        "id": "abc",
        "title": "t",
        "created_at": "2026-11-17T00:00:00+00:00",
        "status": "script_ready",
        "input": {"kind": "pdf", "target_minutes": 3},
        "voice": {"name": "Kore"},
        "scenes": [{"index": i, "narration": "x"} for i in range(3)],
    }
    p = Project.model_validate(old)
    assert [s.page for s in p.scenes] == [1, 2, 3]


def test_regenerate_conflict_keeps_old_target(api, pdf_factory):
    import threading

    client, fake = api
    pid = _create_pdf(client, fake, pdf_factory, 1)
    runner = client.app.state.jobs
    runner.sync = False
    release = threading.Event()
    runner.start("other", lambda: release.wait(5))
    try:
        r = client.post(f"/api/projects/{pid}/script", json={"target_minutes": 7})
        assert r.status_code == 409
    finally:
        release.set()
        runner.join(5)
    assert client.get(f"/api/projects/{pid}").json()["input"]["target_minutes"] == 1


def test_delete_removes_inserted_media(api, pdf_factory, tmp_path):
    client, fake = api
    pid = _create_pdf(client, fake, pdf_factory, 1)
    video = make_video(tmp_path / "clip.mp4", 1.0)
    p = client.post(
        f"/api/projects/{pid}/scenes/insert",
        data={"position": "1"},
        files={"file": ("clip.mp4", video.read_bytes(), "video/mp4")},
    ).json()
    pdir = client.app.state.store.dir(pid)
    media = pdir / p["scenes"][1]["media_file"]
    thumb = pdir / p["scenes"][1]["image_file"]
    assert media.is_file() and thumb.is_file()
    assert client.post(f"/api/projects/{pid}/scenes/delete", json={"indices": [1]}).status_code == 200
    assert not media.exists() and not thumb.exists()


def test_failed_insert_leaves_no_files(api, pdf_factory):
    client, fake = api
    pid = _create_pdf(client, fake, pdf_factory, 1)
    r = client.post(
        f"/api/projects/{pid}/scenes/insert",
        data={"position": "0"},
        files={"file": ("broken.mp4", b"not a video at all", "video/mp4")},
    )
    assert r.status_code == 400
    media_dir = client.app.state.store.dir(pid) / "media"
    assert not media_dir.exists() or not any(media_dir.iterdir())
