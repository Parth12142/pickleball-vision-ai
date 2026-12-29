"""Regression tests for portrait ball imgsz, FIFO multi-user queue, and framing pre-flight."""

from __future__ import annotations

import json
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

import cv2
import numpy as np
import pytest

from pbbase.pipeline import clip_lab_model_options

ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = ROOT / "frontend"
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

import serve as frontend_serve  # noqa: E402


def _write_synthetic_video(path: Path, width: int, height: int, *, frames: int = 24, pan_px_per_frame: float = 0.0):
    """Create a rich textured synthetic MP4 so phase correlation has clean signal."""
    rng = np.random.default_rng(42)
    canvas_w = width + int(abs(pan_px_per_frame) * frames) + 40
    canvas_h = height + 40
    base = np.full((canvas_h, canvas_w, 3), 38, dtype=np.uint8)
    # Draw court-like lines and high-contrast landmarks for reliable phase correlation.
    for x in range(40, canvas_w - 40, 80):
        cv2.line(base, (x, 20), (x, canvas_h - 20), (190, 210, 200), 2)
    for y in range(40, canvas_h - 40, 70):
        cv2.line(base, (20, y), (canvas_w - 20, y), (160, 190, 220), 2)
    for _ in range(90):
        cx = int(rng.integers(30, canvas_w - 30))
        cy = int(rng.integers(30, canvas_h - 30))
        r = int(rng.integers(8, 26))
        col = tuple(int(c) for c in rng.integers(80, 240, size=3))
        cv2.circle(base, (cx, cy), r, col, -1)

    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        30.0,
        (width, height),
    )
    assert writer.isOpened()
    for i in range(frames):
        ox = int(round(i * pan_px_per_frame))
        ox = max(0, min(canvas_w - width, ox))
        frame = base[20 : 20 + height, ox : ox + width]
        writer.write(frame)
    writer.release()


def _fake_calibrator(calibrated: bool = True, rmse_ft: float = 0.12):
    return SimpleNamespace(
        result=SimpleNamespace(calibrated=calibrated, reprojection_rmse_ft=rmse_ft)
    )


def _reset_queue_state():
    with frontend_serve.PIPELINE_COND:
        frontend_serve.PIPELINE_QUEUE.clear()
        frontend_serve.PIPELINE_RESULTS.clear()
        frontend_serve._ACTIVE_JOB_CLIP = None
        frontend_serve.PIPELINE_STATUS.update(
            running=False,
            queued=False,
            queue_position=0,
            clip=None,
            progress_pct=0,
            current_frame=0,
            total_frames=0,
            status="idle",
            result=None,
            error=None,
        )


def test_clip_lab_model_options_uses_long_edge_for_portrait_videos():
    """Portrait HD phone videos (720x1280, 1080x1920) must use full 1312 ball imgsz."""
    portrait_720 = clip_lab_model_options(ROOT, 720, 1280)
    portrait_1080 = clip_lab_model_options(ROOT, 1080, 1920)
    landscape_720 = clip_lab_model_options(ROOT, 1280, 720)
    sd_landscape = clip_lab_model_options(ROOT, 640, 360)
    small_portrait = clip_lab_model_options(ROOT, 384, 568)
    compat_small = clip_lab_model_options(ROOT, 720)
    compat_large = clip_lab_model_options(ROOT, 1280)

    assert portrait_720["ball_imgsz"] == 1312
    assert portrait_1080["ball_imgsz"] == 1312
    assert landscape_720["ball_imgsz"] == 1312
    assert sd_landscape["ball_imgsz"] == 640
    assert small_portrait["ball_imgsz"] == 640
    assert compat_small["ball_imgsz"] == 640
    assert compat_large["ball_imgsz"] == 1312


def test_clip_lab_player_resolution_override_keeps_ball_options(monkeypatch):
    monkeypatch.delenv("PICKVIZ_CLIP_LAB_PLAYER_IMGSZ", raising=False)
    baseline = clip_lab_model_options(ROOT, 1336, 746)

    monkeypatch.setenv("PICKVIZ_CLIP_LAB_PLAYER_IMGSZ", "960")

    assert baseline["player_imgsz"] == 1280
    assert clip_lab_model_options(ROOT, 1336, 746) == {**baseline, "player_imgsz": 960}


def test_fifo_queue_serializes_concurrent_users_and_isolates_status():
    """Concurrent clips must run sequentially in FIFO order with isolated per-clip status."""
    _reset_queue_state()
    started = []
    finished = []
    overlap_detected = False
    active_workers = 0
    guard = threading.Lock()
    gate_a = threading.Event()
    entered_a = threading.Event()
    done_all = threading.Event()

    def make_worker(clip_name: str, wait_gate: threading.Event | None = None):
        def _run():
            nonlocal active_workers, overlap_detected
            with guard:
                active_workers += 1
                if active_workers > 1:
                    overlap_detected = True
                started.append(clip_name)
            frontend_serve._update_job_status(clip_name, progress_pct=40, status=f"Running {clip_name}")
            if wait_gate is not None:
                entered_a.set()
                assert wait_gate.wait(timeout=5.0)
            else:
                time.sleep(0.03)
            frontend_serve._update_job_status(
                clip_name,
                running=False,
                queued=False,
                queue_position=0,
                progress_pct=100,
                status="done",
                result={"clip": clip_name, "score": "1-0-2"},
            )
            with guard:
                active_workers -= 1
                finished.append(clip_name)
                if len(finished) == 3:
                    done_all.set()

        return _run

    try:
        ok1, code1, pay1 = frontend_serve._enqueue_pipeline_job(
            "user1.mp4", make_worker("user1.mp4", gate_a), (), initial_status="Starting 1"
        )
        assert ok1 and code1 == 202 and pay1["queued"] is False
        assert entered_a.wait(timeout=3.0)

        # Duplicate submission of the active clip returns 409 without disturbing it.
        ok_dup, code_dup, pay_dup = frontend_serve._enqueue_pipeline_job(
            "user1.mp4", make_worker("user1.mp4"), (), initial_status="Dup"
        )
        assert not ok_dup and code_dup == 409 and "already queued or being analyzed" in pay_dup["error"]

        # Two other users submit while user1 is running.
        ok2, code2, pay2 = frontend_serve._enqueue_pipeline_job(
            "user2.mp4", make_worker("user2.mp4"), (), initial_status="Starting 2"
        )
        ok3, code3, pay3 = frontend_serve._enqueue_pipeline_job(
            "user3.mp4", make_worker("user3.mp4"), (), initial_status="Starting 3"
        )
        assert ok2 and code2 == 202 and pay2["queued"] is True and pay2["queue_position"] == 1
        assert ok3 and code3 == 202 and pay3["queued"] is True and pay3["queue_position"] == 2

        # Each user sees their own isolated status while queued.
        with frontend_serve.PIPELINE_LOCK:
            assert frontend_serve.PIPELINE_RESULTS["user1.mp4"]["queued"] is False
            assert frontend_serve.PIPELINE_RESULTS["user2.mp4"]["queue_position"] == 1
            assert frontend_serve.PIPELINE_RESULTS["user3.mp4"]["queue_position"] == 2

        gate_a.set()
        assert done_all.wait(timeout=5.0)
        time.sleep(0.05)

        assert not overlap_detected
        assert started == ["user1.mp4", "user2.mp4", "user3.mp4"]
        assert finished == ["user1.mp4", "user2.mp4", "user3.mp4"]
        with frontend_serve.PIPELINE_LOCK:
            for name in ("user1.mp4", "user2.mp4", "user3.mp4"):
                entry = frontend_serve.PIPELINE_RESULTS[name]
                assert entry["running"] is False
                assert entry["result"] == {"clip": name, "score": "1-0-2"}
    finally:
        gate_a.set()
        _reset_queue_state()


def test_fifo_queue_recovers_after_error_and_enforces_capacity(monkeypatch):
    """A failing job must not block subsequent users, and a full queue returns 429."""
    _reset_queue_state()
    monkeypatch.setattr(frontend_serve, "MAX_QUEUED_JOBS", 1)
    gate = threading.Event()
    entered = threading.Event()
    ran_second = threading.Event()

    def failing_job():
        entered.set()
        assert gate.wait(timeout=5.0)
        raise RuntimeError("boom in job 1")

    def succeeding_job():
        frontend_serve._update_job_status(
            "ok_clip.mp4", running=False, progress_pct=100, status="done", result={"ok": True}
        )
        ran_second.set()

    try:
        ok1, code1, _ = frontend_serve._enqueue_pipeline_job("fail_clip.mp4", failing_job, (), initial_status="run")
        assert ok1 and code1 == 202
        assert entered.wait(timeout=3.0)

        ok2, code2, _ = frontend_serve._enqueue_pipeline_job("ok_clip.mp4", succeeding_job, (), initial_status="run")
        assert ok2 and code2 == 202

        # Queue is now at capacity (1 queued while 1 active) -> 429.
        ok3, code3, pay3 = frontend_serve._enqueue_pipeline_job("overflow.mp4", succeeding_job, (), initial_status="run")
        assert not ok3 and code3 == 429 and "full" in pay3["error"].lower()

        gate.set()
        assert ran_second.wait(timeout=5.0)
        time.sleep(0.05)

        with frontend_serve.PIPELINE_LOCK:
            assert "boom in job 1" in (frontend_serve.PIPELINE_RESULTS["fail_clip.mp4"]["error"] or "")
            assert frontend_serve.PIPELINE_RESULTS["fail_clip.mp4"]["running"] is False
            assert frontend_serve.PIPELINE_RESULTS["ok_clip.mp4"]["result"] == {"ok": True}
            assert frontend_serve.PIPELINE_RESULTS["ok_clip.mp4"]["running"] is False
    finally:
        gate.set()
        _reset_queue_state()


def test_assess_clip_framing_detects_steady_vs_panning_and_corner_issues(tmp_path):
    """Pre-flight check must pass steady HD clips and warn on panning, cut-off corners, or low res."""
    steady_mp4 = tmp_path / "steady.mp4"
    panning_mp4 = tmp_path / "panning.mp4"
    lowres_mp4 = tmp_path / "lowres.mp4"
    portrait_mp4 = tmp_path / "portrait.mp4"

    _write_synthetic_video(steady_mp4, 1280, 720, frames=24, pan_px_per_frame=0.0)
    _write_synthetic_video(panning_mp4, 1280, 720, frames=24, pan_px_per_frame=18.0)
    _write_synthetic_video(lowres_mp4, 640, 360, frames=24, pan_px_per_frame=0.0)
    _write_synthetic_video(portrait_mp4, 720, 1280, frames=24, pan_px_per_frame=0.0)

    good_corners = [[300, 180], [980, 180], [1160, 660], [120, 660]]
    res_steady = frontend_serve.assess_clip_framing(
        str(steady_mp4), good_corners, {"width": 1280, "height": 720, "is_portrait": False}, _fake_calibrator()
    )
    assert res_steady["status"] == "ok"
    assert res_steady["camera_steady"] is True
    assert res_steady["corners_in_frame"] is True
    assert res_steady["warnings"] == []

    res_pan = frontend_serve.assess_clip_framing(
        str(panning_mp4), good_corners, {"width": 1280, "height": 720, "is_portrait": False}, _fake_calibrator()
    )
    assert res_pan["status"] == "warn"
    assert res_pan["camera_steady"] is False
    assert any("movement" in w.lower() for w in res_pan["warnings"])

    clipped_corners = [[-1, 180], [980, 180], [1160, 660], [120, 660]]
    res_clipped = frontend_serve.assess_clip_framing(
        str(steady_mp4), clipped_corners, {"width": 1280, "height": 720, "is_portrait": False}, _fake_calibrator()
    )
    assert res_clipped["status"] == "warn"
    assert res_clipped["corners_in_frame"] is False
    assert any("both baselines and both sidelines" in message for message in res_clipped["warnings"])

    res_low = frontend_serve.assess_clip_framing(
        str(lowres_mp4),
        [[120, 90], [520, 90], [580, 330], [60, 330]],
        {"width": 640, "height": 360, "is_portrait": False},
        _fake_calibrator(),
    )
    assert res_low["status"] == "warn"
    assert any("resolution" in w.lower() for w in res_low["warnings"])

    res_portrait = frontend_serve.assess_clip_framing(
        str(portrait_mp4),
        [[120, 260], [600, 260], [660, 1120], [60, 1120]],
        {"width": 720, "height": 1280, "is_portrait": True},
        _fake_calibrator(),
    )
    assert res_portrait["status"] == "ok"
    assert res_portrait["camera_steady"] is True
    assert any("portrait" in t.lower() for t in res_portrait["tips"])


def test_http_pipeline_status_and_calibration_preflight_isolation(tmp_path, monkeypatch):
    """Live HTTP API must expose preflight on /api/court-calibration and isolate /api/pipeline-status."""
    _reset_queue_state()
    clips_dir = tmp_path / "clips"
    outputs_dir = tmp_path / "outputs"
    clips_dir.mkdir()
    outputs_dir.mkdir()
    sample = clips_dir / "steady_http.mp4"
    _write_synthetic_video(sample, 1280, 720, frames=24, pan_px_per_frame=0.0)

    monkeypatch.setattr(frontend_serve, "ROOT_DIR", str(tmp_path))
    monkeypatch.setitem(frontend_serve._MOUNTED_DIRS, "clips", str(clips_dir))
    monkeypatch.setitem(frontend_serve._MOUNTED_DIRS, "outputs", str(outputs_dir))

    with frontend_serve.PIPELINE_LOCK:
        frontend_serve.PIPELINE_RESULTS["alpha.mp4"] = {
            "running": True,
            "queued": False,
            "queue_position": 0,
            "clip": "alpha.mp4",
            "progress_pct": 55,
            "status": "Tracking alpha",
            "result": None,
            "error": None,
        }
        frontend_serve.PIPELINE_RESULTS["beta.mp4"] = {
            "running": True,
            "queued": True,
            "queue_position": 1,
            "clip": "beta.mp4",
            "progress_pct": 2,
            "status": "Queued (#1 in line)",
            "result": None,
            "error": None,
        }

    server = ThreadingHTTPServer(("127.0.0.1", 0), frontend_serve.TournamentUIRequestHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{port}/api/court-calibration?clip=steady_http.mp4") as resp:
            calib = json.loads(resp.read().decode("utf-8"))
        assert calib["ok"] is True
        assert "preflight" in calib
        assert calib["preflight"]["camera_steady"] is True

        with urlopen(f"http://127.0.0.1:{port}/api/pipeline-status?clip=alpha.mp4") as resp:
            alpha = json.loads(resp.read().decode("utf-8"))
        with urlopen(f"http://127.0.0.1:{port}/api/pipeline-status?clip=beta.mp4") as resp:
            beta = json.loads(resp.read().decode("utf-8"))
        assert alpha["clip"] == "alpha.mp4" and alpha["progress_pct"] == 55 and alpha["queued"] is False
        assert beta["clip"] == "beta.mp4" and beta["queued"] is True and beta["queue_position"] == 1
    finally:
        server.shutdown()
        server.server_close()
        _reset_queue_state()
