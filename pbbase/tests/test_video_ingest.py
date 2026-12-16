"""Tests for automatic WebM-to-MP4 ingest normalization and clean 1 kHz MP4 export timing."""

from io import BytesIO
import subprocess
from types import SimpleNamespace
from urllib.parse import quote

import cv2
import numpy as np
import pytest

from frontend import serve
from pbbase.pipeline import encode_h264, has_variable_timing, presentation_time
from pbbase.video_ingest import convert_webm_to_mp4, find_ffmpeg, probe_clip_timing

FFMPEG = find_ffmpeg()
requires_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="FFmpeg binary unavailable")


def _make_vfr_webm(path, timestamps_ms):
    """Create a synthetic WebM video with exact millisecond presentation timestamps."""
    n = len(timestamps_ms)

    def expr(a, b):
        if b - a == 1:
            return str(timestamps_ms[a])
        m = (a + b) // 2
        return f"if(lt(N,{m}),{expr(a, m)},{expr(m, b)})"

    vf = f"settb=1/1000,setpts='{expr(0, n)}'"
    subprocess.run(
        [
            FFMPEG, "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=25",
            "-vf", vf,
            "-frames:v", str(n),
            "-fps_mode", "passthrough",
            "-enc_time_base", "1:1000",
            str(path),
        ],
        check=True,
    )


def _read_stream_line(path):
    proc = subprocess.run([FFMPEG, "-i", str(path)], capture_output=True, text=True)
    for line in proc.stderr.splitlines():
        if "Video:" in line:
            return line.strip()
    return ""


def _read_cv_timestamps(path):
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        ts = []
        prev = None
        while cap.grab():
            t = presentation_time(cap, prev, fps)
            ts.append(t)
            prev = t
        return fps, ts
    finally:
        cap.release()


@requires_ffmpeg
def test_smooth_vfr_webm_converts_to_true_cfr_mp4(tmp_path):
    # Smooth ~23.5 fps screencast (40..46 ms jitter, zero freezes).
    pts_ms = [0]
    for i in range(1, 30):
        pts_ms.append(pts_ms[-1] + (42 if i % 2 == 0 else 44))
    src = tmp_path / "smooth.webm"
    out = tmp_path / "smooth.mp4"
    _make_vfr_webm(src, pts_ms)

    report = probe_clip_timing(str(src))
    assert report is not None
    assert report.frames == 30
    assert not report.has_recorder_freezes
    assert report.warning is None
    assert report.recommended_cfr_fps == 24

    result = convert_webm_to_mp4(str(src), str(out))
    assert result is not None
    assert result["mode"] == "cfr_24fps"
    assert result["output_fps"] == 24
    assert result["warning"] is None
    assert out.is_file()

    fps, ts = _read_cv_timestamps(out)
    assert fps == pytest.approx(24.0, abs=0.05)
    assert not has_variable_timing(ts, fps)
    assert (ts[-1] - ts[0]) == pytest.approx(pts_ms[-1] / 1000.0, abs=0.06)


@requires_ffmpeg
def test_freeze_heavy_webm_uses_clean_1k_timebase_and_warns(tmp_path):
    # Simulates a laggy screencast with multiple 240 ms capture freezes.
    pts_ms = [0]
    gaps = [42, 42, 240, 42, 42, 260, 42, 42, 250, 42, 42, 42]
    for g in gaps:
        pts_ms.append(pts_ms[-1] + g)
    src = tmp_path / "laggy.webm"
    out = tmp_path / "laggy.mp4"
    _make_vfr_webm(src, pts_ms)

    result = convert_webm_to_mp4(str(src), str(out))
    assert result is not None
    assert result["mode"] == "vfr_1k_tbn"
    assert result["timing"]["has_recorder_freezes"] is True
    assert result["timing"]["freeze_count"] == 3
    assert result["warning"] and "dropped frames" in result["warning"]

    vline = _read_stream_line(out)
    assert "1000k tbn" not in vline
    assert "1k tbn" in vline

    _, ts = _read_cv_timestamps(out)
    assert len(ts) == len(pts_ms)
    assert ts == pytest.approx([t / 1000.0 for t in pts_ms], abs=0.002)


def test_convert_webm_to_mp4_returns_none_for_invalid_bytes(tmp_path):
    bad = tmp_path / "dummy.webm"
    bad.write_bytes(b"video")
    out = tmp_path / "dummy.mp4"
    assert convert_webm_to_mp4(str(bad), str(out)) is None
    assert not out.exists()


@requires_ffmpeg
def test_encode_h264_vfr_uses_1k_timebase_and_preserves_all_frames(tmp_path):
    raw = tmp_path / "raw.mp4"
    out = tmp_path / "encoded.mp4"
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (320, 180))
    assert writer.isOpened()
    try:
        for i in range(12):
            writer.write(np.full((180, 320, 3), i * 20, dtype=np.uint8))
    finally:
        writer.release()

    expected = [f * 0.04 for f in range(6)] + [0.24 + f * 0.08 for f in range(6)]
    encode_h264(str(raw), str(out), timestamps=expected)
    assert out.is_file()
    assert not raw.exists()

    vline = _read_stream_line(out)
    assert "1000k tbn" not in vline
    assert "1k tbn" in vline

    _, got = _read_cv_timestamps(out)
    assert len(got) == 12
    assert got == pytest.approx(expected, abs=0.002)


@requires_ffmpeg
def test_clip_lab_upload_auto_converts_real_webm_to_mp4(tmp_path, monkeypatch):
    pts_ms = [i * 42 for i in range(25)]
    webm_file = tmp_path / "yt_recording.webm"
    _make_vfr_webm(webm_file, pts_ms)
    payload = webm_file.read_bytes()

    monkeypatch.setattr(serve, "ROOT_DIR", str(tmp_path))
    request = SimpleNamespace(
        path="/api/clips/upload",
        rfile=BytesIO(payload),
        headers={
            "Content-Length": str(len(payload)),
            "X-Filename": quote("yt_recording.webm"),
            "X-Auto-Run": "false",
        },
        send_json=lambda status, body: (status, body),
    )
    status, body = serve.TournamentUIRequestHandler.do_POST(request)
    assert status == 201
    assert body["ok"] is True
    assert body["clip"].endswith(".mp4")
    assert body["converted_from_webm"] is True
    assert body["ingest"]["mode"] == "cfr_24fps"
    assert body["quality_warning"] is None
    assert (tmp_path / "clips" / body["clip"]).is_file()
    assert not list((tmp_path / "clips").glob("*.webm"))
    assert body["metadata"]["fps"] == pytest.approx(24.0, abs=0.05)


@requires_ffmpeg
def test_clip_lab_upload_warns_on_freeze_heavy_webm(tmp_path, monkeypatch):
    pts_ms = [0, 40, 260, 300, 540, 580, 820, 860, 900, 940]
    webm_file = tmp_path / "laggy_recording.webm"
    _make_vfr_webm(webm_file, pts_ms)
    payload = webm_file.read_bytes()

    monkeypatch.setattr(serve, "ROOT_DIR", str(tmp_path))
    request = SimpleNamespace(
        path="/api/clips/upload",
        rfile=BytesIO(payload),
        headers={
            "Content-Length": str(len(payload)),
            "X-Filename": quote("laggy_recording.webm"),
            "X-Auto-Run": "false",
        },
        send_json=lambda status, body: (status, body),
    )
    status, body = serve.TournamentUIRequestHandler.do_POST(request)
    assert status == 201
    assert body["clip"].endswith(".mp4")
    assert body["converted_from_webm"] is True
    assert body["ingest"]["mode"] == "vfr_1k_tbn"
    assert body["quality_warning"] and "dropped frames" in body["quality_warning"]
