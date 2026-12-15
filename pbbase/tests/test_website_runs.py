"""Check the local upload folders through the Clip Lab request handler."""

from io import BytesIO
from types import SimpleNamespace
from urllib.parse import quote

import pytest

from frontend import serve
from frontend.clip_score_review import paths_for
from frontend.website_runs import index_upload


def upload(name, payload=b"video"):
    request = SimpleNamespace(
        path="/api/clips/upload", rfile=BytesIO(payload),
        headers={"Content-Length": str(len(payload)), "X-Filename": quote(name), "X-Auto-Run": "false"},
        send_json=lambda status, body: (status, body),
    )
    return serve.TournamentUIRequestHandler.do_POST(request)


@pytest.mark.parametrize("extension", ["mov", "webm", "mp4"])
def test_staged_upload_and_completed_output_stay_paired(tmp_path, monkeypatch, extension):
    monkeypatch.setattr(serve, "ROOT_DIR", str(tmp_path))
    monkeypatch.setattr(serve, "get_clip_metadata", lambda _: {"width": 640})
    monkeypatch.setattr(serve, "extract_frame0_path", lambda _: None)
    name = f"../../folder\\Morning match.{extension.upper()}"
    index = tmp_path / "website-runs"
    status, first = upload(name)
    assert status == 201 and first["staged_only"]
    folder = (index / "latest").resolve(strict=True)
    assert folder.parent == index and "Morning-match" in folder.name
    source, telemetry, report, video = paths_for(tmp_path, first["clip"])
    assert (folder / f"input.{extension}").samefile(source)
    assert len(list(folder.iterdir())) == 1
    assert not (index / "latest-completed").exists()

    # A new staged upload with the same client filename is independent.
    _, second = upload(name, b"next match")
    assert second["clip"] != first["clip"]
    assert (index / "latest" / f"input.{extension}").read_bytes() == b"next match"
    for item in (telemetry, report, video):
        item.parent.mkdir(exist_ok=True)
        item.write_bytes(b"rendered")
    index_upload(tmp_path, first["clip"], completed=True)
    assert (index / "latest-completed").samefile(folder)
    assert not (index / "latest").samefile(folder)
    for name, target in (("output.mp4", video), ("score_review.json", report), ("telemetry.json", telemetry)):
        link = folder / name
        assert link.samefile(target) and not link.readlink().is_absolute()
        updated = tmp_path / "updated"
        updated.write_bytes(b"edited")
        updated.replace(target)
        assert link.read_bytes() == b"edited"
    index_upload(tmp_path, first["clip"], completed=True)
    assert len(list(index.glob("*__upload_*"))) == 2


def test_reject_invalid_upload_and_ignore_non_website_clips(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "ROOT_DIR", str(tmp_path))
    monkeypatch.setattr(serve, "get_clip_metadata", lambda _: None)
    assert upload("bad.mp4")[0] == 400
    (tmp_path / "clips" / "practice.mp4").touch()
    index_upload(tmp_path, "practice.mp4", completed=True)
    assert not (tmp_path / "website-runs").exists()


def test_upload_remains_available_when_shortcuts_are_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "ROOT_DIR", str(tmp_path))
    monkeypatch.setattr(serve, "get_clip_metadata", lambda _: {"width": 640})
    monkeypatch.setattr(serve, "extract_frame0_path", lambda _: None)
    index = tmp_path / "website-runs"
    index.write_text("existing file")
    status, result = upload("test.mov")
    assert status == 201
    assert (tmp_path / "clips" / result["clip"]).read_bytes() == b"video"
    assert index.read_text() == "existing file"
