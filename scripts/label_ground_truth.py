#!/usr/bin/env python3
"""Serve the local ground-truth editor at http://127.0.0.1:8766."""

import argparse
from functools import lru_cache
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPStatus, ThreadingHTTPServer
import json
from pathlib import Path
import re
import shutil
import sys
import subprocess
import tempfile
from threading import Lock
from urllib.parse import parse_qs, urlsplit

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pbbase.independent_eval import CONDITIONS, ROLE, lock_path

BLIND_TAGS = sorted(CONDITIONS | {"practice_no_rally"})
LABELS = ROOT / "tests" / "ground_truth.json"
VIDEOS = ROOT / "outputs" / "labeling"
UI = Path(__file__).with_name("labeling_ui")
FORMATS = ("doubles", "singles", "rally")
TEAMS = ("A", "B")
REASONS = (
    "OUT_OF_BOUNDS", "NET_FAULT", "DOUBLE_BOUNCE", "UNRETURNED_WINNER",
    "SERVE_FAULT", "SERVE_VOLLEY_FAULT", "RETURN_VOLLEY_FAULT", "NVZ_DIRECT_VOLLEY_FAULT",
)
CLIP_FIELDS = {
    "score_format", "starting_score", "starting_serving_team",
    "starting_server_number", "rallies", "verified",
}
RALLY_FIELDS = {"start_frame", "end_frame", "winner_team", "reason", "verified"}
WRITE_LOCK = Lock()


def revision(entry):
    return sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()


def clip_revision(data, name):
    entry = data["clips"][name]
    if data.get("dataset_role") == ROLE:
        return revision([entry, data["sources"][name]])
    return revision(entry)


def nonnegative_int(value):
    return type(value) is int and value >= 0


def validate(entry, frame_count):
    if not isinstance(entry, dict) or set(entry) != CLIP_FIELDS:
        raise ValueError("Unexpected clip fields.")
    if entry["score_format"] not in (*FORMATS, None) or entry["starting_serving_team"] not in (*TEAMS, None):
        raise ValueError("Select a valid scoring format and starting team.")
    number = entry["starting_server_number"]
    if number is not None and (type(number) is not int or number not in (1, 2)):
        raise ValueError("Starting server must be 1, 2, or blank.")
    score = entry["starting_score"]
    if score is not None and (
        not isinstance(score, list) or len(score) != 2 or not all(map(nonnegative_int, score))
    ):
        raise ValueError("Enter both starting scores as nonnegative integers, or leave both blank.")
    if type(entry["verified"]) is not bool or not isinstance(entry["rallies"], list):
        raise ValueError("Invalid clip verification or rally list.")
    for i, rally in enumerate(entry["rallies"], 1):
        if not isinstance(rally, dict) or set(rally) != RALLY_FIELDS or type(rally["verified"]) is not bool:
            raise ValueError(f"Rally {i} has invalid fields.")
        start, end = rally["start_frame"], rally["end_frame"]
        if not all(map(nonnegative_int, (start, end))) or not start <= end < frame_count:
            raise ValueError(f"Rally {i} needs start and end frames in order, between 0 and {frame_count - 1}.")
        if rally["winner_team"] not in (*TEAMS, None) or rally["reason"] not in (*REASONS, None):
            raise ValueError(f"Rally {i} has an invalid winner or reason.")


@lru_cache(maxsize=32)
def frame_times(path, modified):
    if shutil.which("ffprobe"):
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "frame=best_effort_timestamp_time", "-of", "json", str(path)],
            check=True, capture_output=True, text=True, timeout=90,
        )
        times = [float(frame["best_effort_timestamp_time"]) for frame in json.loads(result.stdout)["frames"]]
    else:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"Could not open labeling video: {path}")
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            if fps <= 0:
                fps = 30.0
            raw_times = []
            count = 0
            while True:
                ok, _ = cap.read()
                if not ok:
                    break
                raw_times.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0)
                count += 1
        finally:
            cap.release()
        if raw_times and all(a < b for a, b in zip(raw_times, raw_times[1:])):
            times = raw_times
        else:
            times = [i / fps for i in range(count)]
    if not times or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("The video needs increasing frame timestamps. Regenerate it with render_labeling_clips.py.")
    return times


def video_for(name):
    return VIDEOS / f"{Path(name).stem}_frames.mp4"


def write_labels(data):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=LABELS.parent,
                                     prefix=".ground_truth-", delete=False) as file:
        temp = Path(file.name)
        try:
            json.dump(data, file, indent=2)
            file.write("\n")
            file.flush()
            temp.chmod(LABELS.stat().st_mode & 0o777)
            temp.replace(LABELS)
        finally:
            temp.unlink(missing_ok=True)


class LabelingHandler(BaseHTTPRequestHandler):
    def send_json(self, value, status=HTTPStatus.OK):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def read_labels(self):
        return json.loads(LABELS.read_text(encoding="utf-8"))

    def do_GET(self):
        request = urlsplit(self.path)
        try:
            if request.path in ("/", "/editor.js"):
                name, mime = ("index.html", "text/html") if request.path == "/" else ("editor.js", "text/javascript")
                body = (UI / name).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", mime + "; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)
            elif request.path == "/api/clips":
                clips = self.read_labels()["clips"]
                self.send_json({"clips": list(clips), "formats": FORMATS, "teams": TEAMS, "reasons": REASONS})
            elif request.path in ("/api/clip", "/video"):
                name = parse_qs(request.query).get("clip", [""])[0]
                data = self.read_labels()
                clip = data["clips"].get(name)
                if clip is None:
                    self.send_json({"error": "Unknown clip."}, 404)
                    return
                path = video_for(name)
                if not path.is_file():
                    self.send_json({"error": f"Missing labeling video {path.name}. Run render_labeling_clips.py."}, 404)
                    return
                if request.path == "/api/clip":
                    extra = {}
                    if data.get("dataset_role") == ROLE:
                        extra = {"source": data["sources"][name], "tags": BLIND_TAGS}
                    self.send_json({"entry": clip, "revision": clip_revision(data, name), **extra,
                                    "times": frame_times(path, path.stat().st_mtime_ns)})
                else:
                    self.send_video(path)
            else:
                self.send_json({"error": "Not found."}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass  # A seek or clip switch can cancel a video request.
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            self.send_json({"error": str(exc)}, 500)

    do_HEAD = do_GET

    def do_POST(self):
        if self.path != "/api/clip":
            self.send_json({"error": "Not found."}, 404)
            return
        local_origins = {f"http://{host}:{self.server.server_port}" for host in ("127.0.0.1", "localhost")}
        if self.headers.get("Origin") not in local_origins:
            self.send_json({"error": "Open the editor directly from localhost."}, 403)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 2_000_000 or self.headers.get_content_type() != "application/json":
                raise ValueError("Expected a JSON save request.")
            payload = json.loads(self.rfile.read(size))
            if not isinstance(payload, dict) or not isinstance(payload.get("clip"), str):
                raise ValueError("Select a clip.")
            name, entry = payload["clip"], payload.get("entry")
            if name not in self.read_labels()["clips"]:
                raise ValueError("Unknown clip.")
            path = video_for(name)
            validate(entry, len(frame_times(path, path.stat().st_mtime_ns)))

            with WRITE_LOCK:
                data = self.read_labels()
                current = data["clips"].get(name)
                if current is None or clip_revision(data, name) != payload.get("revision"):
                    self.send_json({"error": "This clip changed on disk. Reload it before saving."}, 409)
                    return
                entry["rallies"].sort(key=lambda rally: (rally["start_frame"], rally["end_frame"]))
                if data.get("dataset_role") == ROLE:
                    if lock_path(LABELS).exists():
                        raise ValueError("This blind evaluation is locked.")
                    game, tags = payload.get("game_id"), payload.get("conditions")
                    if (not isinstance(game, str) or not isinstance(tags, list)
                            or any(tag not in BLIND_TAGS for tag in tags)):
                        raise ValueError("Invalid game or recording conditions.")
                    data["sources"][name].update(game_id=game.strip(), conditions=tags)
                data["clips"][name] = entry
                write_labels(data)
            self.send_json({"entry": entry, "revision": clip_revision(data, name)})
        except ValueError as exc:
            self.send_json({"error": str(exc)}, 400)
        except (OSError, subprocess.SubprocessError) as exc:
            self.send_json({"error": str(exc)}, 500)

    def send_video(self, path):
        with path.open("rb") as video:
            size = path.stat().st_size
            first, last = 0, size - 1
            requested = self.headers.get("Range")
            if requested:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
                if match and match[1]:
                    first = int(match[1])
                    last = min(last, int(match[2])) if match[2] else last
                elif match and match[2]:
                    first = max(0, size - int(match[2]))
                else:
                    first = size
                if first > last:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
            self.send_response(206 if requested else 200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(last - first + 1))
            if requested:
                self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
            self.end_headers()
            if self.command == "HEAD":
                return
            video.seek(first)
            remaining = last - first + 1
            while remaining:
                chunk = video.read(min(remaining, 256 * 1024))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)


def main():
    global LABELS, VIDEOS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--manifest", type=Path, help="Prepared Step 6 manifest for blind labeling")
    args = parser.parse_args()
    if args.manifest:
        LABELS = args.manifest.resolve()
        if not LABELS.is_file() or json.loads(LABELS.read_bytes()).get("dataset_role") != ROLE:
            parser.error("Choose a prepared independent manifest")
        if lock_path(LABELS).exists():
            parser.error("This evaluation is locked")
        VIDEOS = LABELS.parent / "labeling"
    with ThreadingHTTPServer(("127.0.0.1", args.port), LabelingHandler) as server:
        print(f"Ground-truth editor: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
