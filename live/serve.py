"""Run the standalone local tracker with python -B -m live.serve."""

import argparse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
import os
from pathlib import Path
from threading import BoundedSemaphore, Lock
import traceback
from uuid import UUID

import cv2
import numpy as np

SITE = Path(__file__).resolve().parent
SAMPLE = SITE.parent / "clips" / "match1.mp4"
ASSETS = {
    "/": SITE / "index.html",
    "/live.css": SITE / "live.css",
    "/live.js": SITE / "live.js",
    "/display.js": SITE / "display.js",
    "/motion.js": SITE / "motion.js",
    "/playback.js": SITE / "playback.js",
    "/sample.mp4": SAMPLE,
}
MAX_PIXELS = 4096 * 2160


class TrackingServer(ThreadingHTTPServer):
    def __init__(self, port, detectors):
        super().__init__(("127.0.0.1", port), Handler)
        self.detectors = detectors
        self.streams = OrderedDict()
        self.inference = Lock()
        self.slots = BoundedSemaphore(2)

    def track(self, metadata, pixels):
        from live.tracking import StreamTracker

        width, height = metadata["width"], metadata["height"]
        stream = UUID(metadata["session"])
        corners = metadata["corners"]
        timestamp = float(metadata["time"])
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError("Invalid timestamp.")
        with self.inference:
            tracker = self.streams.pop(stream, None)
            if tracker is None or tracker.geometry != (width, height, corners):
                tracker = StreamTracker(width, height, corners)
            rgba = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 4)
            frame = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
            result = tracker.update(frame, timestamp, self.detectors)
            self.streams[stream] = tracker
            if len(self.streams) > 8:
                self.streams.popitem(last=False)
            return result


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def local_request(self):
        port = self.server.server_port
        host = self.headers.get("Host")
        if host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return False
        origin = self.headers.get("Origin")
        return origin is None or origin == f"http://{host}"

    def reply(self, body, status=200, mime="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body, allow_nan=False).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; media-src 'self' blob:; img-src 'self' data:; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass  # Source or tab closed during inference.

    def do_GET(self):
        if not self.local_request():
            return self.reply({"error": "Open the site locally."}, 403)
        if self.path == "/api/config":
            from pbbase.court.homography import CourtCalibrator

            detectors = self.server.detectors
            return self.reply({
                "device": detectors.device,
                "backend": detectors.backend,
                "ballModel": detectors.ball_name,
                "ballSize": detectors.ball.imgsz,
                "playerModel": Path(detectors.players.model_path).name,
                "playerSize": detectors.player_size,
                "sample": SAMPLE.name if SAMPLE.is_file() else None,
                "corners": CourtCalibrator.load_calibration_for_clip(SAMPLE.name),
            })
        asset = ASSETS.get(self.path)
        if asset and asset.is_file():
            return self.reply(asset.read_bytes(), mime=mimetypes.guess_type(asset.name)[0])
        return self.reply({"error": "Missing resource."}, 404)

    def do_POST(self):
        if not self.local_request() or self.path != "/api/frame":
            return self.reply({"error": "Invalid request."}, 403)
        # A client sends just one native-resolution frame at a time. Bound memory
        # and queued work even if multiple tabs start tracking.
        if not self.server.slots.acquire(blocking=False):
            return self.reply({"error": "Tracker busy. Stop another session and retry."}, 429)
        try:
            metadata = json.loads(self.headers.get("X-Frame", ""))
            w, h = metadata["width"], metadata["height"]
            if (type(w) is not int or type(h) is not int or min(w, h) < 16 or max(w, h) > 8192
                    or w * h > MAX_PIXELS or int(self.headers.get("Content-Length", 0)) != w * h * 4):
                raise ValueError("Choose a clip or camera up to 4K.")
            pixels = self.rfile.read(w * h * 4)
            if len(pixels) != w * h * 4:
                return self.reply({"error": "Incomplete frame."}, 400)
            result = self.server.track(metadata, pixels)
            self.reply(result)
        except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
            self.reply({"error": str(exc) or "Invalid frame."}, 400)
        except Exception:
            traceback.print_exc()
            self.reply({"error": "Tracking failed. Check the live server log and retry."}, 500)
        finally:
            self.server.slots.release()

    def log_request(self, code, size="-"):
        if code != 200:
            super().log_request(code, size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=3100)
    parser.add_argument("--ball-weights", type=Path, help="Path to a trusted local ball checkpoint")
    args = parser.parse_args()
    os.environ["YOLO_CONFIG_DIR"] = str(SITE / "cache" / "yolo")
    os.environ["YOLO_AUTOINSTALL"] = "False"
    from live.tracking import Detectors

    detectors = Detectors(args.ball_weights)
    with TrackingServer(args.port, detectors) as server:
        print(f"Pickviz Live • http://127.0.0.1:{server.server_port} • {detectors.backend}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
