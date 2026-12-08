#!/usr/bin/env python3
"""Run the local coach server without the optional accounts database."""
import base64
import binascii
import http.server
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile
import time
import urllib.parse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class CoachHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT / "frontend"), **kwargs)

    def translate_path(self, path):
        url_path = urllib.parse.urlsplit(path).path
        if url_path.startswith(("/LOGO/", "/clips/", "/outputs/", "/output-JSON/")):
            target = (ROOT / urllib.parse.unquote(url_path).lstrip("/")).resolve()
            if target.is_relative_to(ROOT):
                return str(target)
            return str(ROOT / "__not_found__")
        return super().translate_path(path)

    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path
        if path == "/api/coach/sample":
            return self.serve_sample()
        return super().do_GET()

    def do_POST(self):
        path = urllib.parse.urlsplit(self.path).path
        if path == "/api/coach/analyze":
            return self.analyze_clip()
        if path == "/api/coach/analyze-sample":
            return self.analyze_sample()
        if path != "/api/coach/pose":
            return self.send_error(404)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 2_000_000:
                return self.send_json(413, {"error": "Frame is too large"})
            frame = self.rfile.read(length)
            live = self.headers.get_content_type() == "image/jpeg"
            jpeg = frame if live else base64.b64decode(json.loads(frame)["image"], validate=True)
            from pbbase.models.pose_coach import infer_pose
            self.send_json(200, {"ok": True, **infer_pose(jpeg, live=live)})
        except (ValueError, KeyError, binascii.Error):
            self.send_json(400, {"error": "Invalid frame"})
        except Exception as exc:
            print(f"Pose inference failed: {exc}", file=sys.stderr)
            self.send_json(500, {"error": "Pose inference failed; check the server terminal."})

    def serve_sample(self):
        try:
            sample_json = ROOT / "outputs" / "forehand1_coach_report.json"
            sample_preview = ROOT / "outputs" / "forehand1_coach_preview.mp4"
            sample_clip = ROOT / "clips" / "forehand1.mp4"
            if sample_json.exists() and sample_preview.exists():
                report = json.loads(sample_json.read_text(encoding="utf-8"))
                return self.send_json(200, {
                    "ok": True,
                    "report": report,
                    "preview_url": "/outputs/forehand1_coach_preview.mp4",
                    "report_url": "/outputs/forehand1_coach_report.json",
                })
            if sample_clip.exists():
                from run_coach import analyze_stroke_clip
                res = analyze_stroke_clip(
                    clip_path=str(sample_clip),
                    stroke="forehand",
                    view="side",
                    hand="right",
                    out_dir=str(ROOT / "outputs"),
                    preview=True,
                    use_ball_detector=False,
                )
                return self.send_json(200, {
                    "ok": True,
                    "report": res["report"],
                    "preview_url": "/outputs/forehand1_coach_preview.mp4",
                    "report_url": "/outputs/forehand1_coach_report.json",
                })
            self.send_json(404, {"ok": False, "error": "Sample clip not found."})
        except Exception as exc:
            self.send_json(500, {"ok": False, "error": str(exc)})

    def analyze_sample(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length)) if length > 0 else {}
            stroke = (body.get("stroke") or "forehand").strip().lower()
            view = (body.get("view") or "side").strip().lower()
            hand = (body.get("hand") or "right").strip().lower()
            if (
                stroke not in ("forehand", "backhand", "serve", "volley", "dink", "overhead")
                or view not in ("side", "front45", "back")
                or hand not in ("right", "left")
            ):
                raise ValueError("Invalid analysis options.")
            sample_clip = ROOT / "clips" / "forehand1.mp4"
            if not sample_clip.exists():
                return self.send_json(404, {"ok": False, "error": "Sample clip not found."})
            from run_coach import analyze_stroke_clip
            out_stem = f"sample_{stroke}_{view}_{hand}"
            res = analyze_stroke_clip(
                clip_path=str(sample_clip),
                stroke=stroke,
                view=view,
                hand=hand,
                out_dir=str(ROOT / "outputs"),
                preview=True,
                use_ball_detector=False,
                output_stem=out_stem,
            )
            self.send_json(200, {
                "ok": True,
                "report": res["report"],
                "preview_url": f"/outputs/{out_stem}_coach_preview.mp4",
                "report_url": f"/outputs/{out_stem}_coach_report.json",
            })
        except ValueError as exc:
            self.send_json(400, {"ok": False, "error": str(exc)})
        except Exception as exc:
            self.send_json(500, {"ok": False, "error": str(exc)})

    def analyze_clip(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 100_000_000:
                return self.send_json(413, {"error": "Choose a video smaller than 100 MB."})
            stroke = (self.headers.get("X-Stroke", "forehand") or "forehand").strip().lower()
            view = (self.headers.get("X-View", "side") or "side").strip().lower()
            hand = (self.headers.get("X-Hand", "right") or "right").strip().lower()
            raw_name = os.path.basename(self.headers.get("X-Filename", "uploaded_stroke.mp4") or "uploaded_stroke.mp4")
            ext = ".webm" if raw_name.lower().endswith(".webm") else ".mp4"
            if (
                stroke not in ("forehand", "backhand", "serve", "volley", "dink", "overhead")
                or view not in ("side", "front45", "back")
                or hand not in ("right", "left")
            ):
                raise ValueError("Invalid analysis options.")
            from run_coach import analyze_stroke_clip
            run_id = f"upload_{int(time.time())}_{secrets.token_hex(3)}"
            out_dir = ROOT / "outputs"
            with tempfile.TemporaryDirectory(prefix="stroke-coach-") as directory:
                clip = Path(directory) / f"clip{ext}"
                clip.write_bytes(self.rfile.read(length))
                res = analyze_stroke_clip(
                    clip_path=str(clip),
                    stroke=stroke,
                    view=view,
                    hand=hand,
                    out_dir=str(out_dir),
                    preview=True,
                    use_ball_detector=False,
                    output_stem=run_id,
                )
                report = res["report"]
                report["clip"] = raw_name
            self.send_json(200, {
                "ok": True,
                "report": report,
                "preview_url": f"/outputs/{run_id}_coach_preview.mp4",
                "report_url": f"/outputs/{run_id}_coach_report.json",
            })
        except ValueError as exc:
            self.send_json(400, {"error": str(exc)})
        except Exception as exc:
            print(f"Stroke analysis failed: {exc}", file=sys.stderr)
            self.send_json(500, {"error": "Analysis failed. Check the server terminal for details."})

    def send_json(self, status, payload):
        content = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=3000)
    args = parser.parse_args()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), CoachHandler)
    print(f"Coach running at http://localhost:{args.port}", flush=True)
    server.serve_forever()
