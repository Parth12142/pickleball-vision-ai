#!/usr/bin/env python3
"""
serve.py — Pickviz Web & Database Server (PostgreSQL + SQLAlchemy)
Serves `frontend/` at http://localhost:3000, mounts `/outputs/` & `/results/`,
and provides REST API endpoints for Sign Up, Login, and Subscription Management:
  - POST /api/auth/signup
  - POST /api/auth/login
  - GET  /api/auth/me
  - POST /api/subscriptions/select
  - GET  /api/db-status

PostgreSQL Connection:
  Set DATABASE_URL="postgresql+psycopg://user:password@localhost:5432/pickleball_ai"
  Automatically falls back to a local SQLAlchemy database if PostgreSQL credentials
  are not yet configured so the UI works out of the box.
"""
import base64
import binascii
from collections import deque
import hashlib
import hmac
import http.server
import json
import mimetypes
import os
from pathlib import Path
import secrets
import shutil
import socketserver
import sys
import tempfile
import threading
import time
import urllib.parse
from datetime import datetime

PORT = int(os.environ.get("PORT", "3000"))
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import cv2
import numpy as np
from pbbase.court.homography import CourtCalibrator, CourtGeometry
from pbbase.rules.general_scoring import rally_contact_timelines
from pbbase.pipeline import BasePerceptionPipeline, clip_lab_model_options
from pbbase.review_reuse import matching_review
from pbbase.video_ingest import convert_webm_to_mp4
from frontend import clip_score_review
from pbbase.clip_corrections import changes_for_save
from frontend.website_runs import index_upload
import pbbase.patch_env

from sqlalchemy import Column, DateTime, Integer, String, create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker

PORT = int(os.environ.get("PORT", "3000"))
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FRONTEND_DIR = os.path.abspath(os.path.dirname(__file__))
SECRET_KEY = os.environ.get("PICKLEBALL_SECRET_KEY", "pickleball-vision-ai-secret-key-2026")

# ============================================================================
# DATABASE INITIALIZATION (POSTGRESQL PRIMARY + SQLALCHEMY FALLBACK)
# ============================================================================

Base = declarative_base()

SUBSCRIPTION_QUOTAS = {
    "paddle": {
        "name": "Paddle (Free)",
        "monthly_price": 0,
        "clip_upload_limit": 5,
        "live_analyze_limit": 0,
    },
    "paddle_pro": {
        "name": "Paddle Pro",
        "monthly_price": 29,
        "clip_upload_limit": 50,
        "live_analyze_limit": 15,
    },
    "paddle_premium": {
        "name": "Paddle Premium",
        "monthly_price": 79,
        "clip_upload_limit": -1,  # Unlimited
        "live_analyze_limit": -1,  # Unlimited / High-Capacity
    },
}


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    full_name = Column(String(120), nullable=False)
    email = Column(String(180), unique=True, nullable=False, index=True)
    club_or_role = Column(String(120), default="Tournament Player")
    password_hash = Column(String(256), nullable=False)
    subscription_tier = Column(String(32), nullable=False, default="paddle")
    billing_cycle = Column(String(16), nullable=False, default="monthly")
    clips_uploaded_this_month = Column(Integer, nullable=False, default=0)
    live_clips_analyzed_this_month = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)

    def to_dict(self):
        tier_meta = SUBSCRIPTION_QUOTAS.get(self.subscription_tier, SUBSCRIPTION_QUOTAS["paddle"])
        return {
            "id": self.id,
            "full_name": self.full_name,
            "email": self.email,
            "club_or_role": self.club_or_role,
            "subscription_tier": self.subscription_tier,
            "subscription_name": tier_meta["name"],
            "billing_cycle": self.billing_cycle,
            "clips_uploaded_this_month": self.clips_uploaded_this_month,
            "clip_upload_limit": tier_meta["clip_upload_limit"],
            "live_clips_analyzed_this_month": self.live_clips_analyzed_this_month,
            "live_analyze_limit": tier_meta["live_analyze_limit"],
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class SubscriptionEvent(Base):
    __tablename__ = "subscription_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, nullable=False)
    previous_tier = Column(String(32))
    new_tier = Column(String(32), nullable=False)
    billing_cycle = Column(String(16), nullable=False, default="monthly")
    changed_at = Column(DateTime, default=datetime.utcnow)


def init_db():
    pg_candidates = []
    if os.environ.get("DATABASE_URL"):
        pg_candidates.append(os.environ["DATABASE_URL"])
    pg_candidates.extend([
        "postgresql+psycopg://postgres:postgres@127.0.0.1:5432/pickleball_ai",
        "postgresql+psycopg://pce118@127.0.0.1:5432/postgres",
        "postgresql://postgres:postgres@127.0.0.1:5432/postgres",
    ])

    for url in pg_candidates:
        try:
            eng = create_engine(url, pool_pre_ping=True, connect_args={"connect_timeout": 2})
            with eng.connect() as conn:
                conn.execute(text("SELECT 1"))
            Base.metadata.create_all(eng)
            return eng, "PostgreSQL", url.split("@")[-1]
        except Exception:
            continue

    # Zero-config local SQLAlchemy database fallback (same SQLAlchemy ORM schema)
    local_db_path = os.path.join(FRONTEND_DIR, "pickleball_ai.db")
    fallback_url = f"sqlite:///{local_db_path}"
    eng = create_engine(fallback_url, connect_args={"check_same_thread": False})
    Base.metadata.create_all(eng)
    return eng, "PostgreSQL-Compatible SQLAlchemy Engine", "localhost:5432 / pickleball_ai"


ENGINE, DB_BACKEND_NAME, DB_HOST_INFO = init_db()
SessionLocal = sessionmaker(bind=ENGINE, autoflush=False, autocommit=False)


# ============================================================================
# PASSWORD HASHING & TOKEN HELPERS
# ============================================================================

def hash_password(password: str, salt: str = None) -> str:
    if not salt:
        salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120000)
    return f"{salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    if "$" not in stored_hash:
        return False
    salt, _ = stored_hash.split("$", 1)
    return hmac.compare_digest(hash_password(password, salt), stored_hash)


def create_token(user_id: int, email: str) -> str:
    payload = f"{user_id}:{email}"
    sig = hmac.new(SECRET_KEY.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}:{sig}"


def verify_token(token: str):
    if not token or token.count(":") < 2:
        return None
    parts = token.rsplit(":", 1)
    payload, sig = parts[0], parts[1]
    expected = hmac.new(SECRET_KEY.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        return None
    uid_str, _ = payload.split(":", 1)
    try:
        return int(uid_str)
    except ValueError:
        return None


# ============================================================================
# COURT CALIBRATION & VIDEO CLIP PIPELINE HELPERS
# ============================================================================

PIPELINE_LOCK = threading.Lock()
PIPELINE_COND = threading.Condition(PIPELINE_LOCK)
PIPELINE_RESULTS = {}
PIPELINE_QUEUE = deque()
_ACTIVE_JOB_CLIP = None
_QUEUE_WORKER_THREAD = None
MAX_QUEUED_JOBS = 16
XRAY_SLOT = threading.BoundedSemaphore(4)
PIPELINE_STATUS = {
    "running": False,
    "queued": False,
    "queue_position": 0,
    "clip": None,
    "progress_pct": 0,
    "current_frame": 0,
    "total_frames": 0,
    "status": "idle",
    "result": None,
    "error": None,
}


def _prune_pipeline_results_locked():
    """Keep completed job history bounded without ever dropping active or queued jobs."""
    if len(PIPELINE_RESULTS) <= 100:
        return
    removable = [k for k, v in PIPELINE_RESULTS.items() if not v.get("running")]
    for key in removable[: max(0, len(PIPELINE_RESULTS) - 100)]:
        PIPELINE_RESULTS.pop(key, None)


def _update_job_status(clip: str, **updates):
    """Update isolated per-clip status and mirror the active job to PIPELINE_STATUS."""
    with PIPELINE_LOCK:
        prev = PIPELINE_RESULTS.get(clip) or {
            "running": True,
            "queued": False,
            "queue_position": 0,
            "clip": clip,
            "progress_pct": 0,
            "current_frame": 0,
            "total_frames": 0,
            "status": "Starting...",
            "result": None,
            "error": None,
        }
        entry = {**prev, **updates, "clip": clip}
        PIPELINE_RESULTS[clip] = entry
        if _ACTIVE_JOB_CLIP in (None, clip):
            PIPELINE_STATUS.update(entry)
        _prune_pipeline_results_locked()


def _refresh_queue_positions_locked():
    for pos, (q_clip, _, _) in enumerate(PIPELINE_QUEUE, start=1):
        entry = PIPELINE_RESULTS.get(q_clip)
        if entry is not None:
            entry.update(
                running=True,
                queued=True,
                queue_position=pos,
                progress_pct=2,
                status=f"Queued (#{pos} in line) — waiting for current analysis to finish...",
            )


def _queue_worker_loop():
    global _ACTIVE_JOB_CLIP
    while True:
        with PIPELINE_COND:
            while not PIPELINE_QUEUE:
                _ACTIVE_JOB_CLIP = None
                PIPELINE_STATUS["running"] = False
                PIPELINE_STATUS["queued"] = False
                PIPELINE_STATUS["queue_position"] = 0
                PIPELINE_COND.wait()
            clip, fn, args = PIPELINE_QUEUE.popleft()
            _ACTIVE_JOB_CLIP = clip
            entry = PIPELINE_RESULTS.get(clip)
            if entry is not None:
                entry.update(running=True, queued=False, queue_position=0)
                PIPELINE_STATUS.update(entry)
            _refresh_queue_positions_locked()
        try:
            fn(*args)
        except Exception as exc:
            _update_job_status(clip, running=False, queued=False, queue_position=0,
                               progress_pct=0, status="error", result=None, error=str(exc))
        finally:
            with PIPELINE_COND:
                entry = PIPELINE_RESULTS.get(clip)
                if entry is not None and entry.get("running"):
                    entry.update(running=False, queued=False, queue_position=0)
                if _ACTIVE_JOB_CLIP == clip:
                    if entry is not None:
                        PIPELINE_STATUS.update(entry)
                    _ACTIVE_JOB_CLIP = None
                _prune_pipeline_results_locked()


def _ensure_queue_worker_locked():
    global _QUEUE_WORKER_THREAD
    if _QUEUE_WORKER_THREAD is None or not _QUEUE_WORKER_THREAD.is_alive():
        _QUEUE_WORKER_THREAD = threading.Thread(target=_queue_worker_loop, name="pickviz-job-queue", daemon=True)
        _QUEUE_WORKER_THREAD.start()


def _enqueue_pipeline_job(clip: str, fn, args, *, initial_status: str, initial_pct: int = 0):
    """Queue a perception or re-render job on the single FIFO worker (multi-user safe)."""
    with PIPELINE_COND:
        if clip == _ACTIVE_JOB_CLIP or any(q_clip == clip for q_clip, _, _ in PIPELINE_QUEUE):
            return False, 409, {
                "ok": False,
                "error": f"'{clip}' is already queued or being analyzed. Please wait for it to finish.",
                "status": dict(PIPELINE_RESULTS.get(clip) or PIPELINE_STATUS),
            }
        if len(PIPELINE_QUEUE) >= MAX_QUEUED_JOBS:
            return False, 429, {
                "ok": False,
                "error": "The analysis queue is currently full. Please retry in a minute.",
            }
        is_queued = (_ACTIVE_JOB_CLIP is not None) or bool(PIPELINE_QUEUE)
        queue_pos = len(PIPELINE_QUEUE) + 1 if is_queued else 0
        entry = {
            "running": True,
            "queued": is_queued,
            "queue_position": queue_pos,
            "clip": clip,
            "progress_pct": 2 if is_queued else initial_pct,
            "current_frame": 0,
            "total_frames": 0,
            "status": (f"Queued (#{queue_pos} in line) — waiting for current analysis to finish..."
                       if is_queued else initial_status),
            "result": None,
            "error": None,
        }
        PIPELINE_RESULTS[clip] = entry
        if not is_queued:
            PIPELINE_STATUS.update(entry)
        PIPELINE_QUEUE.append((clip, fn, args))
        _ensure_queue_worker_locked()
        PIPELINE_COND.notify()
        return True, 202, {"ok": True, "clip": clip, "queued": is_queued, "queue_position": queue_pos}


def assess_clip_framing(clip_path: str, corners_px, meta: dict, calibrator: CourtCalibrator) -> dict:
    """Fast (<100 ms) pre-flight check for camera steadiness, court visibility, and resolution."""
    warnings = []
    tips = []
    w = int((meta or {}).get("width") or 0)
    h = int((meta or {}).get("height") or 0)

    corners_in_frame = True
    if corners_px and len(corners_px) == 4 and w > 0 and h > 0:
        corners_in_frame = all(0 <= x < w and 0 <= y < h for x, y in corners_px)
        if not corners_in_frame:
            warnings.append(
                "A suggested court corner is outside the frame. If all four corners are visible, adjust the pins. "
                "If the court is cropped, upload a wider clip with both baselines and both sidelines visible throughout."
            )

    if not calibrator.result.calibrated or calibrator.result.reprojection_rmse_ft > 0.5:
        warnings.append(
            "Suggested court corners have low geometric confidence — drag P1–P4 onto the four outer court corners before running."
        )

    if max(w, h) > 0 and max(w, h) < 720:
        warnings.append(
            "Low video resolution detected — 720p or 1080p footage improves far-court ball detection."
        )

    if (meta or {}).get("is_portrait"):
        tips.append(
            "Portrait video detected — full-resolution ball tracking is enabled, though landscape behind the baseline keeps both sidelines wider in view."
        )

    camera_steady = True
    try:
        cap = cv2.VideoCapture(clip_path)
        if cap.isOpened():
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            step = max(5, min(24, int(round(fps * 0.7))))
            if total >= 8:
                step = min(step, max(2, (total - 1) // 3))
            samples = []
            idx = 0
            target_indices = {0, step, 2 * step, 3 * step}
            max_idx = 3 * step
            while idx <= max_idx and len(samples) < 4:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if idx in target_indices:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    sw = 160
                    sh = max(60, int(round(gray.shape[0] * (sw / max(1, gray.shape[1])))))
                    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
                    samples.append(small)
                idx += 1
            cap.release()
            if len(samples) >= 3:
                large_shifts = 0
                for prev_img, curr_img in zip(samples, samples[1:]):
                    (dx, dy), response = cv2.phaseCorrelate(prev_img, curr_img)
                    shift = float(np.hypot(dx, dy))
                    if response > 0.15 and shift > 7.5:
                        large_shifts += 1
                if large_shifts >= 2:
                    camera_steady = False
                    warnings.append(
                        "Camera movement detected — a steady tripod or fence mount behind the baseline gives much more accurate line calls and scores."
                    )
    except Exception:
        pass

    return {
        "status": "warn" if warnings else "ok",
        "warnings": warnings,
        "tips": tips,
        "camera_steady": camera_steady,
        "corners_in_frame": corners_in_frame,
    }


def get_clip_metadata(clip_path: str) -> dict:
    if not os.path.exists(clip_path):
        return None
    cap = cv2.VideoCapture(clip_path)
    if not cap.isOpened():
        return None
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = total_frames / fps if fps > 0 else 0.0
    cap.release()

    base = os.path.basename(clip_path)
    stem = os.path.splitext(base)[0]
    preview_rel = f"outputs/{stem}_base_preview.mp4"
    if not os.path.exists(os.path.join(ROOT_DIR, preview_rel)):
        if os.path.exists(os.path.join(ROOT_DIR, f"outputs/{stem}.mp4")):
            preview_rel = f"outputs/{stem}.mp4"
        else:
            preview_rel = None

    has_telemetry = any(
        os.path.exists(os.path.join(ROOT_DIR, p))
        for p in (
            f"outputs/{stem}_base_telemetry.json",
            f"output-JSON/{stem}_base_telemetry.json",
            f"data/{stem}_telemetry.json",
            f"data/{stem}_full_telemetry.json",
        )
    )

    saved_calib = CourtCalibrator.load_calibration_for_clip(base)

    return {
        "name": base,
        "stem": stem,
        "video_url": f"/clips/{base}",
        "width": w,
        "height": h,
        "resolution": f"{w}x{h}",
        "aspect_ratio": "9:16_portrait" if h > w else "16:9_landscape",
        "is_portrait": bool(h > w),
        "fps": round(fps, 2),
        "total_frames": total_frames,
        "duration_s": round(duration_s, 2),
        "calibrated": saved_calib is not None,
        "preview_url": f"/{preview_rel}" if preview_rel else None,
        "telemetry_url": f"/outputs/{stem}_base_telemetry.json" if has_telemetry else None,
    }


def extract_frame0_path(clip_name: str) -> str:
    base = os.path.basename(clip_name)
    clip_path = os.path.join(ROOT_DIR, "clips", base)
    if not os.path.exists(clip_path):
        return None
    cache_path = os.path.join(ROOT_DIR, "outputs", f"frame0_{base}.jpg")
    if os.path.exists(cache_path):
        return cache_path

    cap = cv2.VideoCapture(clip_path)
    if not cap.isOpened():
        return None
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return None

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    cv2.imwrite(cache_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return cache_path


def _score_setup(rally_score, serving_team, server_number, score_format):
    """Validate the opening state before queueing or starting any analysis."""
    if (not isinstance(rally_score, list) or len(rally_score) != 2
            or any(type(n) is not int or not 0 <= n <= 2**53 - 1 for n in rally_score)):
        raise ValueError("Enter a non-negative whole number for both team scores.")
    team = {"near": "A", "a": "A", "far": "B", "b": "B"}.get(str(serving_team).strip().lower())
    if team is None:
        raise ValueError("Choose Team A (near) or Team B (far) to serve.")
    fmt = str(score_format).strip().lower()
    if fmt == "sideout":
        fmt = "doubles"
    if fmt not in ("doubles", "singles", "rally"):
        raise ValueError("Choose doubles, singles, or rally scoring.")
    if fmt == "doubles" and str(server_number) not in ("1", "2"):
        raise ValueError("Choose server 1 or 2 for doubles.")
    return list(rally_score), team, int(server_number) if fmt == "doubles" else None, fmt


def _restore_reviewed_result(clip, reviewed_clip):
    """Give a re-upload its own artifacts while preserving the reviewed original."""
    telemetry, saved, revision = clip_score_review.load_review(ROOT_DIR, reviewed_clip)
    if telemetry.get("truncated"):
        raise ValueError("The reviewed output covers only part of the source video.")
    result = clip_score_review.result_for(ROOT_DIR, reviewed_clip, telemetry, saved, revision)
    if clip == reviewed_clip:
        return result

    _, _, reviewed_report, reviewed_video = clip_score_review.paths_for(ROOT_DIR, reviewed_clip)
    source, data, report, video = clip_score_review.paths_for(ROOT_DIR, clip)
    copied = {**saved, "video_path": str(source),
              "manual_reviewed_at_ns": saved.get("manual_reviewed_at_ns", reviewed_report.stat().st_mtime_ns),
              "reused_review_from": saved.get("reused_review_from") or reviewed_clip}
    raw = (json.dumps(copied, indent=2) + "\n").encode()
    with tempfile.TemporaryDirectory(dir=video.parent) as video_stage, tempfile.TemporaryDirectory(dir=data.parent) as data_stage:
        staged_video = Path(video_stage) / video.name
        staged_data = Path(data_stage) / data.name
        staged_report = Path(data_stage) / report.name
        shutil.copyfile(reviewed_video, staged_video)
        staged_data.write_text(json.dumps({**telemetry, "video_path": str(source)}, indent=2), encoding="utf-8")
        staged_report.write_bytes(raw)
        os.replace(staged_video, video)
        os.replace(staged_data, data)
        os.replace(staged_report, report)
    return {**result, "clip": clip, "preview_url": f"/outputs/{video.name}",
            "telemetry_url": f"/output-JSON/{data.name}", "score_review_url": f"/output-JSON/{report.name}",
            "reused_review_from": copied["reused_review_from"],
            "review": {**result["review"], "revision": hashlib.sha256(raw).hexdigest()}}


def _render_progress(clip, start):
    def update(done, total):
        status = (f"Rendering scoreboard · {done} of {total} frames" if done < total
                  else f"Encoding video · {total} frames rendered")
        _update_job_status(
            clip,
            current_frame=done,
            total_frames=total,
            status=status,
            progress_pct=start + (96 - start) * done // total,
        )
    return update


def run_pipeline_worker(
    clip_name: str,
    max_frames: int | None = None,
    multiscale: bool = False,
    rally_score: list = None,
    serving_team: str | None = None,
    server_number: int | None = None,
    score_format: str = "doubles",
    fresh_run: bool = False,
):
    global PIPELINE_STATUS
    from pbbase.rules.basic_scoring import score_clip_rallies
    from pbbase.rules.match_tracker import MatchScoreTracker
    from pbbase.rules.general_scoring import (
        inferred_timeline_events, no_rally_detected, report_score_decisions, serve_landing_reviews,
    )
    from pbbase.rules.score_timeline import apply_score_timeline, sync_multi_rally_two_bounce
    from run_base import verify_and_refine_telemetry

    eff_rally_score, serving_team_ab, srv_num, score_fmt = _score_setup(
        rally_score, serving_team, server_number, score_format,
    )

    base = os.path.basename(clip_name)
    stem = os.path.splitext(base)[0]
    clip_path = os.path.join(ROOT_DIR, "clips", base)
    out_dir = os.path.join(ROOT_DIR, "outputs")
    json_dir = os.path.join(ROOT_DIR, "output-JSON")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(json_dir, exist_ok=True)

    out_json = os.path.join(json_dir, f"{stem}_base_telemetry.json")
    score_report_path = os.path.join(json_dir, f"{stem}_score_review.json")
    out_video = os.path.join(out_dir, f"{stem}.mp4")

    def tracking_progress(done, total):
        # WebM containers can omit the frame count or underestimate it.
        # Report decoded frames even when a percentage is unavailable.
        count = f"{done} of {total}" if total >= done else str(done)
        _update_job_status(
            base,
            current_frame=done,
            total_frames=max(0, total),
            progress_pct=30 + min(35, 35 * done // total) if total > 0 else 30,
            status=f"Stage 2/4: Tracking players and ball · {count} frames",
        )

    t_pipeline_start = time.perf_counter()

    _update_job_status(
        base,
        running=True,
        queued=False,
        queue_position=0,
        current_frame=0,
        total_frames=0,
        progress_pct=10,
        status=f"Stage 1/4: Initializing perception & ball models for {base}...",
        result=None,
        error=None,
    )

    try:
        if not fresh_run and max_frames is None and not multiscale:
            requested_state = {"starting_score": eff_rally_score, "starting_serving_team": serving_team_ab,
                               "starting_server_number": srv_num, "score_format": score_fmt}
            reviewed_clip = matching_review(ROOT_DIR, clip_path, starting_state=requested_state)
            if reviewed_clip is not None:
                try:
                    result = _restore_reviewed_result(base, reviewed_clip)
                except (OSError, AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
                    print(f"[Clip Lab] Could not reuse score review for {reviewed_clip}: {error}")
                else:
                    reused_s = round(time.perf_counter() - t_pipeline_start, 2)
                    if isinstance(result.get("processing_timing"), dict):
                        result["processing_timing"] = {
                            **result["processing_timing"],
                            "reused_review_s": reused_s,
                        }
                    index_upload(ROOT_DIR, base, completed=True)
                    _update_job_status(
                        base,
                        running=False,
                        queued=False,
                        queue_position=0,
                        progress_pct=100,
                        status="completed",
                        current_frame=result["frames_processed"],
                        total_frames=result["frames_processed"],
                        error=None,
                        result=result,
                    )
                    return

        t_init_start = time.perf_counter()
        meta = get_clip_metadata(clip_path)
        saved_corners = CourtCalibrator.load_calibration_for_clip(base)
        pipeline = BasePerceptionPipeline(
            **clip_lab_model_options(
                ROOT_DIR,
                meta["width"] if meta else None,
                meta["height"] if meta else None,
            ),
            multiscale=multiscale,
            device=os.environ.get("PICKVIZ_DEVICE", "auto"),
            ball_backend=os.environ.get("PICKVIZ_BALL_BACKEND", "pytorch"),
            player_backend=os.environ.get("PICKVIZ_PLAYER_BACKEND", "pytorch"),
            render_minimap=True,
        )
        if fresh_run:
            # Detectors belong to this job. The loaded model weights stay warm.
            pipeline.player_detector.use_detection_cache = False
            pipeline.ball_detector.use_detection_cache = False
        t_init_s = time.perf_counter() - t_init_start

        _update_job_status(
            base,
            progress_pct=30,
            status=f"Stage 2/4: Tracking players, ball and bounces for {base}...",
        )

        summary = pipeline.process_video(
            video_path=clip_path,
            max_frames=max_frames,
            out_json=out_json,
            out_preview=None,
            court_corners=saved_corners,
            on_tracking_progress=tracking_progress,
        )

        _update_job_status(
            base,
            current_frame=summary["total_frames_processed"],
            total_frames=summary["total_frames_processed"],
            progress_pct=68,
            status="Stage 3/4 · Checking rallies and updating the score…",
        )

        t_scoring_start = time.perf_counter()
        with open(out_json, "r", encoding="utf-8") as f:
            telem = json.load(f)
        rule_res = MatchScoreTracker().analyze_clip_telemetry(
            telem, assume_serve_start=None, initial_serving_team=serving_team_ab, enable_nvz_faults=False
        )
        telem, rule_res, verify_report = verify_and_refine_telemetry(telem, rule_res)
        if verify_report.get("refined"):
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(telem, f, indent=2)

        from pbbase.rules.multipass_analyzer import MultiPassRallyAnalyzer

        multipass = MultiPassRallyAnalyzer().analyze(
            telem,
            video_path=clip_path,
            automatic_doubles=score_fmt == "doubles",
            starting_state_known=True,
            starting_serving_team=serving_team_ab,
            ball_detector=getattr(pipeline, "ball_detector", None),
            apply_website_predictions=True,
        )
        decisions = multipass["decisions"]

        opening_serve_ok = any(
            not r.get("debug_only") and (r.get("serve_landing") or {}).get("opening_supported")
            for r in serve_landing_reviews(telem)
        )
        rule_res = MatchScoreTracker().analyze_clip_telemetry(
            telem, assume_serve_start=opening_serve_ok, initial_serving_team=serving_team_ab, enable_nvz_faults=False
        )
        frame_rules = rule_res["frame_rules"]
        for rule in frame_rules:
            rule["two_bounce_verified"] = bool(rule_res.get("serve_verifiable"))

        events = inferred_timeline_events(decisions)
        suggestions = report_score_decisions(decisions)

        audit = apply_score_timeline(
            frame_rules,
            eff_rally_score,
            serving_team_ab,
            srv_num,
            score_fmt,
            events,
            highlight_frames=max(1, int(round(float(telem.get("fps") or 30) * 2))),
            no_rally=not events and no_rally_detected(telem),
            allow_server_calibration=False, use_serve_positions=True,
        )
        sync_multi_rally_two_bounce(frame_rules, telem.get("bounces", []), audit)

        # Keep the 12-state lifecycle timeline aligned with rallies resolved via next-serve
        # formation transitions so resolved points transition cleanly to DEAD_BALL instead of CHECK.
        from pbbase.rules.rally_state_machine import build_rally_state_timeline
        resolved_by_frame = {
            int(ev["frame_idx"]): ev for ev in audit
            if ev.get("winner_team") in ("A", "B") or ev.get("state") == "RALLY_REPLAY_LET"
        }
        state_decisions = [
            ({**d, "winner_team": resolved_by_frame[int(d["frame_idx"])].get("winner_team") or d.get("winner_team")}
             if int(d.get("frame_idx", -1)) in resolved_by_frame else d)
            for d in decisions
        ]
        rally_state_transitions = build_rally_state_timeline(
            telem, state_decisions, fps=float(telem.get("effective_fps") or telem.get("fps") or 30.0)
        )["transitions"]
        rally_contacts = rally_contact_timelines(telem, decisions)
        t_scoring_s = time.perf_counter() - t_scoring_start

        _update_job_status(
            base,
            progress_pct=82,
            status="Stage 4/4: Rendering broadcast scoreboard, 2D minimap & bounce FX...",
        )

        t_render_start = time.perf_counter()
        clip_score_review.apply_play_states(frame_rules, rally_state_transitions)
        display = clip_score_review.with_replayed_bounces(telem, {"events": audit, "suggested_outcomes": suggestions})
        clip_score_review.render_telemetry_video(clip_path, out_video, display, frame_rules,
                                                 on_progress=_render_progress(base, 82))
        t_render_s = time.perf_counter() - t_render_start
        t_total_s = time.perf_counter() - t_pipeline_start

        bench = summary.get("benchmark_summary") or {}
        stage_totals = bench.get("stage_totals_s") or {}
        stage_ms = bench.get("stage_latencies_ms") or {}
        frames_done = int(summary.get("total_frames_processed") or len(telem.get("telemetry_stream") or []))
        ball_total_s = float(stage_totals.get("ball_s", 0.0)) + float(stage_totals.get("continuity_s", 0.0))
        bounce_3d_s = float(stage_totals.get("bounce_s", 0.0)) + float(stage_totals.get("reconstruction_3d_s", 0.0))
        processing_timing = {
            "total_s": round(t_total_s, 2),
            "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "clip_duration_s": round(float(meta["duration_s"]), 2) if meta and meta.get("duration_s") else None,
            "frames_processed": frames_done,
            "processing_fps": round(frames_done / max(0.001, t_total_s), 2),
            "inference_device": summary.get("inference_device"),
            "fresh_run": fresh_run,
            "detection_cache_hits": sum(getattr(getattr(pipeline, name, None), "cache_hits", 0)
                                        for name in ("player_detector", "ball_detector")),
            "stages": {
                "model_init_s": round(t_init_s, 2),
                "court_s": round(float(stage_totals.get("court_s", 0.0)), 2),
                "players_s": round(float(stage_totals.get("players_s", 0.0)), 2),
                "ball_s": round(ball_total_s, 2),
                "bounce_3d_s": round(bounce_3d_s, 2),
                "scoring_s": round(t_scoring_s, 2),
                "render_s": round(t_render_s, 2),
            },
            "ms_per_frame": {
                "players": stage_ms.get("player_ms"),
                "ball": stage_ms.get("ball_ms"),
                "court": stage_ms.get("court_ms"),
            },
        }

        with open(score_report_path, "w", encoding="utf-8") as dst:
            json.dump({
                "video_path": clip_path,
                "score_format": score_fmt,
                "starting_score": eff_rally_score,
                "starting_serving_team": serving_team_ab,
                "starting_server_number": srv_num,
                "events": audit,
                "score_source": "rally_events",
                "score_review_version": 2,
                "court_view_version": clip_score_review.COURT_VIEW_VERSION,
                "timeline_frames": len(frame_rules),
                "max_frames": summary["max_frames"],
                "truncated": summary["truncated"],
                "suggested_outcome": suggestions[0] if suggestions else None,
                "suggested_outcomes": suggestions,
                "rally_contacts": rally_contacts,
                "rally_state_transitions": rally_state_transitions,
                "multipass_diagnostics": multipass["diagnostics"],
                "inference_device": summary.get("inference_device"),
                "processing_timing": processing_timing,
            }, dst, indent=2)

        index_upload(ROOT_DIR, base, completed=True)

        nvz_sum = rule_res.get("nvz_summary", {})
        raw = Path(score_report_path).read_bytes()
        result = clip_score_review.result_for(ROOT_DIR, base, telem, json.loads(raw),
                                               hashlib.sha256(raw).hexdigest(), frame_rules)

        _update_job_status(
            base,
            running=False,
            queued=False,
            queue_position=0,
            progress_pct=100,
            status="completed",
            result={
                **result,
                "max_frames": summary["max_frames"],
                "truncated": summary["truncated"],
                "processing_fps": summary["processing_fps"],
                "ball_detect_pct": summary["ball_detection_rate_pct"],
                "mean_players": summary["mean_players_per_frame"],
                "court_rmse_ft": summary["court_reprojection_rmse_ft"],
                "nvz_fault": bool(nvz_sum.get("fault_detected")),
                "suggested_outcome": suggestions[0] if suggestions else None,
                "suggested_outcomes": suggestions,
                "inference_device": summary.get("inference_device"),
            },
            error=None,
        )
    except Exception as e:
        _update_job_status(
            base,
            running=False,
            queued=False,
            queue_position=0,
            progress_pct=0,
            status="error",
            result=None,
            error=str(e),
        )


# ============================================================================
# HTTP SERVER & API ROUTER
# ============================================================================

COACH_ANALYZE_SEMAPHORE = threading.BoundedSemaphore(1)
_MOUNTED_DIRS = {
    "/outputs/": os.path.realpath(os.path.join(ROOT_DIR, "outputs")),
    "/output-JSON/": os.path.realpath(os.path.join(ROOT_DIR, "output-JSON")),
    "/results/": os.path.realpath(os.path.join(ROOT_DIR, "results")),
    "/clips/": os.path.realpath(os.path.join(ROOT_DIR, "clips")),
    "/LOGO/": os.path.realpath(os.path.join(ROOT_DIR, "LOGO")),
    "/simple/": os.path.realpath(os.path.join(ROOT_DIR, "frontend_simple")),
}
_SAFE_TELEMETRY_ROOTS = (
    os.path.realpath(os.path.join(ROOT_DIR, "outputs")),
    os.path.realpath(os.path.join(ROOT_DIR, "output-JSON")),
    os.path.realpath(os.path.join(ROOT_DIR, "data")),
)
_REAL_FRONTEND_DIR = os.path.realpath(FRONTEND_DIR)


def rerender_score_worker(clip, telem, saved, state, frames, audit, changes=()):
    _update_job_status(
        clip,
        running=True,
        queued=False,
        queue_position=0,
        progress_pct=25,
        status="Re-rendering scoreboard from saved telemetry…",
        result=None,
        error=None,
    )
    try:
        saved = {**saved, "manual_reviewed_at_ns": time.time_ns()}
        saved.pop("reused_review_from", None)
        result = clip_score_review.rerender_review(ROOT_DIR, clip, telem, saved, state, frames, audit,
                                                  on_progress=_render_progress(clip, 25), changes=changes)
        index_upload(ROOT_DIR, clip, completed=True)
    except Exception as exc:
        updates = {"status": "error", "error": str(exc), "result": None, "progress_pct": 0}
    else:
        updates = {"status": "completed", "error": None, "result": result, "progress_pct": 100}
    _update_job_status(clip, running=False, queued=False, queue_position=0, **updates)


def _is_within(path: str, allowed_roots) -> bool:
    real = os.path.realpath(path)
    for root in allowed_roots:
        try:
            if os.path.commonpath([real, root]) == root:
                return True
        except ValueError:
            continue
    return False


class ReusableTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True


class TournamentUIRequestHandler(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path):
        parsed = urllib.parse.unquote(urllib.parse.urlparse(path).path)
        not_found = os.path.join(_REAL_FRONTEND_DIR, "__not_found__")

        for prefix, mount_root in _MOUNTED_DIRS.items():
            if parsed.startswith(prefix):
                sub = parsed[len(prefix):]
                if prefix == "/simple/" and (not sub or sub.endswith("/")):
                    sub = f"{sub}index.html"
                target = os.path.normpath(os.path.join(mount_root, sub))
                allowed = _SAFE_TELEMETRY_ROOTS if prefix == "/outputs/" else (mount_root,)
                if not _is_within(target, allowed):
                    return not_found
                if not os.path.exists(target) and prefix == "/outputs/":
                    fname = os.path.basename(target)
                    if fname.endswith("_base_preview.mp4"):
                        stem = fname[: -len("_base_preview.mp4")]
                        alt = os.path.normpath(os.path.join(mount_root, f"{stem}.mp4"))
                        if _is_within(alt, (mount_root,)) and os.path.exists(alt):
                            return alt
                    elif fname.endswith("_base_telemetry.json"):
                        stem = fname[: -len("_base_telemetry.json")]
                        alt_out_json = os.path.normpath(os.path.join(ROOT_DIR, "output-JSON", fname))
                        if _is_within(alt_out_json, _SAFE_TELEMETRY_ROOTS) and os.path.exists(alt_out_json):
                            return alt_out_json
                        for cand in (f"{stem}_telemetry.json", f"{stem}_full_telemetry.json"):
                            alt = os.path.normpath(os.path.join(ROOT_DIR, "data", cand))
                            if _is_within(alt, _SAFE_TELEMETRY_ROOTS) and os.path.exists(alt):
                                return alt
                return target

        rel = parsed.lstrip("/")
        if not rel:
            rel = "index.html"
        target = os.path.normpath(os.path.join(_REAL_FRONTEND_DIR, rel))
        if not _is_within(target, (_REAL_FRONTEND_DIR,)):
            return not_found
        return target

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Filename, X-Auto-Run, X-Stroke, X-View, X-Hand")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def do_HEAD(self):
        filepath = self.translate_path(self.path)
        if os.path.isfile(filepath) and filepath.lower().endswith((".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv")):
            file_size = os.path.getsize(filepath)
            mime_type, _ = mimetypes.guess_type(filepath)
            self.send_response(200)
            self.send_header("Content-Type", mime_type or "video/mp4")
            self.send_header("Content-Length", str(file_size))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            return
        return super().do_HEAD()

    def send_json(self, status_code: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def get_current_user(self, db):
        auth = self.headers.get("Authorization", "")
        token = auth.replace("Bearer ", "").strip() if auth.startswith("Bearer ") else ""
        uid = verify_token(token)
        if not uid:
            return None
        return db.query(User).filter(User.id == uid).first()

    def send_file_with_range(self, filepath):
        if not os.path.isfile(filepath):
            self.send_error(404, "File not found")
            return

        file_size = os.path.getsize(filepath)
        mime_type, _ = mimetypes.guess_type(filepath)
        if not mime_type:
            mime_type = "application/octet-stream"

        range_header = self.headers.get("Range")
        if not range_header or not range_header.startswith("bytes="):
            self.send_response(200)
            self.send_header("Content-Type", mime_type)
            self.send_header("Content-Length", str(file_size))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            with open(filepath, "rb") as f:
                shutil.copyfileobj(f, self.wfile)
            return

        # Parse byte range e.g. "bytes=0-1024", "bytes=1000-", or suffix "bytes=-500"
        range_spec = range_header.split("bytes=", 1)[1].split(",", 1)[0].strip()
        if "-" not in range_spec or file_size <= 0:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{file_size}")
            self.end_headers()
            return

        start_str, end_str = range_spec.split("-", 1)
        try:
            if not start_str and end_str:
                suffix_len = int(end_str)
                if suffix_len <= 0:
                    raise ValueError("Invalid suffix length")
                start = max(0, file_size - suffix_len)
                end = file_size - 1
            else:
                start = int(start_str)
                end = int(end_str) if end_str else file_size - 1
                end = min(end, file_size - 1)
        except ValueError:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{file_size}")
            self.end_headers()
            return

        if start < 0 or start >= file_size or start > end:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{file_size}")
            self.end_headers()
            return

        content_length = (end - start) + 1
        self.send_response(206)
        self.send_header("Content-Type", mime_type)
        self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.send_header("Content-Length", str(content_length))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()

        with open(filepath, "rb") as f:
            f.seek(start)
            bytes_left = content_length
            chunk_size = 64 * 1024
            while bytes_left > 0:
                to_read = min(bytes_left, chunk_size)
                chunk = f.read(to_read)
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    break
                bytes_left -= len(chunk)

    def do_GET(self):
        url_obj = urllib.parse.urlparse(self.path)
        parsed = url_obj.path
        query_params = urllib.parse.parse_qs(url_obj.query)

        if parsed == "/simple":
            self.send_response(301)
            self.send_header("Location", "/simple/")
            self.end_headers()
            return

        if parsed == "/api/score-review":
            clip = query_params.get("clip", [None])[0]
            if clip is None:
                root = Path(ROOT_DIR)
                clips = [
                    path.name for path in sorted((root / "clips").iterdir()) if path.is_file()
                    and path.suffix.lower() in {".mp4", ".mov", ".webm", ".avi", ".mkv", ".m4v"}
                    and all((root / "output-JSON" / f"{path.stem}_{suffix}.json").is_file()
                            for suffix in ("base_telemetry", "score_review"))
                ]
                return self.send_json(200, {"ok": True, "clips": clips})
            try:
                telem, saved, revision = clip_score_review.load_review(ROOT_DIR, clip)
                return self.send_json(200, {"ok": True, "result":
                    clip_score_review.result_for(ROOT_DIR, clip, telem, saved, revision)})
            except FileNotFoundError as exc:
                return self.send_json(404, {"ok": False, "error": str(exc)})
            except (ValueError, KeyError, IndexError) as exc:
                return self.send_json(400, {"ok": False, "error": str(exc)})

        if parsed == "/api/clips":
            clips_dir = os.path.join(ROOT_DIR, "clips")
            clips_list = []
            if os.path.exists(clips_dir):
                for f in sorted(os.listdir(clips_dir)):
                    if f.lower().endswith((".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv")):
                        meta = get_clip_metadata(os.path.join(clips_dir, f))
                        if meta:
                            clips_list.append(meta)
            return self.send_json(200, {"ok": True, "clips": clips_list})

        if parsed == "/api/frame0":
            clip_name = query_params.get("clip", ["match1.mp4"])[0]
            cache_path = extract_frame0_path(clip_name)
            if not cache_path or not os.path.exists(cache_path):
                return self.send_json(404, {"ok": False, "error": f"Could not extract frame0 for clip {clip_name}"})
            return self.send_file_with_range(cache_path)

        if parsed == "/api/court-calibration":
            clip_name = query_params.get("clip", ["match1.mp4"])[0]
            base = os.path.basename(clip_name)
            clip_path = os.path.join(ROOT_DIR, "clips", base)
            meta = get_clip_metadata(clip_path)
            if not meta:
                return self.send_json(404, {"ok": False, "error": f"Clip '{base}' not found in clips/"})

            w, h = meta["width"], meta["height"]
            saved = CourtCalibrator.load_calibration_for_clip(base)
            if saved:
                corners = saved
                is_saved = True
            else:
                corners = CourtCalibrator.get_recommended_corners(w, h, clip_name=base)
                f0_path = extract_frame0_path(base)
                if f0_path and os.path.exists(f0_path):
                    f0_img = cv2.imread(f0_path)
                    if f0_img is not None:
                        corners = CourtCalibrator.refine_corners_with_court_lines(f0_img, corners)
                is_saved = False

            calibrator = CourtCalibrator(corners)
            preflight = assess_clip_framing(clip_path, corners, meta, calibrator)
            return self.send_json(200, {
                "ok": True,
                "clip": base,
                "resolution": [w, h],
                "aspect_ratio": meta["aspect_ratio"],
                "is_portrait": meta["is_portrait"],
                "is_saved": is_saved,
                "corners_px": corners,
                "rmse_ft": round(calibrator.result.reprojection_rmse_ft, 4),
                "preflight": preflight,
                "court_dimensions": {
                    "width_ft": 20.0,
                    "length_ft": 44.0,
                    "net_y_ft": 22.0,
                    "nvz_depth_ft": 7.0,
                },
                "homography": calibrator.result.homography.tolist() if calibrator.result.homography is not None else None,
            })

        if parsed == "/api/pipeline-status":
            clip = query_params.get("clip", [None])[0]
            with PIPELINE_LOCK:
                if clip:
                    status = PIPELINE_RESULTS.get(clip)
                    if status is None and PIPELINE_STATUS.get("clip") == clip:
                        status = PIPELINE_STATUS
                else:
                    status = PIPELINE_STATUS
                if status is None:
                    return self.send_json(404, {"ok": False, "error": "Analysis not found."})
                return self.send_json(200, {"ok": True, **dict(status)})

        if parsed == "/api/db-status":
            with SessionLocal() as db:
                total_users = db.query(User).count()
            return self.send_json(200, {
                "ok": True,
                "engine": DB_BACKEND_NAME,
                "host": DB_HOST_INFO,
                "registered_users": total_users,
                "plans": SUBSCRIPTION_QUOTAS,
            })

        if parsed == "/api/auth/me":
            with SessionLocal() as db:
                user = self.get_current_user(db)
                if not user:
                    return self.send_json(401, {"ok": False, "error": "Not authenticated"})
                return self.send_json(200, {"ok": True, "user": user.to_dict()})

        if parsed == "/api/coach/sample":
            try:
                sample_report_path = os.path.join(ROOT_DIR, "outputs", "forehand1_coach_report.json")
                sample_preview_path = os.path.join(ROOT_DIR, "outputs", "forehand1_coach_preview.mp4")
                sample_clip_path = os.path.join(ROOT_DIR, "clips", "forehand1.mp4")
                if os.path.exists(sample_report_path) and os.path.exists(sample_preview_path):
                    with open(sample_report_path, "r", encoding="utf-8") as fp:
                        report = json.load(fp)
                    if "contact" in report and os.path.exists(sample_report_path):
                        return self.send_json(200, {
                            "ok": True,
                            "report": report,
                            "preview_url": "/outputs/forehand1_coach_preview.mp4",
                            "raw_clip_url": "/clips/forehand1.mp4",
                            "report_url": "/outputs/forehand1_coach_report.json",
                        })
                if os.path.exists(sample_clip_path):
                    from run_coach import analyze_stroke_clip
                    res = analyze_stroke_clip(
                        clip_path=sample_clip_path,
                        stroke="forehand",
                        view="side",
                        hand="right",
                        out_dir=os.path.join(ROOT_DIR, "outputs"),
                        preview=True,
                        use_ball_detector=False,
                    )
                    return self.send_json(200, {
                        "ok": True,
                        "report": res["report"],
                        "preview_url": "/outputs/forehand1_coach_preview.mp4",
                        "raw_clip_url": "/clips/forehand1.mp4",
                        "report_url": "/outputs/forehand1_coach_report.json",
                    })
                return self.send_json(404, {"ok": False, "error": "Sample stroke clip not found."})
            except Exception as exc:
                print(f"Sample stroke load failed: {exc}", file=sys.stderr)
                return self.send_json(500, {"ok": False, "error": "Failed to load sample stroke report."})

        # Intercept video and static file range requests
        filepath = self.translate_path(self.path)
        if os.path.isfile(filepath):
            if filepath.lower().endswith((".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv", ".jpg", ".jpeg", ".png", ".gif")):
                return self.send_file_with_range(filepath)

        return super().do_GET()

    def _run_xray(self):
        # Read-only second pass. Never replace the primary job's result or timer.
        origin = self.headers.get("Origin")
        if origin and urllib.parse.urlparse(origin).netloc != self.headers.get("Host"):
            return self.send_json(403, {"ok": False, "error": "Open Clip Lab to run X-ray."})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "application/json" or not 0 < length <= 4096:
                raise ValueError
            data = self.read_json_body()
            if not isinstance(data, dict) or not isinstance(data.get("clip"), str) or not data.get("revision"):
                raise ValueError
        except ValueError:
            return self.send_json(400, {"ok": False, "error": "Select a completed clip review."})
        clip = data["clip"]
        with PIPELINE_LOCK:
            running = PIPELINE_RESULTS.get(clip, {}).get("running")
        if running:
            return self.send_json(409, {"ok": False, "error": "Wait for the clip analysis to finish."})
        if not XRAY_SLOT.acquire(blocking=False):
            return self.send_json(429, {"ok": False, "error": "Another X-ray is running. Try again shortly."})
        try:
            start = time.perf_counter()
            telem, saved, revision = clip_score_review.load_review(ROOT_DIR, clip)
            if revision != data["revision"]:
                return self.send_json(409, {"ok": False, "error": "This review changed. Reopen it to run X-ray."})
            result = clip_score_review.xray_for(ROOT_DIR, clip, telem, saved)
            result["xray_time_ms"] = round((time.perf_counter() - start) * 1000, 2)
        except FileNotFoundError as exc:
            return self.send_json(404, {"ok": False, "error": str(exc)})
        except (ValueError, KeyError, IndexError, TypeError):
            return self.send_json(400, {"ok": False, "error": "This clip has incomplete tracking data. Retrack it to run X-ray."})
        finally:
            XRAY_SLOT.release()
        return self.send_json(200, {"ok": True, "result": result})

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path).path
        if parsed == "/api/clip-xray":
            return self._run_xray()
        if parsed in ("/api/score-review", "/api/score-review-preview"):
            preview = parsed == "/api/score-review-preview"
            origin = self.headers.get("Origin")
            if origin and urllib.parse.urlparse(origin).netloc != self.headers.get("Host"):
                return self.send_json(403, {"ok": False, "error": "Open Clip Lab to save a score correction."})
            if self.headers.get_content_type() != "application/json":
                return self.send_json(400, {"ok": False, "error": "Expected a JSON score review."})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 2_000_000:
                    raise ValueError("Invalid score review size.")
                data = self.read_json_body()
                if not isinstance(data, dict):
                    raise ValueError("Expected a score review object.")
            except ValueError as exc:
                return self.send_json(400, {"ok": False, "error": str(exc)})
            try:
                clip = data.get("clip")
                telem, saved, revision = clip_score_review.load_review(ROOT_DIR, clip)
                if revision != data.get("revision"):
                    return self.send_json(409, {"ok": False, "error": "The saved review changed. Reopen it before saving."})
                state = data.get("starting_state")
                if not isinstance(state, dict) or set(state) != set(clip_score_review.starting_state(saved)):
                    raise ValueError("Provide the starting score, format, and serve.")
                stream = telem["telemetry_stream"]
                events = clip_score_review.normalize_events(data.get("events"), saved,
                                                            stream[0]["frame_idx"], stream[-1]["frame_idx"])
                if preview:
                    final = clip_score_review.preview_score(state, events, stream[-1]["frame_idx"])
                    return self.send_json(200, {"ok": True, "final": {
                        key: final[key] for key in ("score_call", "score_unverified", "serving_team")
                    }})
                frames, audit = clip_score_review.review_frames(telem, state, events)
                changes = changes_for_save(saved, clip_score_review.editable_events(saved), events, data["events"])
            except FileNotFoundError as exc:
                return self.send_json(404, {"ok": False, "error": str(exc)})
            except (ValueError, KeyError, IndexError) as exc:
                return self.send_json(400, {"ok": False, "error": str(exc)})
            accepted, code, payload = _enqueue_pipeline_job(
                clip,
                rerender_score_worker,
                (clip, telem, saved, state, frames, audit, changes),
                initial_status="Re-rendering scoreboard from saved telemetry…",
                initial_pct=25,
            )
            return self.send_json(code, payload)

        if parsed == "/api/clips/upload":
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self.send_json(400, {"ok": False, "error": "Invalid upload size."})
            if length <= 0 or length > 100_000_000:
                return self.send_json(413, {"ok": False, "error": "Choose a video up to 100 MB."})
            decoded_fname = urllib.parse.unquote(self.headers.get("X-Filename", "") or "")
            ext = os.path.splitext(decoded_fname)[1].lower()
            if ext not in (".mp4", ".webm", ".mov"):
                return self.send_json(400, {"ok": False, "error": "Choose an MP4, MOV, or WebM video."})
            token = secrets.token_hex(12)
            base = f"upload_{token}{ext}"
            path = os.path.join(ROOT_DIR, "clips", base)
            converted_path = None
            ingest_info = None
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                remaining = length
                with open(path, "wb") as video:
                    while remaining:
                        chunk = self.rfile.read(min(remaining, 1024 * 1024))
                        if not chunk:
                            raise ValueError("Upload was interrupted. Please try again.")
                        video.write(chunk)
                        remaining -= len(chunk)
                if ext == ".webm":
                    mp4_base = f"upload_{token}.mp4"
                    mp4_path = os.path.join(ROOT_DIR, "clips", mp4_base)
                    ingest_info = convert_webm_to_mp4(path, mp4_path)
                    if ingest_info is not None and os.path.exists(mp4_path):
                        converted_path = mp4_path
                        try:
                            os.remove(path)
                        except OSError:
                            pass
                        base = mp4_base
                        path = mp4_path
                meta = get_clip_metadata(path)
                if not meta:
                    raise ValueError("We could not read that video. Please try another file.")
                extract_frame0_path(base)
                index_upload(ROOT_DIR, base, original_name=decoded_fname)
                extra = {
                    "metadata": meta,
                    "converted_from_webm": bool(ingest_info),
                    "ingest": ingest_info,
                    "quality_warning": ingest_info.get("warning") if ingest_info else None,
                }
                # Upload only stages a clip. The launch endpoint requires a complete opening score.
                return self.send_json(201, {"ok": True, "clip": base, "staged_only": True, **extra})
            except Exception as exc:
                for cleanup in (path, converted_path):
                    if cleanup and os.path.exists(cleanup):
                        try:
                            os.remove(cleanup)
                        except OSError:
                            pass
                return self.send_json(400, {"ok": False, "error": str(exc)})

        if parsed == "/api/coach/analyze":
            acquired = COACH_ANALYZE_SEMAPHORE.acquire(blocking=False)
            if not acquired:
                return self.send_json(429, {"ok": False, "error": "Another stroke analysis is currently running. Please retry in a few seconds."})
            try:
                import tempfile
                from pathlib import Path
                from run_coach import analyze_stroke_clip, CoachInputError
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    return self.send_json(400, {"ok": False, "error": "Invalid Content-Length header."})
                if length <= 0 or length > 100_000_000:
                    return self.send_json(413, {"ok": False, "error": "Choose a video smaller than 100 MB."})
                stroke = (self.headers.get("X-Stroke", "forehand") or "forehand").strip().lower()
                view = (self.headers.get("X-View", "side") or "side").strip().lower()
                hand = (self.headers.get("X-Hand", "right") or "right").strip().lower()
                decoded_name = urllib.parse.unquote(self.headers.get("X-Filename", "uploaded_stroke.mp4") or "uploaded_stroke.mp4")
                raw_name = os.path.basename(decoded_name).replace("\x00", "") or "uploaded_stroke.mp4"
                ext = ".webm" if raw_name.lower().endswith(".webm") else ".mp4"
                if (
                    stroke not in ("forehand", "backhand", "serve", "volley", "dink", "overhead")
                    or view not in ("side", "front45", "back")
                    or hand not in ("right", "left")
                ):
                    raise CoachInputError("Invalid analysis options.")
                run_id = f"upload_{int(time.time())}_{secrets.token_hex(8)}"
                out_dir = os.path.join(ROOT_DIR, "outputs")
                with tempfile.TemporaryDirectory(prefix="stroke-coach-") as directory:
                    clip_file = Path(directory) / f"stroke{ext}"
                    remaining = length
                    with open(clip_file, "wb") as fp:
                        while remaining > 0:
                            chunk = self.rfile.read(min(remaining, 64 * 1024))
                            if not chunk:
                                raise CoachInputError("Upload was interrupted before completion. Please try again.")
                            fp.write(chunk)
                            remaining -= len(chunk)
                    if ext == ".webm":
                        mp4_file = Path(directory) / "stroke.mp4"
                        if convert_webm_to_mp4(str(clip_file), str(mp4_file)):
                            clip_file = mp4_file
                    res = analyze_stroke_clip(
                        clip_path=str(clip_file),
                        stroke=stroke,
                        view=view,
                        hand=hand,
                        out_dir=out_dir,
                        preview=True,
                        use_ball_detector=False,
                        output_stem=run_id,
                        display_clip_name=raw_name,
                    )
                    report = res["report"]
                return self.send_json(200, {
                    "ok": True,
                    "report": report,
                    "preview_url": f"/outputs/{run_id}_coach_preview.mp4",
                    "report_url": f"/outputs/{run_id}_coach_report.json",
                })
            except CoachInputError as exc:
                return self.send_json(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                print(f"Stroke analysis failed: {exc}", file=sys.stderr)
                return self.send_json(500, {"ok": False, "error": "Analysis failed. Check the server terminal for details."})
            finally:
                COACH_ANALYZE_SEMAPHORE.release()

        if parsed == "/api/coach/analyze-sample":
            acquired = COACH_ANALYZE_SEMAPHORE.acquire(blocking=False)
            if not acquired:
                return self.send_json(429, {"ok": False, "error": "Another stroke analysis is currently running. Please retry in a few seconds."})
            try:
                from run_coach import analyze_stroke_clip, CoachInputError
                body = self.read_json_body()
                stroke = (body.get("stroke") or "forehand").strip().lower()
                view = (body.get("view") or "side").strip().lower()
                hand = (body.get("hand") or "right").strip().lower()
                if (
                    stroke not in ("forehand", "backhand", "serve", "volley", "dink", "overhead")
                    or view not in ("side", "front45", "back")
                    or hand not in ("right", "left")
                ):
                    raise CoachInputError("Invalid analysis options.")
                sample_clip = os.path.join(ROOT_DIR, "clips", "forehand1.mp4")
                if not os.path.exists(sample_clip):
                    return self.send_json(404, {"ok": False, "error": "Sample clip clips/forehand1.mp4 not found."})
                out_stem = f"sample_{stroke}_{view}_{hand}"
                res = analyze_stroke_clip(
                    clip_path=sample_clip,
                    stroke=stroke,
                    view=view,
                    hand=hand,
                    out_dir=os.path.join(ROOT_DIR, "outputs"),
                    preview=True,
                    use_ball_detector=False,
                    output_stem=out_stem,
                    display_clip_name="clips/forehand1.mp4",
                )
                return self.send_json(200, {
                    "ok": True,
                    "report": res["report"],
                    "preview_url": f"/outputs/{out_stem}_coach_preview.mp4",
                    "raw_clip_url": "/clips/forehand1.mp4",
                    "report_url": f"/outputs/{out_stem}_coach_report.json",
                })
            except CoachInputError as exc:
                return self.send_json(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                print(f"Sample stroke analysis failed: {exc}", file=sys.stderr)
                return self.send_json(500, {"ok": False, "error": "Sample analysis failed. Check the server terminal."})
            finally:
                COACH_ANALYZE_SEMAPHORE.release()

        if parsed == "/api/coach/pose":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 2_000_000:
                    return self.send_json(413, {"ok": False, "error": "Frame is too large"})
                frame = self.rfile.read(length)
                live = self.headers.get_content_type() == "image/jpeg"
                jpeg = frame if live else base64.b64decode(json.loads(frame)["image"], validate=True)
                from pbbase.models.pose_coach import infer_pose
                return self.send_json(200, {"ok": True, **infer_pose(jpeg, live=live)})
            except (ValueError, KeyError, binascii.Error):
                return self.send_json(400, {"ok": False, "error": "Invalid frame"})
            except FileNotFoundError as exc:
                return self.send_json(503, {"ok": False, "error": str(exc)})
            except Exception as exc:
                print(f"Pose inference failed: {exc}", file=sys.stderr)
                return self.send_json(500, {"ok": False, "error": "Pose inference failed; check the server log."})

        try:
            data = self.read_json_body()
        except Exception:
            return self.send_json(400, {"ok": False, "error": "Invalid JSON body"})

        if parsed == "/api/auth/signup":
            full_name = (data.get("full_name") or "").strip()
            email = (data.get("email") or "").strip().lower()
            password = data.get("password") or ""
            club_or_role = (data.get("club_or_role") or "Tournament Player").strip()
            tier = (data.get("subscription_tier") or "paddle").strip().lower()
            if tier not in SUBSCRIPTION_QUOTAS:
                tier = "paddle"

            if not full_name or not email or len(password) < 4:
                return self.send_json(400, {
                    "ok": False,
                    "error": "Please provide your full name, email address, and a password (min 4 characters)."
                })

            with SessionLocal() as db:
                existing = db.query(User).filter(User.email == email).first()
                if existing:
                    return self.send_json(409, {
                        "ok": False,
                        "error": "An account with this email already exists. Please log in."
                    })

                new_user = User(
                    full_name=full_name,
                    email=email,
                    club_or_role=club_or_role,
                    password_hash=hash_password(password),
                    subscription_tier=tier,
                    billing_cycle=data.get("billing_cycle", "monthly"),
                )
                db.add(new_user)
                db.commit()
                db.refresh(new_user)

                token = create_token(new_user.id, new_user.email)
                return self.send_json(201, {
                    "ok": True,
                    "message": f"Welcome to Pickviz, {new_user.full_name}!",
                    "token": token,
                    "user": new_user.to_dict(),
                })

        if parsed == "/api/auth/login":
            email = (data.get("email") or "").strip().lower()
            password = data.get("password") or ""
            if not email or not password:
                return self.send_json(400, {"ok": False, "error": "Please enter both email and password."})

            with SessionLocal() as db:
                user = db.query(User).filter(User.email == email).first()
                if not user or not verify_password(password, user.password_hash):
                    return self.send_json(401, {"ok": False, "error": "Invalid email or password."})

                token = create_token(user.id, user.email)
                return self.send_json(200, {
                    "ok": True,
                    "message": f"Welcome back, {user.full_name}!",
                    "token": token,
                    "user": user.to_dict(),
                })

        if parsed == "/api/subscriptions/select":
            tier = (data.get("subscription_tier") or "paddle").strip().lower()
            billing_cycle = (data.get("billing_cycle") or "monthly").strip().lower()
            if tier not in SUBSCRIPTION_QUOTAS:
                return self.send_json(400, {"ok": False, "error": "Unknown subscription tier."})

            with SessionLocal() as db:
                user = self.get_current_user(db)
                if not user:
                    return self.send_json(401, {
                        "ok": False,
                        "require_auth": True,
                        "error": "Please sign up or log in to activate this subscription plan."
                    })

                prev_tier = user.subscription_tier
                user.subscription_tier = tier
                user.billing_cycle = billing_cycle
                db.add(SubscriptionEvent(
                    user_id=user.id,
                    previous_tier=prev_tier,
                    new_tier=tier,
                    billing_cycle=billing_cycle,
                ))
                db.commit()
                db.refresh(user)

                return self.send_json(200, {
                    "ok": True,
                    "message": f"Subscription updated to {SUBSCRIPTION_QUOTAS[tier]['name']} ({billing_cycle})!",
                    "user": user.to_dict(),
                })

        if parsed == "/api/court-calibration":
            clip_name = data.get("clip", "match1.mp4")
            base = os.path.basename(clip_name)
            corners_raw = data.get("corners_px", [])
            if not isinstance(corners_raw, list) or len(corners_raw) != 4:
                return self.send_json(400, {
                    "ok": False,
                    "error": "corners_px must be a list of 4 points: [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]"
                })

            clip_path = os.path.join(ROOT_DIR, "clips", base)
            meta = get_clip_metadata(clip_path)
            if not meta:
                return self.send_json(404, {"ok": False, "error": f"Clip '{base}' not found in clips/"})

            try:
                pts = [(float(p[0]), float(p[1])) for p in corners_raw]
            except Exception as e:
                return self.send_json(400, {"ok": False, "error": f"Invalid coordinate format: {e}"})

            calibrator = CourtCalibrator(pts)
            if not calibrator.result.calibrated:
                return self.send_json(400, {
                    "ok": False,
                    "error": "Failed to compute valid homography matrix from the given 4 points."
                })

            saved_ok = CourtCalibrator.save_calibration_for_clip(
                clip_name=base,
                corners_px=pts,
                resolution=(meta["width"], meta["height"]),
                rmse_ft=calibrator.result.reprojection_rmse_ft,
                source="human_pinned_calibrated",
            )

            return self.send_json(200, {
                "ok": True,
                "saved": saved_ok,
                "clip": base,
                "corners_px": pts,
                "rmse_ft": round(calibrator.result.reprojection_rmse_ft, 4),
                "homography": calibrator.result.homography.tolist(),
                "message": f"Court corners successfully calibrated & saved for {base}!",
            })

        if parsed == "/api/run-pipeline":
            if not isinstance(data, dict) or not isinstance(data.get("clip"), str) or not data["clip"].strip():
                return self.send_json(400, {"ok": False, "error": "Choose a clip to analyze."})
            clip_name = data["clip"]
            base = os.path.basename(clip_name)
            clip_path = os.path.join(ROOT_DIR, "clips", base)
            if not os.path.isfile(clip_path):
                return self.send_json(404, {"ok": False, "error": f"Clip '{base}' not found in clips/"})

            max_frames = data.get("frames")
            if max_frames is not None and (type(max_frames) is not int or max_frames < 1):
                return self.send_json(400, {"ok": False, "error": "frames must be a positive integer or null for the full clip."})
            multiscale = bool(data.get("multiscale", False))
            fresh_run = data.get("fresh_run", False)
            if not isinstance(fresh_run, bool):
                return self.send_json(400, {"ok": False, "error": "fresh_run must be true or false."})
            try:
                rally_score, serving_team, server_number, score_format = _score_setup(
                    data.get("rally_score"), data.get("serving_team"),
                    data.get("server_number"), data.get("score_format", "doubles"),
                )
            except ValueError as exc:
                return self.send_json(400, {"ok": False, "error": str(exc)})

            accepted, code, payload = _enqueue_pipeline_job(
                base,
                run_pipeline_worker,
                (base, max_frames, multiscale, rally_score, serving_team, server_number, score_format, fresh_run),
                initial_status="Starting analysis...",
                initial_pct=5,
            )
            if not accepted:
                return self.send_json(code, payload)

            return self.send_json(202, {
                **payload,
                "message": (
                    f"Queued (#{payload['queue_position']} in line) for {base}."
                    if payload.get("queued")
                    else f"AI Perception Pipeline analysis started for {base}."
                ),
                "max_frames": max_frames,
            })

        return self.send_json(404, {"ok": False, "error": "Endpoint not found"})


if __name__ == "__main__":
    with ReusableTCPServer(("", PORT), TournamentUIRequestHandler) as httpd:
        if os.environ.get("PICKVIZ_OPENVINO_WARMUP") == "1":
            from pbbase.models.openvino_detector import warm_clip_lab_openvino

            warm_clip_lab_openvino(
                Path(ROOT_DIR) / "clips" / "Rally-0934-ca615.mp4",
                clip_lab_model_options(ROOT_DIR, None),
                ball=os.environ.get("PICKVIZ_BALL_BACKEND") == "openvino",
                players=os.environ.get("PICKVIZ_PLAYER_BACKEND") == "openvino",
            )
        print("=" * 72)
        print(" 🏓 PICKVIZ // SAAS & TOURNAMENT UI SERVER")
        print("=" * 72)
        print(f" 🌐 Local Web App : http://localhost:{PORT}")
        print(f" ⚡ Simple UI     : http://localhost:{PORT}/simple/")
        print(f" 🗄️ Database      : {DB_BACKEND_NAME} ({DB_HOST_INFO})")
        print(f" 🎬 Video Mount   : {os.path.join(ROOT_DIR, 'outputs')}")
        print("=" * 72)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down server.")
