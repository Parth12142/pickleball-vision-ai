"""Local court check for a replay. Never update a calibration or saved pins.

Supports end-on, oblique, rotated, side-angle, and partially visible courts
across varied painted court colors, with optical-flow motion/rotation/zoom
verification and compensation.
"""

from itertools import product
from math import atan2, degrees, dist, hypot

import cv2
import numpy as np

from pbbase.court.homography import CourtCalibrator, CourtGeometry


def _to_maps(image):
    """Return `(dark_band, gray)` uint8 2D arrays from grayscale or BGR input."""
    if image is None or image.size == 0:
        return None, None
    if image.ndim == 3:
        dark = image.min(axis=2)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return dark, gray
    return image, image


def _canonical_line(p1, p2):
    """Return Hesse normal `(nx, ny, d)` with `nx*x + ny*y = d` and unit tangent `(tx, ty)`."""
    dx, dy = float(p2[0] - p1[0]), float(p2[1] - p1[1])
    length = hypot(dx, dy)
    if length < 1e-6:
        return None
    tx, ty = dx / length, dy / length
    nx, ny = -ty, tx
    if ny < 0 or (abs(ny) < 1e-9 and nx < 0):
        nx, ny = -nx, -ny
        tx, ty = -tx, -ty
    d = nx * float(p1[0]) + ny * float(p1[1])
    return (nx, ny, d), (tx, ty), length


def _intersect_hesse(line_a, line_b):
    """Intersect two Hesse normal lines `(nx, ny, d)`. Returns `(x, y)` or `None`."""
    nxa, nya, da = line_a[:3]
    nxb, nyb, db = line_b[:3]
    det = nxa * nyb - nya * nxb
    if abs(det) < 1e-5:
        return None
    x = (da * nyb - nya * db) / det
    y = (nxa * db - da * nxb) / det
    return (float(x), float(y))


def _clip_segment_to_frame(p1, p2, w, h):
    """Clip a 2D line segment to `[0, w-1] x [0, h-1]` using Liang-Barsky."""
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    dx, dy = x2 - x1, y2 - y1
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x1), (dx, (w - 1) - x1), (-dy, y1), (dy, (h - 1) - y1)):
        if abs(p) < 1e-9:
            if q < 0:
                return None
        else:
            r = q / p
            if p < 0:
                if r > t1:
                    return None
                t0 = max(t0, r)
            else:
                if r < t0:
                    return None
                t1 = min(t1, r)
    if t1 <= t0:
        return None
    return (x1 + t0 * dx, y1 + t0 * dy), (x1 + t1 * dx, y1 + t1 * dy), (t1 - t0)


def _detect_lsd_segments(dark, gray, x0, y0, x1, y1, min_len):
    """Run LSD on dark-band and top-hat enhanced luminance to handle varied paint colors."""
    roi_dark = dark[y0:y1, x0:x1]
    if roi_dark.size == 0 or min(roi_dark.shape) < 16:
        return []
    lsd = cv2.createLineSegmentDetector()
    raw = []
    det = lsd.detect(roi_dark)[0]
    if det is not None:
        raw.append(det.reshape(-1, 4).astype(float))
    if gray is not dark:
        roi_gray = gray[y0:y1, x0:x1]
        k = max(7, min(19, int(round(0.02 * min(roi_gray.shape))) | 1))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        tophat = cv2.morphologyEx(roi_gray, cv2.MORPH_TOPHAT, kernel)
        boosted = cv2.normalize(tophat, None, 0, 255, cv2.NORM_MINMAX) if int(tophat.max()) >= 18 else None
        if boosted is not None:
            det2 = lsd.detect(boosted)[0]
            if det2 is not None:
                raw.append(det2.reshape(-1, 4).astype(float))
    if not raw:
        return []
    merged = np.vstack(raw)
    segs = []
    for sx, sy, ex, ey in merged:
        length = hypot(ex - sx, ey - sy)
        if length < min_len:
            continue
        segs.append((sx + x0, sy + y0, ex + x0, ey + y0, length))
    return segs


def _fit_hesse_cluster(segments, ref_tangent, ref_origin, band_tol, min_extent):
    """Cluster collinear segments into deduplicated Hesse normal lines `(nx, ny, d, extent, weight)`."""
    if not segments:
        return []
    tx0, ty0 = ref_tangent
    ox, oy = ref_origin
    # Keep segments roughly aligned with the reference direction (<= 26 deg)
    aligned = []
    for sx, sy, ex, ey, length in segments:
        dx, dy = ex - sx, ey - sy
        dot = abs((dx * tx0 + dy * ty0) / max(length, 1e-6))
        if dot >= 0.895:
            aligned.append((sx, sy, ex, ey, length))
    if not aligned:
        return []

    # Keep at most 2 longest segments per perpendicular spatial strip so dense
    # background textures (fences, mesh, bleachers) never crowd out court lines.
    aligned.sort(key=lambda s: -s[4])
    ref_nx, ref_ny = -ty0, tx0
    bins = {}
    seeds = []
    strip = max(3.0, band_tol)
    for seg in aligned:
        mx, my = 0.5 * (seg[0] + seg[2]), 0.5 * (seg[1] + seg[3])
        key = int(round((ref_nx * (mx - ox) + ref_ny * (my - oy)) / strip))
        cnt = bins.get(key, 0)
        if cnt < 2:
            bins[key] = cnt + 1
            seeds.append(seg)
    candidates = []
    for sx, sy, ex, ey, _ in seeds:
        info = _canonical_line((sx, sy), (ex, ey))
        if info is None:
            continue
        (nx, ny, d), (tx, ty), _ = info
        pts = []
        wts = []
        projs = []
        tot_len = 0.0
        for ax, ay, bx, by, ln in aligned:
            da = abs(nx * ax + ny * ay - d)
            db = abs(nx * bx + ny * by - d)
            if max(da, db) <= band_tol:
                pts.extend([(ax, ay), (bx, by)])
                wts.extend([ln, ln])
                projs.append((ax - ox) * tx + (ay - oy) * ty)
                projs.append((bx - ox) * tx + (by - oy) * ty)
                tot_len += ln
        if not projs:
            continue
        extent = max(projs) - min(projs)
        if extent < min_extent:
            continue
        arr = np.asarray(pts, dtype=float)
        w_arr = np.asarray(wts, dtype=float)
        mean = np.average(arr, axis=0, weights=w_arr)
        centered = arr - mean
        cov = (centered.T * w_arr) @ centered
        eigvals, eigvecs = np.linalg.eigh(cov)
        # Normal vector corresponds to smallest eigenvalue
        nvec = eigvecs[:, 0]
        fnx, fny = float(nvec[0]), float(nvec[1])
        if fny < 0 or (abs(fny) < 1e-9 and fnx < 0):
            fnx, fny = -fnx, -fny
        fd = fnx * float(mean[0]) + fny * float(mean[1])
        candidates.append((fnx, fny, fd, float(extent), float(tot_len)))

    # Deduplicate near-identical lines, keeping the strongest extent/length representative
    candidates.sort(key=lambda c: -(c[3] + 0.5 * c[4]))
    unique = []
    for fnx, fny, fd, ext, tot in candidates:
        dup = False
        for unx, uny, ud, _, _ in unique:
            ang_cos = abs(fnx * unx + fny * uny)
            # Compare line offset near reference origin
            dist_at_ref = abs((fnx * ox + fny * oy - fd) - (unx * ox + uny * oy - ud))
            if ang_cos > 0.9985 and dist_at_ref < max(2.5, 0.75 * band_tol):
                dup = True
                break
        if not dup:
            unique.append((fnx, fny, fd, ext, tot))
    return unique


def _line_error(hesse_line, p1, p2):
    """Maximum perpendicular distance of segment endpoints `(p1, p2)` to `hesse_line`."""
    nx, ny, d = hesse_line[:3]
    return max(abs(nx * p1[0] + ny * p1[1] - d), abs(nx * p2[0] + ny * p2[1] - d))


def _net_base(dark, line, radius):
    """Test the dark lower net band separately from painted floor lines."""
    h, w = dark.shape[:2]
    clipped = _clip_segment_to_frame(line[0], line[1], w, h)
    if clipped is None or clipped[2] < 0.45:
        return None
    p1, p2, _ = clipped
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    length = hypot(dx, dy)
    if length < 40 or radius < 3:
        return None
    # Sample perpendicular to the net line (works for rotated and side-angle views too)
    nx, ny = -dy / length, dx / length
    if ny < 0:
        nx, ny = -nx, -ny
    pts = np.linspace(p1, p2, 80)[10:-10]
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)[:, None]
    map_x = (pts[:, 0][None, :] + offsets * nx).astype(np.float32)
    map_y = (pts[:, 1][None, :] + offsets * ny).astype(np.float32)
    band = cv2.remap(dark, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(float)
    step = max(2, radius // 3)
    contrast = np.minimum(band[:-2 * step], band[2 * step:]) - band[step:-step]
    strong = contrast.max(axis=0) > 32
    dy_off = contrast.argmax(axis=0) - radius + step
    if strong.sum() < len(pts) * 0.45:
        return None
    delta = float(np.median(dy_off[strong]))
    if np.sum(strong & (abs(dy_off - delta) <= max(2, 0.22 * radius))) >= 0.40 * len(pts):
        return delta
    return None


def _net_tape(gray, corners, image_shape, radius):
    """Verify the bright upper white net tape via 3D pose (`Y = 22 ft, Z = 2.83..3.0 ft`).

    Independent of floor lines and works on broadcast/outdoor translucent nets
    that lack a dark solid lower band.
    """
    h, w = image_shape[:2]
    if radius < 3:
        return None
    cal = CourtCalibrator(corners.tolist(), image_size=(w, h))
    if not cal.result.pose_calibrated:
        return None
    xs = np.linspace(2.0, CourtGeometry.WIDTH_FT - 2.0, 50)
    pts = []
    for x_ft in xs:
        frac = abs(x_ft - 10.0) / 10.0
        z_ft = (34.0 + 2.0 * frac) / 12.0
        px = cal.court_3d_to_pixel(float(x_ft), CourtGeometry.NET_Y_FT, z_ft)
        if px is None:
            return None
        pts.append(px)
    pts = np.asarray(pts, dtype=float)
    in_bounds = (
        (pts[:, 0] >= radius) & (pts[:, 0] < w - radius)
        & (pts[:, 1] >= radius) & (pts[:, 1] < h - radius)
    )
    if in_bounds.sum() < 24:
        return None
    pts = pts[in_bounds]
    dx, dy = pts[-1, 0] - pts[0, 0], pts[-1, 1] - pts[0, 1]
    length = hypot(dx, dy)
    if length < 40:
        return None
    nx, ny = -dy / length, dx / length
    if ny < 0:
        nx, ny = -nx, -ny
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)[:, None]
    map_x = (pts[:, 0][None, :] + offsets * nx).astype(np.float32)
    map_y = (pts[:, 1][None, :] + offsets * ny).astype(np.float32)
    band = cv2.remap(gray, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(float)
    step = max(2, radius // 3)
    # Bright white tape stands out above both neighbors above and below the tape
    contrast = band[step:-step] - np.maximum(band[:-2 * step], band[2 * step:])
    strong = (contrast.max(axis=0) > 20) & (band[step:-step].max(axis=0) > 135)
    dy_off = contrast.argmax(axis=0) - radius + step
    if strong.sum() < len(pts) * 0.42:
        return None
    delta = float(np.median(dy_off[strong]))
    if np.sum(strong & (abs(dy_off - delta) <= max(2.5, 0.28 * radius))) >= 0.36 * len(pts):
        return delta
    return None


def _signed_area(quad):
    x = quad[:, 0]
    y = quad[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _evaluate_basis(
    basis_name,
    world_x,
    world_y,
    long_a,
    long_b,
    trans_a,
    trans_b,
    all_trans,
    all_long,
    dark,
    gray,
    prior_area_sign,
    prior_cal,
    tolerance,
    require_both_kitchens=True,
):
    """Build candidate homographies from 4-line intersections and validate on held-out geometry."""
    h, w = dark.shape[:2]
    world_basis = np.float32([
        [world_x[0], world_y[0]],
        [world_x[1], world_y[0]],
        [world_x[1], world_y[1]],
        [world_x[0], world_y[1]],
    ])
    canonical_outer = CourtGeometry.get_canonical_corners_ft().reshape(1, 4, 2)
    prior_corners = np.asarray(prior_cal.result.corners_px, dtype=float)
    prior_far_w = dist(prior_corners[0], prior_corners[1])
    prior_near_w = dist(prior_corners[3], prior_corners[2])
    prior_left_l = dist(prior_corners[0], prior_corners[3])
    prior_right_l = dist(prior_corners[1], prior_corners[2])

    prelim = []
    for la, lb, ta, tb in product(long_a, long_b, trans_a, trans_b):
        p00 = _intersect_hesse(la, ta)
        p10 = _intersect_hesse(lb, ta)
        p11 = _intersect_hesse(lb, tb)
        p01 = _intersect_hesse(la, tb)
        if not all((p00, p10, p11, p01)):
            continue
        img_basis = np.float32([p00, p10, p11, p01])
        if not cv2.isContourConvex(img_basis):
            continue
        if _signed_area(img_basis) * prior_area_sign <= 0:
            continue
        try:
            H = cv2.getPerspectiveTransform(world_basis, img_basis)
        except cv2.error:
            continue
        if not np.isfinite(H).all():
            continue
        corners = cv2.perspectiveTransform(canonical_outer, H).reshape(4, 2)
        if not np.isfinite(corners).all() or not cv2.isContourConvex(corners.astype(np.float32)):
            continue
        if _signed_area(corners) * prior_area_sign <= 0:
            continue
        # Guard every court edge independently against collapsed-far / exploded homographies
        # while allowing drifted priors whose true near corners extend outside a portrait FOV.
        cand_far_w = dist(corners[0], corners[1])
        cand_near_w = dist(corners[3], corners[2])
        cand_left_l = dist(corners[0], corners[3])
        cand_right_l = dist(corners[1], corners[2])
        if not (0.48 * prior_far_w <= cand_far_w <= 1.85 * prior_far_w):
            continue
        if not (0.48 * prior_near_w <= cand_near_w <= 2.25 * prior_near_w):
            continue
        if not (0.48 * prior_left_l <= cand_left_l <= 2.10 * prior_left_l):
            continue
        if not (0.48 * prior_right_l <= cand_right_l <= 2.10 * prior_right_l):
            continue
        if prior_far_w < 0.85 * prior_near_w and cand_far_w >= cand_near_w:
            continue

        # Held-out transverse lines: check all regulation Y lines NOT in world_y
        held_trans_y = [yv for yv in (0.0, 15.0, 29.0, 44.0) if yv not in world_y]
        kitchen_errs = {}
        held_trans_passed = []
        held_trans_failed_required = False
        for yv in held_trans_y:
            seg_w = np.float32([[[0.0, yv], [CourtGeometry.WIDTH_FT, yv]]])
            seg_px = cv2.perspectiveTransform(seg_w, H).reshape(2, 2)
            clipped = _clip_segment_to_frame(seg_px[0], seg_px[1], w, h)
            if clipped is None or clipped[2] < 0.35:
                if require_both_kitchens and yv in (15.0, 29.0):
                    held_trans_failed_required = True
                    break
                continue
            p_a, p_b, _ = clipped
            if not all_trans:
                if require_both_kitchens and yv in (15.0, 29.0):
                    held_trans_failed_required = True
                    break
                continue
            err = min(_line_error(cand_line, p_a, p_b) for cand_line in all_trans)
            if yv in (15.0, 29.0):
                kitchen_errs[yv] = float(err)
            if err <= tolerance:
                held_trans_passed.append((f"y={int(yv)}", float(err)))
            elif require_both_kitchens and yv in (15.0, 29.0):
                held_trans_failed_required = True
                break

        if held_trans_failed_required:
            continue
        if require_both_kitchens and (15.0 not in kitchen_errs or 29.0 not in kitchen_errs):
            continue

        # Held-out longitudinal lines (centerline X=10 or missing sideline)
        held_long_passed = []
        centerline_err = None
        for xv in (0.0, 10.0, 20.0):
            if xv in world_x or not all_long:
                continue
            if xv == 10.0:
                sub_segs = [((10.0, 0.0), (10.0, 15.0)), ((10.0, 29.0), (10.0, 44.0))]
            else:
                sub_segs = [((xv, 0.0), (xv, 44.0))]
            best_x_err = None
            for sa, sb in sub_segs:
                seg_px = cv2.perspectiveTransform(np.float32([[sa, sb]]), H).reshape(2, 2)
                clipped = _clip_segment_to_frame(seg_px[0], seg_px[1], w, h)
                if clipped is None or clipped[2] < 0.35:
                    continue
                err = min(_line_error(cand_line, clipped[0], clipped[1]) for cand_line in all_long)
                best_x_err = err if best_x_err is None else min(best_x_err, err)
            if best_x_err is not None and best_x_err <= tolerance:
                held_long_passed.append((f"x={int(xv)}", float(best_x_err)))
                if xv == 10.0:
                    centerline_err = float(best_x_err)

        if not (held_trans_passed or held_long_passed):
            continue

        # Fast 2D dark net-base check
        net_px = cv2.perspectiveTransform(
            np.float32([[[0.0, CourtGeometry.NET_Y_FT], [CourtGeometry.WIDTH_FT, CourtGeometry.NET_Y_FT]]]), H
        ).reshape(2, 2)
        net_radius = round(2.5 * tolerance)
        delta_base = _net_base(dark, net_px, net_radius)
        base_ok = delta_base is not None and abs(delta_base) <= tolerance

        paint_errs = [e for _, e in held_trans_passed] + [e for _, e in held_long_passed]
        paint_mean = sum(paint_errs) / max(1, len(paint_errs))
        prelim.append((
            0 if base_ok else 1,
            paint_mean + (abs(delta_base) if base_ok else 0.0),
            corners,
            net_px,
            held_trans_passed,
            held_long_passed,
            kitchen_errs,
            centerline_err,
            delta_base if base_ok else None,
        ))

    if not prelim:
        return None

    # Deduplicate near-identical corner quads before expensive 3D net-tape checks
    prelim.sort(key=lambda item: (item[0], item[1]))
    distinct = []
    for item in prelim:
        c = item[2]
        if any(np.max(np.abs(c - other[2])) <= max(2.5, 0.5 * tolerance) for other in distinct):
            continue
        distinct.append(item)
        if len(distinct) >= 8:
            break

    net_radius = round(2.5 * tolerance)
    tier1 = []  # Verified by physical net (dark net_base or 3D bright net_tape)
    tier2 = []  # Verified strictly by multiple held-out painted floor lines (e.g. occluded net)
    for _, _, corners, net_px, held_trans_passed, held_long_passed, kitchen_errs, centerline_err, delta_base in distinct:
        base_ok = delta_base is not None
        delta_tape = None
        tape_ok = False
        if not base_ok:
            delta_tape = _net_tape(gray, corners, dark.shape, net_radius)
            tape_ok = delta_tape is not None and abs(delta_tape) <= 1.5 * tolerance

        verified = [name for name, _ in held_trans_passed] + [name for name, _ in held_long_passed]
        if base_ok:
            verified.append("net_base")
        if tape_ok:
            verified.append("net_tape")

        err_terms = [e for _, e in held_trans_passed] + [e for _, e in held_long_passed]
        if base_ok:
            err_terms.append(abs(delta_base))
        elif tape_ok:
            err_terms.append(abs(delta_tape))
        mean_err = sum(err_terms) / max(1, len(err_terms))
        score = mean_err - 0.35 * len(verified)
        info = {
            "basis": basis_name,
            "net_offset_px": round(delta_base, 2) if base_ok else None,
            "net_tape_offset_px": round(delta_tape, 2) if tape_ok else None,
            "kitchen_errors_px": [
                round(kitchen_errs[k], 2) for k in (15.0, 29.0) if k in kitchen_errs
            ],
            "centerline_error_px": round(centerline_err, 2) if centerline_err is not None else None,
            "verified_checks": verified,
        }
        if base_ok or tape_ok:
            if require_both_kitchens or len(verified) >= 2:
                tier1.append((score, corners, net_px, info))
        else:
            # Without physical net confirmation, require tight agreement on >= 3 painted lines
            # (full court: both kitchens + centerline; partial: >= 2 held-out painted lines with tight residual)
            min_paint = 3 if require_both_kitchens else 2
            if len(verified) >= min_paint and max(err_terms) <= 0.75 * tolerance:
                tier2.append((score, corners, net_px, info))

    pool = tier1 if tier1 else tier2
    if not pool:
        return None
    best_score, corners, net_px, info = min(pool, key=lambda c: c[0])
    # Reject ambiguous competing solutions within the SAME verification tier
    if any(
        s <= best_score + tolerance and np.max(np.abs(other_net - net_px)) > tolerance
        for s, _, other_net, _ in pool
    ):
        return None
    return corners.tolist(), info


def local_court(image, prior):
    """Validate a temporary court projection against held-out lines and net geometry.

    Works for end-on, oblique, rotated, side-angle, and partially visible courts
    (including missing baselines and varied painted colors). Rejects blank frames
    and competing ambiguous solutions.
    """
    dark, gray = _to_maps(image)
    if dark is None or not prior or len(prior) != 4:
        return None
    h, w = dark.shape[:2]
    prior_cal = CourtCalibrator(prior, image_size=(w, h))
    if not prior_cal.result.calibrated:
        return None

    prior_arr = np.asarray(prior, dtype=float)
    prior_area_sign = _signed_area(prior_arr)
    if abs(prior_area_sign) < 2500.0:
        return None

    far_w = dist(prior_arr[0], prior_arr[1])
    near_w = dist(prior_arr[3], prior_arr[2])
    left_l = dist(prior_arr[0], prior_arr[3])
    right_l = dist(prior_arr[1], prior_arr[2])
    width = 0.5 * (far_w + near_w)
    span = 0.5 * (left_l + right_l)
    if min(width, span) < 60:
        return None

    # Compute visible court ROI even when some corners lie outside the frame
    grid_pts = [
        prior_cal.court_to_pixel(x, y)
        for y in (0.0, 15.0, 22.0, 29.0, 44.0)
        for x in (0.0, 10.0, 20.0)
    ]
    vis = [(px, py) for px, py in grid_pts if px is not None and -0.25 * w <= px <= 1.25 * w and -0.25 * h <= py <= 1.25 * h]
    if len(vis) < 4:
        return None
    pad = int(round(0.20 * max(width, span)))
    x0 = max(0, int(min(p[0] for p in vis)) - pad)
    x1 = min(w, int(max(p[0] for p in vis)) + pad)
    y0 = max(0, int(min(p[1] for p in vis)) - pad)
    y1 = min(h, int(max(p[1] for p in vis)) + pad)
    if (x1 - x0) < 60 or (y1 - y0) < 60:
        return None

    court_scale = max(60.0, min(span, max(width, 0.65 * span)))
    tolerance = max(3.0, 0.014 * court_scale)
    min_seg_len = max(12.0, 0.045 * min(width, span))
    segs = _detect_lsd_segments(dark, gray, x0, y0, x1, y1, min_seg_len)
    if len(segs) < 4:
        return None

    def _candidates_for_world_line(p_w1, p_w2, search_frac, min_ext_frac, max_keep=8):
        img1 = prior_cal.court_to_pixel(*p_w1)
        img2 = prior_cal.court_to_pixel(*p_w2)
        if img1 is None or img2 is None:
            return []
        clipped = _clip_segment_to_frame(img1, img2, w, h)
        if clipped is None or clipped[2] < 0.20:
            return []
        cp1, cp2, _ = clipped
        info = _canonical_line(cp1, cp2)
        if info is None:
            return []
        (nx0, ny0, d0), (tx0, ty0), vis_len = info
        if vis_len < max(24.0, 0.14 * min(width, span)):
            return []
        mid = (0.5 * (cp1[0] + cp2[0]), 0.5 * (cp1[1] + cp2[1]))
        search_band = max(24.0, search_frac * max(width, span))
        local_segs = []
        for sx, sy, ex, ey, ln in segs:
            mx, my = 0.5 * (sx + ex), 0.5 * (sy + ey)
            if abs(nx0 * mx + ny0 * my - d0) > search_band:
                continue
            along = ((mx - mid[0]) * tx0 + (my - mid[1]) * ty0) / max(vis_len, 1.0)
            if abs(along) > 0.78:
                continue
            local_segs.append((sx, sy, ex, ey, ln))
        band_tol = max(3.5, 0.018 * min(width, span))
        min_ext = max(18.0, min_ext_frac * vis_len)
        lines = _fit_hesse_cluster(local_segs, (tx0, ty0), mid, band_tol, min_ext)
        # Cap extent bonus at 1.25x expected line length so full-frame fence bars
        # cannot crowd out genuine painted court baselines.
        cap_ext = 1.25 * vis_len
        lines.sort(
            key=lambda c: -(min(c[3], cap_ext) + 0.25 * min(c[4], 2.0 * cap_ext))
            + 0.35 * abs(c[0] * mid[0] + c[1] * mid[1] - c[2])
        )
        return lines[:max_keep]

    cand_ls = _candidates_for_world_line((0.0, 0.0), (0.0, 44.0), 0.22, 0.28, max_keep=3)
    cand_rs = _candidates_for_world_line((20.0, 0.0), (20.0, 44.0), 0.22, 0.28, max_keep=3)
    cand_cl_far = _candidates_for_world_line((10.0, 0.0), (10.0, 15.0), 0.18, 0.30, max_keep=3)
    cand_cl_near = _candidates_for_world_line((10.0, 29.0), (10.0, 44.0), 0.18, 0.30, max_keep=3)
    cand_cl = cand_cl_far + cand_cl_near

    cand_fb = _candidates_for_world_line((0.0, 0.0), (20.0, 0.0), 0.24, 0.18, max_keep=14)
    cand_fk = _candidates_for_world_line((0.0, 15.0), (20.0, 15.0), 0.24, 0.18, max_keep=12)
    cand_nk = _candidates_for_world_line((0.0, 29.0), (20.0, 29.0), 0.24, 0.18, max_keep=12)
    cand_nb = _candidates_for_world_line((0.0, 44.0), (20.0, 44.0), 0.24, 0.18, max_keep=12)

    all_trans = cand_fb + cand_fk + cand_nk + cand_nb
    all_long = cand_ls + cand_rs + cand_cl

    # 1. Preferred full-court 4-boundary basis
    if cand_ls and cand_rs and cand_fb and cand_nb:
        full = _evaluate_basis(
            "full",
            (0.0, 20.0),
            (0.0, 44.0),
            cand_ls,
            cand_rs,
            cand_fb,
            cand_nb,
            all_trans,
            all_long,
            dark,
            gray,
            prior_area_sign,
            prior_cal,
            tolerance,
            require_both_kitchens=True,
        )
        if full is not None:
            return full

    # 2. Partial-court fallbacks (missing baseline, zoomed kitchen, or single-sideline oblique view)
    partial_bases = [
        ("partial_no_near_baseline", (0.0, 20.0), (0.0, 29.0), cand_ls, cand_rs, cand_fb, cand_nk),
        ("partial_no_far_baseline", (0.0, 20.0), (15.0, 44.0), cand_ls, cand_rs, cand_fk, cand_nb),
        ("partial_kitchen_box", (0.0, 20.0), (15.0, 29.0), cand_ls, cand_rs, cand_fk, cand_nk),
        ("partial_left_half", (0.0, 10.0), (0.0, 44.0), cand_ls, cand_cl, cand_fb, cand_nb),
        ("partial_right_half", (10.0, 20.0), (0.0, 44.0), cand_cl, cand_rs, cand_fb, cand_nb),
    ]
    for name, wx, wy, la, lb, ta, tb in partial_bases:
        if not (la and lb and ta and tb):
            continue
        partial = _evaluate_basis(
            name,
            wx,
            wy,
            la[:5],
            lb[:5],
            ta[:6],
            tb[:6],
            all_trans,
            all_long,
            dark,
            gray,
            prior_area_sign,
            prior_cal,
            tolerance,
            require_both_kitchens=False,
        )
        if partial is not None:
            return partial
    return None


def camera_motion(images, *, return_transforms=False):
    """Verify translation, rotation, and zoom on distributed scene features."""
    if not images:
        return None
    grays = [_to_maps(im)[1] for im in images]
    if any(g is None for g in grays):
        return None
    h, w = grays[0].shape[:2]
    scale = min(1.0, 900.0 / max(h, w))
    small = [cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for im in grays]
    pts = cv2.goodFeaturesToTrack(small[0], 350, 0.01, 10)
    if pts is None or len(pts) < 16:
        return None
    shift = 0.0
    zoom = 0.0
    rot_deg = 0.0
    ident = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
    transforms = [ident]
    inv_transforms = [ident]
    for im in small[1:]:
        nxt, ok, _ = cv2.calcOpticalFlowPyrLK(small[0], im, pts, None)
        if nxt is None or ok.sum() < 16:
            return None
        src, dst = (p[ok.ravel() == 1].reshape(-1, 2) for p in (pts, nxt))
        matrix, mask = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=1.5)
        if matrix is None or mask.sum() < max(15, len(src) * 0.55):
            return None
        support = src[mask.ravel() == 1]
        if np.any(np.ptp(support, axis=0) < 0.25 * scale * np.array([w, h])):
            return None
        mapped = support @ matrix[:, :2].T + matrix[:, 2]
        shift = max(shift, float(np.percentile(np.linalg.norm(mapped - support, axis=1), 90) / scale))
        s_mag = float(np.linalg.norm(matrix[:, 0]))
        zoom = max(zoom, abs(s_mag - 1.0))
        angle = abs(degrees(atan2(float(matrix[1, 0]), float(matrix[0, 0]))))
        rot_deg = max(rot_deg, angle)
        # Rescale affine translation back to native image resolution
        full_m = matrix.astype(float).copy()
        full_m[:, 2] /= scale
        transforms.append(full_m)
        inv_transforms.append(cv2.invertAffineTransform(full_m))
    if not return_transforms:
        return float(shift), float(zoom)
    return {
        "shift_px": float(shift),
        "zoom_change": float(zoom),
        "rotation_deg": float(rot_deg),
        "transforms": transforms,
        "inv_transforms": inv_transforms,
    }


def _apply_affine(pts, matrix):
    arr = np.asarray(pts, dtype=float)
    return arr @ matrix[:, :2].T + matrix[:, 2]


def check_alignment(images, court, pixels):
    """Check local views with motion/rotation/zoom awareness. Never mutate saved pins."""
    prior = court["corners_px"]
    local = [local_court(im, prior) for im in images]
    valid_indices = [idx for idx, res in enumerate(local) if res is not None]
    # Prefer views backed by physical 3D net geometry (dark base or bright tape)
    # whenever at least 2 such views exist, preventing a single net-less alias
    # during transient occlusion from corrupting consensus.
    net_verified = [
        idx for idx in valid_indices
        if local[idx][1].get("net_offset_px") is not None
        or local[idx][1].get("net_tape_offset_px") is not None
    ]
    if len(net_verified) >= 2:
        valid_indices = net_verified
    if len(valid_indices) < 2:
        return None, {"status": "insufficient court lines"}
    h, w = images[0].shape[:2]
    cals = {idx: CourtCalibrator(local[idx][0], image_size=(w, h)) for idx in valid_indices}
    old = CourtCalibrator(prior, image_size=(w, h))
    ref_idx = valid_indices[0]
    last_idx = valid_indices[-1]

    def _ref_pts(cal):
        return np.array([cal.court_to_pixel(x, y) for y in (15, 22, 29) for x in (0, 20)], dtype=float)

    old_view = _ref_pts(old)
    local_views = {idx: _ref_pts(cals[idx]) for idx in valid_indices}
    ref_view = local_views[ref_idx]
    width = max(40.0, dist(*ref_view[2:4]))
    spread = max(
        float(np.linalg.norm(local_views[idx] - ref_view, axis=1).max())
        for idx in valid_indices[1:]
    )
    motion = camera_motion(images, return_transforms=True)

    # Compare prior vs local net line perpendicular distance at each ball pixel
    # (works for both end-on horizontal nets and rotated/side-angle nets).
    old_net_info = _canonical_line(old_view[2], old_view[3])
    new_net_info = _canonical_line(ref_view[2], ref_view[3])
    if old_net_info and new_net_info:
        (onx, ony, od), _, _ = old_net_info
        (nnx, nny, nd), _, _ = new_net_info
        drift = max(
            abs((onx * x + ony * y - od) - (nnx * x + nny * y - nd))
            for x, y in pixels
        )
    else:
        drift = float(np.linalg.norm(old_view[2:4] - ref_view[2:4], axis=1).max())

    points = [cal.pixel_to_court_ft(*pt) for cal, pt in zip((cals[ref_idx], cals[last_idx]), pixels)]

    comp_spread = spread
    camera_compensated = False
    status = "aligned"
    if motion is None:
        status = "uncertain camera motion"
    else:
        shift = motion["shift_px"]
        zoom = motion["zoom_change"]
        rot = motion["rotation_deg"]
        transforms = motion["transforms"]
        inv_transforms = motion["inv_transforms"]
        # Map ref_idx court points into frame 0, then forward into each valid view idx
        ref_in_0 = _apply_affine(ref_view, inv_transforms[ref_idx])
        comp_spread = max(
            float(np.linalg.norm(_apply_affine(ref_in_0, transforms[idx]) - local_views[idx], axis=1).max())
            for idx in valid_indices[1:]
        )
        stationary = (
            shift <= max(4.0, 0.018 * width)
            and zoom <= 0.02
            and rot <= 1.5
        )
        compensable = (
            shift <= max(35.0, 0.14 * width)
            and zoom <= 0.10
            and rot <= 8.0
            and comp_spread <= max(6.0, 0.035 * width)
        )
        if stationary:
            if spread > max(6.0, 0.04 * width):
                status = "inconsistent lines"
        elif compensable:
            camera_compensated = True
        else:
            status = "moving camera"

    details = dict(
        status=status,
        views=[local[idx][1] for idx in valid_indices],
        aligned_views=len(valid_indices),
        total_views=len(images),
        local_floor_ft=[[round(x, 2) for x in pt] for pt in points],
        line_spread_px=round(float(spread), 2),
        compensated_spread_px=round(float(comp_spread), 2),
        shift_px=round(motion["shift_px"], 2) if motion else None,
        zoom_change=round(motion["zoom_change"], 4) if motion else None,
        rotation_deg=round(motion["rotation_deg"], 2) if motion else None,
        camera_compensated=camera_compensated,
        prior_net_error_px=round(float(drift), 2),
        drift=bool(drift > max(6.0, 0.035 * width)),
    )
    if camera_compensated and motion is not None:
        details["inv_transforms"] = [m.tolist() for m in motion["inv_transforms"]]
    if status != "aligned":
        return None, details
    if camera_compensated:
        # Express the reference court corners in frame 0's coordinate system
        ref_corners = _apply_affine(local[ref_idx][0], motion["inv_transforms"][ref_idx]).tolist()
    else:
        ref_corners = np.median([local[idx][0] for idx in valid_indices], axis=0).tolist()
    return CourtCalibrator(ref_corners, image_size=(w, h)), details


def corroborated_local_court(alignment, diameter):
    """Require independent line and physical net checks in every view for a local override."""
    views = alignment.get("views", ())
    if (alignment.get("status") != "aligned" or len(views) != 3
            or alignment.get("compensated_spread_px", float("inf")) > max(2., .5 * diameter)):
        return False
    for view in views:
        checks = set(view.get("verified_checks", ()))
        if not (checks & {"net_base", "net_tape"} and any(s.startswith("x=") for s in checks)
                and any(s.startswith("y=") for s in checks)):
            return False
    return True
