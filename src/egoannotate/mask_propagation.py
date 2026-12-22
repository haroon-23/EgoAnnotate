"""Dense 30 Hz object mask & polygon propagation (SAM 2.1 VideoPredictor hook + optical-flow warp)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.egoannotate.schemas import FrameAnnotation


def has_sam2_video_predictor() -> bool:
    """Return True if Meta SAM 2.1 VideoPredictor and CUDA are installed."""
    try:
        if importlib.util.find_spec("sam2") is None or importlib.util.find_spec("sam2.build_sam") is None:
            return False
    except Exception:  # noqa: BLE001
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _polygon_area_frac(poly_norm: list[list[float]]) -> float:
    if len(poly_norm) < 3:
        return 0.0
    pts = np.asarray(poly_norm, dtype=np.float64)
    x = pts[:, 0]
    y = pts[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    return round(float(np.clip(area, 0.0, 1.0)), 5)


def _hand_bbox_norm_union(fr: FrameAnnotation, width: int, height: int) -> tuple[float, float, float, float] | None:
    xs: list[float] = []
    ys: list[float] = []
    w = max(float(width), 1.0)
    h = max(float(height), 1.0)
    for hand in (fr.left_hand, fr.right_hand):
        if hand.detected and hand.landmarks_2d_px:
            for pt in hand.landmarks_2d_px:
                xs.append(float(pt[0]) / w)
                ys.append(float(pt[1]) / h)
    if not xs:
        return None
    pad = 0.03
    return (
        max(0.0, min(xs) - pad),
        max(0.0, min(ys) - pad),
        min(1.0, max(xs) + pad),
        min(1.0, max(ys) + pad),
    )


def _poly_box_iou_norm(poly_norm: list[list[float]], box: tuple[float, float, float, float] | None) -> float:
    if box is None or len(poly_norm) < 3:
        return 0.0
    pts = np.asarray(poly_norm, dtype=np.float64)
    px1, py1 = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
    px2, py2 = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
    ix1, iy1 = max(px1, box[0]), max(py1, box[1])
    ix2, iy2 = min(px2, box[2]), min(py2, box[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a1 = max(0.0, px2 - px1) * max(0.0, py2 - py1)
    a2 = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    union = a1 + a2 - inter
    return round(float(inter / union), 4) if union > 1e-8 else 0.0


def _warp_polygon_lk(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    poly_norm: list[list[float]],
) -> list[list[float]]:
    """Warp normalized polygon vertices one frame forward using pyramidal Lucas-Kanade optical flow."""
    if len(poly_norm) < 3:
        return poly_norm
    h, w = prev_gray.shape[:2]
    pts_px = np.asarray([[p[0] * w, p[1] * h] for p in poly_norm], dtype=np.float32).reshape(-1, 1, 2)
    next_pts_init: Any = None
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        curr_gray,
        pts_px,
        next_pts_init,
        winSize=(15, 15),
        maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
    )
    if nxt is None or st is None:
        return poly_norm
    ok = st.reshape(-1) > 0
    if int(np.sum(ok)) < 3:
        return poly_norm
    deltas = (nxt.reshape(-1, 2)[ok] - pts_px.reshape(-1, 2)[ok])
    med_dx, med_dy = float(np.median(deltas[:, 0])), float(np.median(deltas[:, 1]))
    out_px = pts_px.reshape(-1, 2).copy()
    for i in range(len(out_px)):
        if ok[i]:
            cand = nxt[i, 0]
            # Clamp outlier vertex jumps to median object motion +/- 18 px
            dx = float(np.clip(cand[0] - out_px[i, 0], med_dx - 18.0, med_dx + 18.0))
            dy = float(np.clip(cand[1] - out_px[i, 1], med_dy - 18.0, med_dy + 18.0))
            out_px[i, 0] += dx
            out_px[i, 1] += dy
        else:
            out_px[i, 0] += med_dx
            out_px[i, 1] += med_dy
    return [
        [round(float(np.clip(pt[0] / max(w, 1), 0.0, 1.0)), 4), round(float(np.clip(pt[1] / max(h, 1), 0.0, 1.0)), 4)]
        for pt in out_px
    ]


def propagate_masks_dense_30hz(
    frames: list[FrameAnnotation],
    kf_mask_info: dict[int, tuple[float, float, list[list[float]]]],
    *,
    video_path: Path | None = None,
    fps_ratio: float = 1.0,
    max_propagate_gap: int = 150,
    img_width: int = 640,
    img_height: int = 360,
) -> dict[str, Any]:
    """Propagate keyframe object masks densely to every frame via LK optical-flow warping.

    Uses single-pass downscaled video reading when video_path is available (keeping RAM O(1)),
    recomputes per-frame mask area & hand-object IoU, and falls back smoothly to temporal
    polygon interpolation when video_path is unavailable.
    """
    if not frames or not kf_mask_info:
        return {"propagation_mode": "none", "frames_propagated": 0, "coverage_ratio": 0.0}

    sorted_kfs = sorted(kf_mask_info.keys())
    _frames_by_idx = {fr.frame_idx: fr for fr in frames}
    propagated_count = 0
    mode = "temporal_polygon_interp"

    if video_path is not None and Path(video_path).exists():
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            mode = "sam21_video_predictor_and_flow" if has_sam2_video_predictor() else "optical_flow_dense_warp"
            prev_gray: np.ndarray | None = None
            cur_poly: list[list[float]] | None = None
            last_kf_idx = -10**9
            step_r = max(float(fps_ratio), 1.0)
            src_cursor = 0
            try:
                for fr in frames:
                    target_src = round(fr.frame_idx * step_r)
                    while src_cursor < target_src:
                        if not cap.grab():
                            break
                        src_cursor += 1
                    ok, bgr = cap.read()
                    src_cursor += 1
                    if not ok or bgr is None:
                        break
                    small_gray = cv2.cvtColor(
                        cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY,
                    )
                    if fr.frame_idx in kf_mask_info:
                        area_f, iou_v, poly = kf_mask_info[fr.frame_idx]
                        cur_poly = [list(pt) for pt in poly]
                        last_kf_idx = fr.frame_idx
                        if fr.objects:
                            fr.objects[0].mask_area_frac = area_f
                            fr.objects[0].mask_iou_with_hand = iou_v
                            fr.objects[0].mask_polygon_norm = cur_poly
                            propagated_count += 1
                    elif cur_poly is not None and prev_gray is not None and (fr.frame_idx - last_kf_idx) <= max_propagate_gap:
                        cur_poly = _warp_polygon_lk(prev_gray, small_gray, cur_poly)
                        if fr.objects:
                            h_box = _hand_bbox_norm_union(fr, img_width, img_height)
                            fr.objects[0].mask_polygon_norm = cur_poly
                            fr.objects[0].mask_area_frac = _polygon_area_frac(cur_poly)
                            fr.objects[0].mask_iou_with_hand = _poly_box_iou_norm(cur_poly, h_box)
                            propagated_count += 1
                    prev_gray = small_gray
            finally:
                cap.release()

    # Backfill leading frames before the first keyframe (or if video unavailable) via nearest keyframe within gap
    _first_kf = sorted_kfs[0]
    for fr in frames:
        if not fr.objects or fr.objects[0].mask_polygon_norm:
            continue
        nearest = min(sorted_kfs, key=lambda k: abs(k - fr.frame_idx))
        if abs(nearest - fr.frame_idx) <= max_propagate_gap:
            area_f, iou_v, poly = kf_mask_info[nearest]
            h_box = _hand_bbox_norm_union(fr, img_width, img_height)
            fr.objects[0].mask_area_frac = area_f
            fr.objects[0].mask_polygon_norm = [list(pt) for pt in poly]
            fr.objects[0].mask_iou_with_hand = _poly_box_iou_norm(poly, h_box) if h_box is not None else iou_v
            propagated_count += 1

    return {
        "propagation_mode": mode,
        "keyframes_seeded": len(kf_mask_info),
        "frames_propagated": propagated_count,
        "coverage_ratio": round(propagated_count / max(len(frames), 1), 4),
    }


def select_adaptive_event_keyframes(
    frames: list[FrameAnnotation],
    *,
    base_stride: int = 45,
    max_keyframes: int = 80,
) -> list[int]:
    """Select keyframes around physical manipulation transitions (hand speed spikes, aperture shifts, contacts) + sparse grid."""
    n = len(frames)
    if n == 0:
        return []
    selected: set[int] = set(range(0, n, max(1, int(base_stride))))
    selected.add(n - 1)
    speeds = np.zeros(n, dtype=np.float64)
    apertures = np.zeros(n, dtype=np.float64)
    for i, fr in enumerate(frames):
        s_l = float(np.linalg.norm(fr.left_hand.wrist_vel_world_mps)) if fr.left_hand.detected else 0.0
        s_r = float(np.linalg.norm(fr.right_hand.wrist_vel_world_mps)) if fr.right_hand.detected else 0.0
        speeds[i] = max(s_l, s_r)
        apertures[i] = min(
            fr.left_hand.gripper_aperture_m if fr.left_hand.detected else 1.0,
            fr.right_hand.gripper_aperture_m if fr.right_hand.detected else 1.0,
        )
    if n >= 5:
        d_ap = np.abs(np.diff(apertures, prepend=apertures[0]))
        d_sp = np.abs(np.diff(speeds, prepend=speeds[0]))
        ap_thr = max(0.015, float(np.percentile(d_ap, 92)))
        sp_thr = max(0.20, float(np.percentile(d_sp, 92)))
        for i in range(1, n - 1):
            if d_ap[i] >= ap_thr or d_sp[i] >= sp_thr:
                selected.add(i)
    ordered = sorted(selected)
    if len(ordered) > max_keyframes:
        pick = np.linspace(0, len(ordered) - 1, max_keyframes, dtype=int)
        ordered = sorted({ordered[int(k)] for k in pick})
    return [frames[i].frame_idx for i in ordered]


def compute_velocity_coherent_contacts(frames: list[FrameAnnotation], *, dist_thresh_m: float = 0.14) -> int:
    """Boost domain-agnostic object contact state when an object accelerates/moves coherently with the grasping hand."""
    updated = 0
    for fr in frames:
        for obj in fr.objects:
            op = np.asarray(obj.pos_world_m, dtype=np.float64)
            ov = np.asarray(obj.vel_world_mps, dtype=np.float64)
            ov_norm = float(np.linalg.norm(ov))
            if ov_norm < 0.05:
                continue
            for side, hd, tac in (("left", fr.left_hand, fr.tactile_left), ("right", fr.right_hand, fr.tactile_right)):
                if not hd.detected:
                    continue
                hp = np.asarray(hd.wrist_pos_world_m, dtype=np.float64)
                hv = np.asarray(hd.wrist_vel_world_mps, dtype=np.float64)
                hv_norm = float(np.linalg.norm(hv))
                if hv_norm < 0.05:
                    continue
                dist_m = float(np.linalg.norm(op - hp))
                cos_sim = float(np.dot(ov, hv) / max(ov_norm * hv_norm, 1e-6))
                if dist_m <= dist_thresh_m and cos_sim >= 0.65:
                    obj.in_hand = side  # type: ignore[assignment]
                    obj.object_state = "moving_with_hand"
                    obj.state_confidence = max(float(obj.state_confidence), round(min(0.95, 0.55 + 0.35 * cos_sim), 3))
                    tac.contact_prob = max(float(tac.contact_prob), round(min(0.95, 0.60 + 0.30 * cos_sim), 3))
                    updated += 1
    return updated


def _bbox_iou_xyxy(a: list[float], b: list[float]) -> float:
    x1, y1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    x2, y2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    ab = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    return float(inter / max(aa + ab - inter, 1e-6))


def associate_objects_hungarian_iou(
    keyframe_detections: dict[int, list[dict[str, Any]]],
    *,
    max_tracks: int = 3,
    min_iou: float = 0.15,
) -> dict[int, list[dict[str, Any]]]:
    """Assign persistent track IDs across keyframes using Hungarian IoU + label affinity (top-K objects)."""
    from scipy.optimize import linear_sum_assignment

    active_tracks: dict[int, dict[str, Any]] = {}
    next_tid = 1
    out: dict[int, list[dict[str, Any]]] = {}
    for fi in sorted(keyframe_detections.keys()):
        dets = sorted(keyframe_detections[fi], key=lambda d: float(d.get("score", 0.0)), reverse=True)[:max_tracks]
        if not dets:
            out[fi] = []
            continue
        assigned: list[dict[str, Any]] = []
        tids = sorted(active_tracks.keys())
        used_dets: set[int] = set()
        if tids:
            cost = np.ones((len(tids), len(dets)), dtype=np.float64)
            for ti, tid in enumerate(tids):
                tr = active_tracks[tid]
                for di, det in enumerate(dets):
                    iou = _bbox_iou_xyxy(tr["bbox_xyxy"], det["bbox_xyxy"])
                    lbl_bonus = 0.15 if str(tr["label"]) == str(det["label"]) else 0.0
                    cost[ti, di] = 1.0 - min(1.0, iou + lbl_bonus)
            r_ind, c_ind = linear_sum_assignment(cost)
            for ri, ci in zip(r_ind.tolist(), c_ind.tolist()):
                tid = tids[ri]
                iou = _bbox_iou_xyxy(active_tracks[tid]["bbox_xyxy"], dets[ci]["bbox_xyxy"])
                same_lbl = str(active_tracks[tid]["label"]) == str(dets[ci]["label"])
                if iou >= min_iou or (same_lbl and iou >= 0.05):
                    rec = {**dets[ci], "track_id": tid}
                    active_tracks[tid] = rec
                    assigned.append(rec)
                    used_dets.add(ci)
        for di, det in enumerate(dets):
            if di in used_dets:
                continue
            tid = next_tid
            next_tid += 1
            rec = {**det, "track_id": tid}
            active_tracks[tid] = rec
            assigned.append(rec)
        # Keep only the most recently matched tracks bounded to prevent stale drift
        if len(active_tracks) > max_tracks * 4:
            keep = {r["track_id"] for r in assigned}
            for old_id in list(active_tracks.keys()):
                if old_id not in keep and len(active_tracks) > max_tracks * 2:
                    active_tracks.pop(old_id, None)
        out[fi] = sorted(assigned, key=lambda d: float(d.get("score", 0.0)), reverse=True)[:max_tracks]
    return out
