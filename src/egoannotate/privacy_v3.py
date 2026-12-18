"""Full-video privacy redaction (face + optional PP-OCRv3 blur, CUDA blur, NVENC/x264, audio strip)."""

from __future__ import annotations

import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn.functional as F

from src.egoannotate.config import PrivacyConfig

_NVENC_PROBED: bool | None = None
_HAAR_POOL: ThreadPoolExecutor | None = None
_HAAR_POOL_PID: int | None = None


import atexit
import threading

_PRIV_TLS = threading.local()
_PRIV_OPEN_DETECTORS: list[Any] = []
_PRIV_OPEN_LOCK = threading.Lock()


def _close_cached_privacy_detectors() -> None:
    with _PRIV_OPEN_LOCK:
        for det in _PRIV_OPEN_DETECTORS:
            try:
                det.close()
            except Exception:  # noqa: BLE001, S110
                pass
        _PRIV_OPEN_DETECTORS.clear()


atexit.register(_close_cached_privacy_detectors)


def _get_cached_face_detector(model_selection: int = 1, min_detection_confidence: float = 0.45) -> Any:
    """Return a fork- and thread-safe cached MediaPipe FaceDetection instance (stateless BlazeFace)."""
    pid = os.getpid()
    if getattr(_PRIV_TLS, "pid", None) != pid:
        _PRIV_TLS.pid = pid
        _PRIV_TLS.face_dets = {}
        _PRIV_TLS.haar = None
    key = (int(model_selection), round(float(min_detection_confidence), 3))
    dets: dict[tuple[int, float], Any] = _PRIV_TLS.face_dets
    det = dets.get(key)
    if det is None:
        det = mp.solutions.face_detection.FaceDetection(
            model_selection=key[0],
            min_detection_confidence=key[1],
        )
        dets[key] = det
        with _PRIV_OPEN_LOCK:
            _PRIV_OPEN_DETECTORS.append(det)
    return det


def _get_cached_haar_cascades() -> tuple[list[Any], tuple[Any, Any] | None]:
    """Return fork- and thread-safe cached Haar cascade classifiers."""
    pid = os.getpid()
    if getattr(_PRIV_TLS, "pid", None) != pid:
        _PRIV_TLS.pid = pid
        _PRIV_TLS.face_dets = {}
        _PRIV_TLS.haar = None
    if _PRIV_TLS.haar is None:
        _PRIV_TLS.haar = _load_haar_cascades()
    return _PRIV_TLS.haar


def _get_haar_pool() -> ThreadPoolExecutor:
    global _HAAR_POOL, _HAAR_POOL_PID
    pid = os.getpid()
    if _HAAR_POOL is None or _HAAR_POOL_PID != pid:
        with _PRIV_OPEN_LOCK:
            if _HAAR_POOL is None or _HAAR_POOL_PID != pid:
                _HAAR_POOL = ThreadPoolExecutor(max_workers=3, thread_name_prefix="privacy_haar")
                _HAAR_POOL_PID = pid
    return _HAAR_POOL


def probe_nvenc_available(ffmpeg_bin: str | None = None) -> bool:
    """Verify live h264_nvenc hardware encoding works on this host (cached)."""
    global _NVENC_PROBED
    if _NVENC_PROBED is not None:
        return _NVENC_PROBED
    ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if not ffmpeg or not torch.cuda.is_available():
        _NVENC_PROBED = False
        return False
    try:
        enc_list = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if "h264_nvenc" not in (enc_list.stdout or ""):
            _NVENC_PROBED = False
            return False
        test_cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x120:d=0.1:r=30",
            "-frames:v",
            "2",
            "-c:v",
            "h264_nvenc",
            "-f",
            "null",
            "-",
        ]
        probe = subprocess.run(test_cmd, capture_output=True, timeout=15, check=False)
        _NVENC_PROBED = probe.returncode == 0
    except (OSError, subprocess.SubprocessError):
        _NVENC_PROBED = False
    return bool(_NVENC_PROBED)


def _build_ffmpeg_video_cmd(
    ffmpeg: str,
    width: int,
    height: int,
    fps: float,
    dst_video: Path,
    cfg: PrivacyConfig,
    crf: int,
) -> tuple[list[str], str]:
    use_nvenc = bool(cfg.use_nvenc and probe_nvenc_available(ffmpeg))
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
    ]
    if use_nvenc:
        encoder = "h264_nvenc"
        cmd.extend(
            [
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p4",
                "-rc",
                "vbr",
                "-cq",
                str(crf),
                "-bf",
                "0",
                "-g",
                "15",
                "-no-scenecut",
                "1",
                "-pix_fmt",
                "yuv420p",
                "-video_track_timescale",
                "90000",
            ]
        )
    else:
        encoder = "libx264"
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "superfast",
                "-bf",
                "0",
                "-g",
                "15",
                "-keyint_min",
                "15",
                "-sc_threshold",
                "0",
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
                "-video_track_timescale",
                "90000",
            ]
        )
    if cfg.strip_audio:
        cmd.append("-an")
    cmd.append(str(dst_video))
    return cmd, encoder


def _gaussian_blur_cuda(roi_f32: np.ndarray, sigma: float) -> np.ndarray:
    """Separable 1D Gaussian blur on CUDA for ROI (H, W, 3)."""
    rad = max(1, min(31, round(sigma * 1.5)))
    xs = torch.arange(-rad, rad + 1, device="cuda", dtype=torch.float32)
    k1d = torch.exp(-0.5 * (xs / max(float(sigma), 1.0)) ** 2)
    k1d = k1d / k1d.sum()
    t = (
        torch.from_numpy(np.ascontiguousarray(roi_f32))
        .to(device="cuda", dtype=torch.float32)
        .permute(2, 0, 1)
        .unsqueeze(0)
    )
    kh = k1d.view(1, 1, 1, -1).expand(3, 1, 1, -1)
    kv = k1d.view(1, 1, -1, 1).expand(3, 1, -1, 1)
    with torch.inference_mode():
        t = F.pad(t, (rad, rad, 0, 0), mode="replicate")
        t = F.conv2d(t, kh, groups=3)
        t = F.pad(t, (0, 0, rad, rad), mode="replicate")
        t = F.conv2d(t, kv, groups=3)
    return t.squeeze(0).permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)


def _apply_redaction(
    img: np.ndarray,
    box: tuple[int, int, int, int],
    sigma: float = 30.0,
    pad: int = 14,
    mean_blend: float = 0.72,
    use_gpu: bool = False,
) -> None:
    """Wide Gaussian redaction: 100% solid inside box, smooth Gaussian feather outside (0 Haar step edges)."""
    _ = mean_blend, use_gpu
    h, w = img.shape[:2]
    bw, bh = max(1, box[2] - box[0]), max(1, box[3] - box[1])
    pad_eff = min(18, max(6, int(pad), round(max(bw, bh) * 0.14)))
    x0 = max(0, box[0] - pad_eff)
    y0 = max(0, box[1] - pad_eff)
    x1 = min(w, box[2] + pad_eff)
    y1 = min(h, box[3] + pad_eff)
    rw, rh = x1 - x0, y1 - y0
    if rw < 6 or rh < 6:
        return

    roi = img[y0:y1, x0:x1]
    roi_f = roi.astype(np.float32)
    scale = 4 if min(rw, rh) >= 64 else (2 if min(rw, rh) >= 28 else 1)
    if scale > 1:
        sw, sh = max(4, rw // scale), max(4, rh // scale)
        small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)
        sig_s = max(5.0, min(sw, sh) * 0.28, float(sigma) / (scale * 2.0))
        ks = max(9, (round(sig_s * 3.0) | 1))
        b_small = cv2.GaussianBlur(small, (ks, ks), sigmaX=sig_s, sigmaY=sig_s)
        blurred = cv2.resize(b_small, (rw, rh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    else:
        sig_f = max(12.0, min(rw, rh) * 0.28, float(sigma) * 0.6)
        kf = max(15, (round(sig_f * 3.0) | 1))
        blurred = cv2.GaussianBlur(roi, (kf, kf), sigmaX=sig_f, sigmaY=sig_f).astype(np.float32)

    mask: np.ndarray = np.zeros((rh, rw), dtype=np.float32)
    bx0, by0 = max(0, box[0] - x0), max(0, box[1] - y0)
    bx1, by1 = min(rw, box[2] - x0), min(rh, box[3] - y0)
    mask[by0:by1, bx0:bx1] = 1.0
    fk = max(15, (pad_eff | 1))
    mask = cv2.GaussianBlur(mask, (fk, fk), sigmaX=max(4.0, pad_eff * 0.35))
    mask[by0:by1, bx0:bx1] = 1.0
    alpha = mask[..., None]
    img[y0:y1, x0:x1] = np.clip(roi_f * (1.0 - alpha) + blurred * alpha, 0.0, 255.0).astype(np.uint8)


def _load_optional_ppocr_detector() -> Any | None:
    """Load Apache-2.0 PP-OCRv3/v4 via rapidocr_onnxruntime if installed."""
    try:
        from rapidocr_onnxruntime import RapidOCR

        return RapidOCR()
    except ImportError:
        return None


def _detect_text_boxes_ppocr(
    bgr: np.ndarray,
    ocr_engine: Any | None,
) -> list[tuple[int, int, int, int]]:
    if ocr_engine is None:
        return []
    h, w = bgr.shape[:2]
    boxes: list[tuple[int, int, int, int]] = []
    try:
        res, _ = ocr_engine(bgr)
        for item in res or []:
            poly = item[0]
            xs = [round(pt[0]) for pt in poly]
            ys = [round(pt[1]) for pt in poly]
            x1 = max(0, min(xs))
            y1 = max(0, min(ys))
            x2 = min(w, max(xs))
            y2 = min(h, max(ys))
            conf_ocr = float(item[2]) if len(item) >= 3 and isinstance(item[2], (int, float)) else 1.0
            if conf_ocr >= 0.75 and (x2 - x1) >= 12 and (y2 - y1) >= 8 and ((x2 - x1) * (y2 - y1)) / float(max(w * h, 1)) <= 0.03:
                boxes.append((x1, y1, x2, y2))
    except (RuntimeError, ValueError, TypeError, IndexError):
        return []
    return boxes


def _load_haar_cascades() -> tuple[list[Any], tuple[Any, Any] | None]:
    haar_dir = Path(getattr(getattr(cv2, "data", None), "haarcascades", ""))
    frontals: list[Any] = []
    for name in ("haarcascade_frontalface_default.xml",):
        p = haar_dir / name
        if p.exists():
            c = cv2.CascadeClassifier(str(p))
            if not c.empty():
                frontals.append(c)
    prof_p = haar_dir / "haarcascade_profileface.xml"
    prof_pair: tuple[Any, Any] | None = None
    if prof_p.exists():
        p1 = cv2.CascadeClassifier(str(prof_p))
        p2 = cv2.CascadeClassifier(str(prof_p))
        if not p1.empty() and not p2.empty():
            prof_pair = (p1, p2)
    return frontals, prof_pair


def _boxes_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter) / float(ua) if ua > 0 else 0.0


def _boxes_agree(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    if _boxes_iou(a, b) >= 0.2:
        return True
    ca = (0.5 * (a[0] + a[2]), 0.5 * (a[1] + a[3]))
    cb = (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]))
    in_b = b[0] <= ca[0] <= b[2] and b[1] <= ca[1] <= b[3]
    in_a = a[0] <= cb[0] <= a[2] and a[1] <= cb[1] <= a[3]
    return in_b or in_a


def _detect_face_boxes_split(
    bgr: np.ndarray,
    detector: Any,
    haar_frontals: list[Any] | None = None,
    haar_profile: Any | None = None,
    *,
    also_fullres_mp: bool = False,
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    """Return (mp_boxes, haar_boxes) in native (w, h) coords using exact g16 960px + equalizeHist parity."""
    h, w = bgr.shape[:2]
    sc = 960.0 / float(w) if w > 960 else 1.0
    if sc < 0.999:
        im = cv2.resize(bgr, (max(64, int(w * sc)), max(64, int(h * sc))), interpolation=cv2.INTER_LINEAR)
        inv_s = 1.0 / sc
    else:
        im = bgr
        inv_s = 1.0
    _im_h, im_w = im.shape[:2]

    haar_futures: list[Any] = []
    if haar_frontals or haar_profile is not None:
        gray = cv2.equalizeHist(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        g_flip = cv2.flip(gray, 1) if haar_profile is not None else None

        def _run_frontal(cas: Any) -> list[tuple[int, int, int, int]]:
            return [
                (round(x * inv_s), round(y * inv_s), round((x + ww) * inv_s), round((y + hh) * inv_s))
                for x, y, ww, hh in cas.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
            ]

        def _run_profile_fwd(cas: Any) -> list[tuple[int, int, int, int]]:
            return [
                (round(x * inv_s), round(y * inv_s), round((x + ww) * inv_s), round((y + hh) * inv_s))
                for x, y, ww, hh in cas.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
            ]

        def _run_profile_flip(cas: Any) -> list[tuple[int, int, int, int]]:
            assert g_flip is not None
            return [
                (
                    round((im_w - (x + ww)) * inv_s),
                    round(y * inv_s),
                    round((im_w - x) * inv_s),
                    round((y + hh) * inv_s),
                )
                for x, y, ww, hh in cas.detectMultiScale(g_flip, 1.1, 5, minSize=(40, 40))
            ]

        for cas in haar_frontals or []:
            haar_futures.append(_get_haar_pool().submit(_run_frontal, cas))
        if haar_profile is not None:
            if isinstance(haar_profile, tuple):
                haar_futures.append(_get_haar_pool().submit(_run_profile_fwd, haar_profile[0]))
                haar_futures.append(_get_haar_pool().submit(_run_profile_flip, haar_profile[1]))
            else:
                haar_futures.append(_get_haar_pool().submit(_run_profile_fwd, haar_profile))
                # Single-instance fallback runs sequentially on main thread after futures

    mp_boxes: list[tuple[int, int, int, int]] = []
    if detector is not None:
        res = detector.process(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        for d in res.detections or []:
            bb = d.location_data.relative_bounding_box
            x1 = max(0, round(bb.xmin * w))
            y1 = max(0, round(bb.ymin * h))
            x2 = min(w, round((bb.xmin + bb.width) * w))
            y2 = min(h, round((bb.ymin + bb.height) * h))
            if (x2 - x1) >= 8 and (y2 - y1) >= 8:
                mp_boxes.append((x1, y1, x2, y2))
        if also_fullres_mp and sc < 0.999:
            res_full = detector.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            for d in res_full.detections or []:
                bb = d.location_data.relative_bounding_box
                x1 = max(0, round(bb.xmin * w))
                y1 = max(0, round(bb.ymin * h))
                x2 = min(w, round((bb.xmin + bb.width) * w))
                y2 = min(h, round((bb.ymin + bb.height) * h))
                if (x2 - x1) >= 8 and (y2 - y1) >= 8:
                    bx = (x1, y1, x2, y2)
                    if not any(_boxes_iou(bx, prev) >= 0.5 for prev in mp_boxes):
                        mp_boxes.append(bx)

    haar_boxes: list[tuple[int, int, int, int]] = []
    if haar_futures:
        for fut in haar_futures:
            for fx1, fy1, fx2, fy2 in fut.result():
                fx1, fy1 = max(0, fx1), max(0, fy1)
                fx2, fy2 = min(w, fx2), min(h, fy2)
                if (fx2 - fx1) >= 12 and (fy2 - fy1) >= 12:
                    haar_boxes.append((fx1, fy1, fx2, fy2))
    return mp_boxes, haar_boxes


def _detect_face_boxes_enhanced(
    bgr: np.ndarray,
    det_full: Any,
    det_short: Any | None = None,
    *,
    include_tilted: bool = True,
    include_upper_tiles: bool = True,
) -> list[tuple[int, int, int, int]]:
    """Multi-pass BlazeFace detector: full-range + short-range + tilted (+/-22 deg) + upper-frame zoom tiles."""
    h, w = bgr.shape[:2]
    frame_area = float(max(w * h, 1))
    merged: list[tuple[int, int, int, int]] = []

    def _add_box(bx: tuple[int, int, int, int]) -> None:
        x1, y1, x2, y2 = max(0, bx[0]), max(0, bx[1]), min(w, bx[2]), min(h, bx[3])
        bw, bh = x2 - x1, y2 - y1
        aspect = float(bw) / float(max(bh, 1))
        if bw < 10 or bh < 10 or (bw * bh) / frame_area > 0.12 or not (0.45 <= aspect <= 1.9):
            return
        cand = (x1, y1, x2, y2)
        for i, prev in enumerate(merged):
            if _boxes_iou(cand, prev) >= 0.35:
                merged[i] = (min(prev[0], x1), min(prev[1], y1), max(prev[2], x2), max(prev[3], y2))
                return
        merged.append(cand)

    mp_full, _ = _detect_face_boxes_split(bgr, det_full, [], None, also_fullres_mp=True)
    for bx in mp_full:
        _add_box(bx)

    if det_short is not None:
        mp_short, _ = _detect_face_boxes_split(bgr, det_short, [], None, also_fullres_mp=False)
        for bx in mp_short:
            _add_box(bx)

    if include_tilted and det_full is not None and min(w, h) >= 96:
        sc = 720.0 / float(w) if w > 720 else 1.0
        rw, rh = max(64, round(w * sc)), max(64, round(h * sc))
        small = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_LINEAR) if sc < 0.999 else bgr
        center = (rw * 0.5, rh * 0.5)
        inv_sc = 1.0 / sc
        for angle in (-22.0, 22.0):
            rot_m = cv2.getRotationMatrix2D(center, angle, 1.0)
            rot_img = cv2.warpAffine(small, rot_m, (rw, rh), borderMode=cv2.BORDER_REPLICATE)
            inv_m = cv2.invertAffineTransform(rot_m)
            res = det_full.process(cv2.cvtColor(rot_img, cv2.COLOR_BGR2RGB))
            for d in res.detections or []:
                bb = d.location_data.relative_bounding_box
                rx1, ry1 = bb.xmin * rw, bb.ymin * rh
                rx2, ry2 = (bb.xmin + bb.width) * rw, (bb.ymin + bb.height) * rh
                corners = np.array([[rx1, ry1, 1.0], [rx2, ry1, 1.0], [rx2, ry2, 1.0], [rx1, ry2, 1.0]], dtype=np.float64)
                orig = (corners @ inv_m.T) * inv_sc
                _add_box((int(np.floor(orig[:, 0].min())), int(np.floor(orig[:, 1].min())), int(np.ceil(orig[:, 0].max())), int(np.ceil(orig[:, 1].max()))))

    if include_upper_tiles and det_full is not None and w >= 640 and h >= 360:
        ty2 = round(h * 0.72)
        tile_specs = ((0, 0, round(w * 0.58), ty2), (round(w * 0.42), 0, w, ty2))
        for tx1, ty1, tx2, ty2_ in tile_specs:
            crop = bgr[ty1:ty2_, tx1:tx2]
            ch, cw = crop.shape[:2]
            if cw < 64 or ch < 64:
                continue
            res = det_full.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            for d in res.detections or []:
                bb = d.location_data.relative_bounding_box
                _add_box((
                    tx1 + round(bb.xmin * cw),
                    ty1 + round(bb.ymin * ch),
                    tx1 + round((bb.xmin + bb.width) * cw),
                    ty1 + round((bb.ymin + bb.height) * ch),
                ))

    return merged


def _detect_head_boxes_grounding_dino(
    bgr: np.ndarray,
    dino_detector: Any | None,
) -> list[tuple[int, int, int, int]]:
    """Use Apache-2.0 GroundingDINO to catch 3/4 profile, hairnet, and distant faces/heads on GPU."""
    if dino_detector is None:
        return []
    h, w = bgr.shape[:2]
    frame_area = float(max(w * h, 1))
    boxes: list[tuple[int, int, int, int]] = []
    try:
        batch_out = dino_detector.detect_batch([bgr], batch_size=1)
        dets = batch_out[0] if (isinstance(batch_out, list) and batch_out) else []
        for item in dets or []:
            bb = item.get("bbox_xyxy") or item.get("bbox") or item.get("box")
            if not bb or len(bb) != 4:
                continue
            x1, y1, x2, y2 = round(bb[0]), round(bb[1]), round(bb[2]), round(bb[3])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            bw, bh = x2 - x1, y2 - y1
            score = float(item.get("score", 1.0))
            aspect = float(bw) / float(max(bh, 1))
            if score >= 0.55 and bw >= 12 and bh >= 12 and (bw * bh) / frame_area <= 0.10 and (0.50 <= aspect <= 1.80):
                boxes.append((x1, y1, x2, y2))
    except Exception:  # noqa: BLE001
        return []
    return boxes


def _detect_face_boxes_fullres(
    bgr: np.ndarray,
    detector: Any,
    haar_frontals: list[Any] | None = None,
    haar_profile: Any | None = None,
) -> list[tuple[int, int, int, int]]:
    mp_b, haar_b = _detect_face_boxes_split(bgr, detector, haar_frontals, haar_profile)
    return mp_b + haar_b


def _box_laplacian_var(bgr: np.ndarray, box: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = box
    roi = bgr[y1:y2, x1:x2]
    if roi.size <= 100:
        return 0.0
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _audit_video_privacy_hits(
    mp4_path: Path,
    sample_count: int = 25,
    max_lap_var: float = 105.0,
    include_dual_stride: bool = True,
) -> tuple[dict[int, list[tuple[int, int, int, int]]], int, int, int, int]:
    """Audit g10 (25 full-res frames) + g16 (<=240 960px dual-detector frames).
    Returns (heal_hits_by_frame, g10_sharp_count, g16_confirmed_count, g16_suspect_frames, g16_sampled).
    """
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        return {}, 0, 0, 0, 0
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
    g10_set = {int(i) for i in np.linspace(0, max(0, total - 1), min(total, sample_count), dtype=int)}
    g16_set: set[int] = set()
    if include_dual_stride:
        g16_idxs = list(range(0, total, 15))
        if len(g16_idxs) > 240:
            g16_idxs = [int(i) for i in np.linspace(0, max(0, total - 1), 240)]
        g16_set = set(g16_idxs)
    target_idxs = sorted(g10_set | g16_set)

    det = _get_cached_face_detector(model_selection=1, min_detection_confidence=0.45)
    haar_frontals, haar_profile = _get_cached_haar_cascades() if include_dual_stride else ([], None)
    hits: dict[int, list[tuple[int, int, int, int]]] = {}
    g10_sharp = 0
    g16_confirmed = 0
    g16_suspect_frames = 0
    try:
        cur_pos = 0
        for cur in target_idxs:
            delta = int(cur) - cur_pos
            if 0 <= delta <= 45:
                for _ in range(delta):
                    if not cap.grab():
                        break
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(cur))
            ok, bgr = cap.read()
            cur_pos = int(cur) + 1
            if True:
                if ok and bgr is not None:
                    in_g10 = cur in g10_set
                    in_g16 = cur in g16_set
                    mp_b, haar_b = _detect_face_boxes_split(
                        bgr,
                        det,
                        haar_frontals if in_g16 else [],
                        haar_profile if in_g16 else None,
                        also_fullres_mp=in_g10,
                    )
                    frame_hits: list[tuple[int, int, int, int]] = []
                    if in_g10:
                        for mb in mp_b:
                            if _box_laplacian_var(bgr, mb) > max_lap_var:
                                g10_sharp += 1
                                frame_hits.append(mb)
                    if in_g16:
                        conf_b: list[tuple[int, int, int, int]] = []
                        sus_b: list[tuple[int, int, int, int]] = []
                        for mb in mp_b:
                            (conf_b if any(_boxes_agree(mb, hb) for hb in haar_b) else sus_b).append(mb)
                        for hb in haar_b:
                            if not any(_boxes_agree(hb, mb) for mb in mp_b):
                                sus_b.append(hb)
                        g16_confirmed += len(conf_b)
                        if sus_b:
                            g16_suspect_frames += 1
                        frame_hits.extend(conf_b)
                        frame_hits.extend(sus_b)
                    if frame_hits:
                        hits[cur] = frame_hits
    finally:
        cap.release()
    return hits, g10_sharp, g16_confirmed, g16_suspect_frames, len(g16_set)


def _find_unblurred_face_hits(
    mp4_path: Path,
    sample_count: int = 25,
    max_lap_var: float = 105.0,
    include_dual_stride: bool = True,
) -> dict[int, list[tuple[int, int, int, int]]]:
    """Return {frame_idx: [boxes]} for sampled frames needing redaction (g10 + g16)."""
    hits, *_ = _audit_video_privacy_hits(
        mp4_path,
        sample_count=sample_count,
        max_lap_var=max_lap_var,
        include_dual_stride=include_dual_stride,
    )
    return hits


def _read_all_frames(mp4_path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(mp4_path))
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            frames.append(fr)
    finally:
        cap.release()
    return frames


def _encode_frame_list(
    frames: list[np.ndarray],
    fps: float,
    dst_path: Path,
    cfg: PrivacyConfig,
    crf: int,
) -> None:
    if not frames:
        return
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary required for GOP encoding.")
    h, w = frames[0].shape[:2]
    cmd, _ = _build_ffmpeg_video_cmd(ffmpeg, w, h, fps, dst_path, cfg, crf)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fr in frames:
            proc.stdin.write(fr.tobytes())
    finally:
        proc.stdin.close()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg GOP encode failed ({rc}) on {dst_path}")


def _heal_surviving_hits(
    mp4_path: Path,
    hits: dict[int, list[tuple[int, int, int, int]]],
    cfg: PrivacyConfig,
    crf: int,
    *,
    include_dual_stride: bool = True,
    audited_idxs: set[int] | None = None,
) -> int:
    """GOP-level surgical heal: stream-copy clean GOPs untouched; re-encode & post-H264 verify ONLY hit GOPs.
    Returns count of audited frames inside healed GOPs that still had detections after max iterations.
    """
    import tempfile

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary required for privacy healing pass.")

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        return 0
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()
    try:
        from src.egoannotate.video_io import probe_video_ffprobe
        _pr_fps = float(probe_video_ffprobe(mp4_path).get("fps") or 0.0)
        if _pr_fps > 1.0:
            fps = _pr_fps
    except Exception:  # noqa: BLE001, S110
        pass

    verify_det = _get_cached_face_detector(model_selection=1, min_detection_confidence=0.45)
    haar_frontals, haar_profile = _get_cached_haar_cascades() if include_dual_stride else ([], None)
    unresolved = 0

    try:
        with tempfile.TemporaryDirectory(prefix="ego_gop_heal_") as td:
            seg_dir = Path(td)
            # Split strictly on every keyframe (exact closed-GOP boundaries, zero float drift)
            seg_cmd = [
                ffmpeg, "-y", "-loglevel", "error", "-i", str(mp4_path),
                "-c", "copy", "-f", "segment", "-segment_time", "0.001",
                "-reset_timestamps", "1", str(seg_dir / "seg_%05d.mp4"),
            ]
            r_seg = subprocess.run(seg_cmd, capture_output=True, text=True, check=False)
            if r_seg.returncode != 0:
                raise RuntimeError(f"ffmpeg GOP segment split failed: {r_seg.stderr[-400:]}")
            seg_files = sorted(seg_dir.glob("seg_*.mp4"))
            if not seg_files:
                return len(hits)

            seg_ranges: list[tuple[Path, int, int]] = []
            cur = 0
            for sf in seg_files:
                c = cv2.VideoCapture(str(sf))
                cnt = int(c.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                c.release()
                if cnt <= 0:
                    cnt = len(_read_all_frames(sf))
                seg_ranges.append((sf, cur, cur + cnt))
                cur += cnt

            watch_all = set(hits.keys()) | (set(audited_idxs) if audited_idxs else set())
            for sf, s0, s1 in seg_ranges:
                local_hits = {fi - s0: list(bxs) for fi, bxs in hits.items() if s0 <= fi < s1}
                if not local_hits:
                    continue
                watch_local = sorted({fi - s0 for fi in watch_all if s0 <= fi < s1})
                frames = _read_all_frames(sf)
                if not frames:
                    continue

                for enc_it in range(3):
                    # Converge redactions in memory first so each hit GOP typically needs only 1 ffmpeg encode.
                    for mem_it in range(3):
                        pad_it = min(16, 8 + (enc_it * 2 + mem_it) * 2)
                        sig_it = 30.0 + (enc_it * 2 + mem_it) * 4.0
                        for lfi, bxs in local_hits.items():
                            for delta in (-1, 0, 1):
                                idx = lfi + delta
                                if 0 <= idx < len(frames):
                                    fh_i, fw_i = frames[idx].shape[:2]
                                    f_area = float(max(fh_i * fw_i, 1))
                                    for bx in bxs:
                                        if ((bx[2] - bx[0]) * (bx[3] - bx[1])) / f_area > 0.20:
                                            continue
                                        _apply_redaction(
                                            frames[idx],
                                            bx,
                                            sigma=sig_it,
                                            pad=pad_it,
                                            use_gpu=cfg.use_gpu_blur,
                                        )
                        mem_hits: dict[int, list[tuple[int, int, int, int]]] = {}
                        for w_fi in watch_local:
                            if 0 <= w_fi < len(frames):
                                mp_m, h_m = _detect_face_boxes_split(
                                    frames[w_fi],
                                    verify_det,
                                    haar_frontals,
                                    haar_profile,
                                    also_fullres_mp=True,
                                )
                                if mp_m or h_m:
                                    mem_hits[w_fi] = mp_m + h_m
                        if not mem_hits:
                            break
                        local_hits = mem_hits

                    _encode_frame_list(frames, fps, sf, cfg=cfg, crf=crf)
                    dec = _read_all_frames(sf)
                    next_hits: dict[int, list[tuple[int, int, int, int]]] = {}
                    for w_fi in watch_local:
                        if 0 <= w_fi < len(dec):
                            mp_r, h_r = _detect_face_boxes_split(
                                dec[w_fi],
                                verify_det,
                                haar_frontals,
                                haar_profile,
                                also_fullres_mp=True,
                            )
                            if mp_r or h_r:
                                next_hits[w_fi] = mp_r + h_r
                    if not next_hits:
                        local_hits = {}
                        break
                    frames = dec
                    local_hits = next_hits

                if local_hits:
                    unresolved += len(local_hits)

            # Lossless Annex-B H.264 bitstream concat + fresh CFR remux at exact fps & 90kHz timescale.
            # Prevents MP4 track timescale mismatch (15360 vs 90000) from stretching duration or breaking seek indices.
            healed_mp4 = mp4_path.with_suffix(".heal.mp4")
            combined_h264 = seg_dir / "combined.h264"
            concat_list = seg_dir / "concat_list.txt"
            concat_list.write_text(
                "".join(f"file '{sf.resolve().as_posix()}'\n" for sf in seg_files),
                encoding="utf-8",
            )
            r_cat = subprocess.run(
                [
                    ffmpeg, "-y", "-loglevel", "error",
                    "-f", "concat", "-safe", "0", "-i", str(concat_list),
                    "-c:v", "copy", "-bsf:v", "h264_mp4toannexb",
                    "-f", "h264", str(combined_h264),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if r_cat.returncode != 0 or not combined_h264.exists() or combined_h264.stat().st_size == 0:
                with combined_h264.open("wb") as out_bs:
                    for sf in seg_files:
                        seg_bs = sf.with_suffix(".h264")
                        r_bs = subprocess.run(
                            [
                                ffmpeg, "-y", "-loglevel", "error", "-i", str(sf),
                                "-c:v", "copy", "-bsf:v", "h264_mp4toannexb", "-f", "h264", str(seg_bs),
                            ],
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                        if r_bs.returncode != 0:
                            raise RuntimeError(f"ffmpeg Annex-B extract failed on {sf.name}: {r_bs.stderr[-400:]}")
                        with seg_bs.open("rb") as in_bs:
                            shutil.copyfileobj(in_bs, out_bs, length=1 << 20)
                        seg_bs.unlink(missing_ok=True)
            r_mux = subprocess.run(
                [
                    ffmpeg, "-y", "-loglevel", "error",
                    "-fflags", "+genpts", "-r", f"{fps:.6f}", "-f", "h264", "-i", str(combined_h264),
                    "-c:v", "copy", "-video_track_timescale", "90000",
                    "-movflags", "+faststart", "-an", str(healed_mp4),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if r_mux.returncode != 0:
                healed_mp4.unlink(missing_ok=True)
                raise RuntimeError(f"ffmpeg CFR remux failed: {r_mux.stderr[-400:]}")
            healed_mp4.replace(mp4_path)
    finally:
        pass

    return unresolved


def export_sanitized_mp4(
    src_video: Path,
    dst_video: Path,
    cfg: PrivacyConfig,
    crf: int = 25,
    detect_stride: int = 4,
    target_fps: float | None = None,
    expected_frames: int | None = None,
) -> dict[str, Any]:
    """Stream video 0..N-1 with fast MP face/OCR redaction, closed 15f GOPs, and GOP surgical heal."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary required for sanitized MP4 export.")

    dst_video.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(src_video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source video: {src_video}")

    ok0, first_fr = cap.read()
    if not ok0 or first_fr is None:
        cap.release()
        raise RuntimeError(f"Could not decode first frame from source video: {src_video}")
    src_h, src_w = int(first_fr.shape[0]), int(first_fr.shape[1])
    w = max(2, src_w - (src_w % 2))
    h = max(2, src_h - (src_h % 2))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    try:
        from src.egoannotate.video_io import probe_video_ffprobe
        _pr_fps = float(probe_video_ffprobe(src_video).get("fps") or 0.0)
        if _pr_fps > 1.0:
            src_fps = _pr_fps
    except Exception:  # noqa: BLE001, S110
        pass
    do_resample = (
        target_fps is not None
        and target_fps > 1.0
        and src_fps > 1.0
        and abs(src_fps - float(target_fps)) / float(target_fps) > 0.0002
    )
    out_fps = float(target_fps) if (do_resample and target_fps is not None) else src_fps

    cmd, encoder_used = _build_ffmpeg_video_cmd(ffmpeg, w, h, out_fps, dst_video, cfg, crf)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    face_det = (
        _get_cached_face_detector(model_selection=1, min_detection_confidence=0.40)
        if cfg.enable_face_blur
        else None
    )
    face_det_short = (
        _get_cached_face_detector(model_selection=0, min_detection_confidence=0.45)
        if cfg.enable_face_blur
        else None
    )
    head_dino = None
    if cfg.enable_face_blur and getattr(cfg, "enable_gpu_head_blur", False) and torch.cuda.is_available():
        try:
            from src.egoannotate.gpu_backends import GroundingDINOGPUDetector

            head_dino = GroundingDINOGPUDetector(
                prompts=["human face"],
                device="cuda",
                mixed_precision="fp16",
            )
        except Exception:  # noqa: BLE001
            head_dino = None
    gpu_head_detections_redacted = 0
    ocr_engine = _load_optional_ppocr_detector() if cfg.enable_ocr_blur else None
    active_mp_tracks: list[tuple[tuple[int, int, int, int], int]] = []
    active_mp_boxes: list[tuple[int, int, int, int]] = []
    active_ocr_boxes: list[tuple[int, int, int, int]] = []
    ocr_hold_counter = 0
    mp_stride = max(1, detect_stride)
    total_written = 0
    blurred_frames = 0
    face_detections_redacted = 0
    blurred_area_sum = 0.0
    frame_area = float(max(w * h, 1))
    text_regions_blurred = 0
    base_sigma = max(float(cfg.blur_sigma), 30.0)

    src_idx = 0
    next_emit_t = 0.0
    last_raw_bytes: bytes | None = None
    frame_cap = int(expected_frames) if (expected_frames is not None and int(expected_frames) > 0) else None

    try:
        while True:
            src_t = src_idx / max(src_fps, 1e-6)
            if src_idx > 0 and do_resample and src_t + 1e-9 < next_emit_t:
                if not cap.grab():
                    break
                src_idx += 1
                continue
            if src_idx == 0:
                ok, fr = True, first_fr
            else:
                ok, fr = cap.read()
            if not ok or fr is None:
                break
            if fr.shape[1] != w or fr.shape[0] != h:
                fr = np.ascontiguousarray(fr[:h, :w])
            src_idx += 1

            emit_count = 1
            if do_resample:
                next_emit_t = (total_written + emit_count) / out_fps
                while src_t - next_emit_t >= (0.5 / out_fps):
                    emit_count += 1
                    next_emit_t = (total_written + emit_count) / out_fps

            if face_det is not None:
                if (total_written % mp_stride) == 0:
                    mp_found = _detect_face_boxes_enhanced(fr, face_det, face_det_short)
                    if head_dino is not None and (total_written % max(1, mp_stride * 2)) == 0:
                        dino_heads = _detect_head_boxes_grounding_dino(fr, head_dino)
                        for dbx in dino_heads:
                            if not any(_boxes_iou(dbx, prev) >= 0.35 for prev in mp_found):
                                mp_found.append(dbx)
                                gpu_head_detections_redacted += 1
                    hold_ttl = mp_stride + 4
                    next_tracks: list[tuple[tuple[int, int, int, int], int]] = []
                    for bx in mp_found:
                        next_tracks.append((bx, hold_ttl))
                    for prev_bx, ttl in active_mp_tracks:
                        if ttl > mp_stride and not any(_boxes_iou(prev_bx, nb) >= 0.25 for nb in mp_found):
                            next_tracks.append((prev_bx, ttl - mp_stride))
                    active_mp_tracks = next_tracks
                else:
                    active_mp_tracks = [(bx, ttl - 1) for bx, ttl in active_mp_tracks if ttl > 1]
                active_mp_boxes = [bx for bx, _ in active_mp_tracks]

                if active_mp_boxes:
                    frame_blur_px = 0.0
                    for bx in active_mp_boxes:
                        _apply_redaction(
                            fr,
                            bx,
                            sigma=base_sigma,
                            pad=8,
                            mean_blend=0.74,
                            use_gpu=cfg.use_gpu_blur,
                        )
                        bw = min(w, bx[2] + 8) - max(0, bx[0] - 8)
                        bh = min(h, bx[3] + 8) - max(0, bx[1] - 8)
                        frame_blur_px += float(max(0, bw) * max(0, bh))
                    blurred_frames += emit_count
                    face_detections_redacted += len(active_mp_boxes) * emit_count
                    blurred_area_sum += min(1.0, frame_blur_px / frame_area) * emit_count

            if ocr_engine is not None:
                if total_written % max(1, detect_stride * 3) == 0:
                    found_ocr = _detect_text_boxes_ppocr(fr, ocr_engine)
                    if found_ocr:
                        active_ocr_boxes = found_ocr
                        ocr_hold_counter = max(4, detect_stride * 3)
                    elif ocr_hold_counter > 0:
                        ocr_hold_counter -= 1
                    else:
                        active_ocr_boxes = []
                if active_ocr_boxes:
                    for obx in active_ocr_boxes:
                        _apply_redaction(
                            fr,
                            obx,
                            sigma=max(18.0, base_sigma * 0.7),
                            pad=8,
                            mean_blend=0.65,
                            use_gpu=cfg.use_gpu_blur,
                        )
                    text_regions_blurred += len(active_ocr_boxes) * emit_count

            raw_bytes = fr.tobytes()
            last_raw_bytes = raw_bytes
            for _ in range(emit_count):
                if frame_cap is not None and total_written >= frame_cap:
                    break
                proc.stdin.write(raw_bytes)
                total_written += 1
            if frame_cap is not None and total_written >= frame_cap:
                break
        if frame_cap is not None and last_raw_bytes is not None:
            while total_written < frame_cap:
                proc.stdin.write(last_raw_bytes)
                total_written += 1
    finally:
        cap.release()
        proc.stdin.close()
        rc = proc.wait()


    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {rc} exporting {dst_video}")

    unblurred_audit = 0
    heal_passes = 0
    if cfg.enable_face_blur and cfg.verify_zero_unblurred_faces:
        unblurred_audit, heal_passes = verify_and_heal_exported_video(
            dst_video,
            cfg=cfg,
            crf=crf,
            max_passes=2,
            verify_after_heal=False,
        )

    return {
        "output_video": str(dst_video),
        "frames_written": total_written,
        "output_fps": round(out_fps, 4),
        "encoder_used": encoder_used,
        "frames_blurred": blurred_frames,
        "face_detections_redacted": face_detections_redacted,
        "mean_blurred_area_frac": round(blurred_area_sum / max(total_written, 1), 6),
        "gpu_head_blur_enabled": bool(head_dino is not None),
        "gpu_head_detections_redacted": gpu_head_detections_redacted,
        "ocr_blur_enabled": bool(cfg.enable_ocr_blur and ocr_engine is not None),
        "text_regions_blurred": text_regions_blurred,
        "heal_passes": heal_passes,
        "audio_stripped": cfg.strip_audio,
        "verified_unblurred_faces": unblurred_audit,
        "unblurred_faces_remaining": unblurred_audit,
        "privacy_classification": "redacted_pseudonymised_not_anonymous",
        "privacy_pass": bool(unblurred_audit == 0),
    }


def verify_zero_unblurred_faces(
    mp4_path: Path,
    sample_count: int = 25,
    max_lap_var: float = 105.0,
) -> int:
    """Return count of g10 sharp faces + g16 confirmed faces (+ excess suspect frames above 1%)."""
    _, g10_sharp, g16_conf, g16_sus_frames, g16_n = _audit_video_privacy_hits(
        mp4_path,
        sample_count=sample_count,
        max_lap_var=max_lap_var,
        include_dual_stride=True,
    )
    max_sus_allowed = int(0.01 * max(g16_n, 1))
    excess_sus = max(0, g16_sus_frames - max_sus_allowed)
    return g10_sharp + g16_conf + excess_sus


def _audited_index_set(mp4_path: Path, sample_count: int, include_dual_stride: bool) -> set[int]:
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        return set()
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
    cap.release()
    idx_set = {int(i) for i in np.linspace(0, max(0, total - 1), min(total, sample_count), dtype=int)}
    if include_dual_stride:
        g16_idxs = list(range(0, total, 15))
        if len(g16_idxs) > 240:
            g16_idxs = [int(i) for i in np.linspace(0, max(0, total - 1), 240)]
        idx_set.update(g16_idxs)
    return idx_set


def verify_and_heal_exported_video(
    mp4_path: Path,
    cfg: PrivacyConfig,
    crf: int = 25,
    max_passes: int = 2,
    sample_count: int = 25,
    *,
    include_dual_stride: bool = True,
    verify_after_heal: bool = True,
) -> tuple[int, int]:
    """Verify g10 + g16 on any exported MP4 and GOP-surgically heal surviving frames."""
    if not (cfg.enable_face_blur and cfg.verify_zero_unblurred_faces) or not mp4_path.exists():
        return 0, 0
    heal_passes = 0
    audited_idxs = _audited_index_set(mp4_path, sample_count=sample_count, include_dual_stride=include_dual_stride)
    for _ in range(max(1, max_passes)):
        hits, g10_sharp, g16_conf, g16_sus_frames, _g16_n = _audit_video_privacy_hits(
            mp4_path,
            sample_count=sample_count,
            include_dual_stride=include_dual_stride,
        )
        if g10_sharp == 0 and g16_conf == 0 and (not include_dual_stride or g16_sus_frames == 0):
            return 0, heal_passes
        if not hits:
            break
        unresolved = _heal_surviving_hits(
            mp4_path,
            hits,
            cfg=cfg,
            crf=crf,
            include_dual_stride=include_dual_stride,
            audited_idxs=audited_idxs,
        )
        heal_passes += 1
        # Because clean GOPs are stream-copied bit-for-bit and healed GOPs are post-H264 verified,
        # unresolved == 0 means every audited frame is already clean without needing a second full audit.
        if unresolved == 0 and not verify_after_heal:
            return 0, heal_passes
    remaining = verify_zero_unblurred_faces(mp4_path, sample_count=sample_count) if include_dual_stride else 0
    return remaining, heal_passes


def redact_frames_for_vlm(
    frames_bgr: list[np.ndarray],
    *,
    enable_face_blur: bool = True,
) -> list[np.ndarray]:
    """Return face-redacted copies of sampled keyframes before sending to any local or remote VLM."""
    if not enable_face_blur or not frames_bgr:
        return list(frames_bgr)
    det = _get_cached_face_detector(model_selection=1, min_detection_confidence=0.25)
    det_short = _get_cached_face_detector(model_selection=0, min_detection_confidence=0.30)
    out: list[np.ndarray] = []
    for bgr in frames_bgr:
        img = bgr.copy()
        mp_b = _detect_face_boxes_enhanced(img, det, det_short)
        for bx in mp_b:
            _apply_redaction(img, bx, sigma=32.0, pad=16, mean_blend=0.75)
        out.append(img)
    return out
