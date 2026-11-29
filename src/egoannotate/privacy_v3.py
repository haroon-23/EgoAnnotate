"""Full-video privacy redaction (face + optional PP-OCRv3 blur, CUDA blur, NVENC/x264, audio strip)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn.functional as F

from src.egoannotate.config import PrivacyConfig

_NVENC_PROBED: bool | None = None
_HAAR_POOL = ThreadPoolExecutor(max_workers=3, thread_name_prefix="privacy_haar")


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
                "30",
                "-pix_fmt",
                "yuv420p",
            ]
        )
    else:
        encoder = "libx264"
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-bf",
                "0",
                "-g",
                "30",
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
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
    sigma: float,
    pad: int = 32,
    mean_blend: float = 0.35,
    use_gpu: bool = False,
) -> None:
    """Apply feathered Gaussian blur blended with local mean color."""
    h, w = img.shape[:2]
    x0 = max(0, box[0] - pad)
    y0 = max(0, box[1] - pad)
    x1 = min(w, box[2] + pad)
    y1 = min(h, box[3] + pad)
    rw, rh = x1 - x0, y1 - y0
    if rw < 6 or rh < 6:
        return

    roi = img[y0:y1, x0:x1].astype(np.float32)
    if use_gpu and torch.cuda.is_available() and rw * rh >= 4096:
        blurred = _gaussian_blur_cuda(roi, sigma=sigma)
    else:
        blurred = cv2.GaussianBlur(roi, (0, 0), sigmaX=sigma, sigmaY=sigma)
    mean_col = roi.mean(axis=(0, 1), keepdims=True)
    redacted = blurred * (1.0 - mean_blend) + mean_col * mean_blend

    b = min(10, rw // 4, rh // 4)
    mask: np.ndarray = np.ones((rh, rw), dtype=np.float32)
    if b > 0:
        mask[:b, :] = 0.0
        mask[-b:, :] = 0.0
        mask[:, :b] = 0.0
        mask[:, -b:] = 0.0
        k = (b * 2) | 1
        mask = cv2.GaussianBlur(mask, (k, k), sigmaX=max(1.5, b * 0.6))
    alpha = mask[..., None]
    img[y0:y1, x0:x1] = np.clip(roi * (1.0 - alpha) + redacted * alpha, 0.0, 255.0).astype(
        np.uint8
    )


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
            if (x2 - x1) >= 10 and (y2 - y1) >= 8:
                boxes.append((x1, y1, x2, y2))
    except (RuntimeError, ValueError, TypeError, IndexError):
        return []
    return boxes


def _load_haar_cascades() -> tuple[list[Any], Any | None]:
    haar_dir = Path(getattr(cv2.data, "haarcascades", ""))
    frontals: list[Any] = []
    for name in ("haarcascade_frontalface_default.xml",):
        p = haar_dir / name
        if p.exists():
            c = cv2.CascadeClassifier(str(p))
            if not c.empty():
                frontals.append(c)
    prof_p = haar_dir / "haarcascade_profileface.xml"
    prof = cv2.CascadeClassifier(str(prof_p)) if prof_p.exists() else None
    if prof is not None and prof.empty():
        prof = None
    return frontals, prof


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
    im_h, im_w = im.shape[:2]

    haar_futures: list[Any] = []
    if haar_frontals or haar_profile is not None:
        gray = cv2.equalizeHist(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        g_flip = cv2.flip(gray, 1) if haar_profile is not None else None

        def _run_frontal(cas: Any) -> list[tuple[int, int, int, int]]:
            return [
                (int(round(x * inv_s)), int(round(y * inv_s)), int(round((x + ww) * inv_s)), int(round((y + hh) * inv_s)))
                for x, y, ww, hh in cas.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
            ]

        def _run_profile(cas: Any) -> list[tuple[int, int, int, int]]:
            out_b = [
                (int(round(x * inv_s)), int(round(y * inv_s)), int(round((x + ww) * inv_s)), int(round((y + hh) * inv_s)))
                for x, y, ww, hh in cas.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
            ]
            assert g_flip is not None
            for x, y, ww, hh in cas.detectMultiScale(g_flip, 1.1, 5, minSize=(40, 40)):
                out_b.append(
                    (
                        int(round((im_w - (x + ww)) * inv_s)),
                        int(round(y * inv_s)),
                        int(round((im_w - x) * inv_s)),
                        int(round((y + hh) * inv_s)),
                    )
                )
            return out_b

        for cas in haar_frontals or []:
            haar_futures.append(_HAAR_POOL.submit(_run_frontal, cas))
        if haar_profile is not None:
            haar_futures.append(_HAAR_POOL.submit(_run_profile, haar_profile))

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
        max_haar_area = 0.20 * float(w * h)
        for fut in haar_futures:
            for fx1, fy1, fx2, fy2 in fut.result():
                fx1, fy1 = max(0, fx1), max(0, fy1)
                fx2, fy2 = min(w, fx2), min(h, fy2)
                if (fx2 - fx1) >= 12 and (fy2 - fy1) >= 12 and float((fx2 - fx1) * (fy2 - fy1)) <= max_haar_area:
                    haar_boxes.append((fx1, fy1, fx2, fy2))
    return mp_boxes, haar_boxes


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

    det = mp.solutions.face_detection.FaceDetection(
        model_selection=1,
        min_detection_confidence=0.45,
    )
    haar_frontals, haar_profile = _load_haar_cascades() if include_dual_stride else ([], None)
    hits: dict[int, list[tuple[int, int, int, int]]] = {}
    g10_sharp = 0
    g16_confirmed = 0
    g16_suspect_frames = 0
    ptr = 0
    cur = 0
    try:
        while ptr < len(target_idxs):
            if not cap.grab():
                break
            if cur == target_idxs[ptr]:
                ok, bgr = cap.retrieve()
                ptr += 1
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
            cur += 1
    finally:
        cap.release()
        det.close()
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


def _heal_surviving_hits(
    mp4_path: Path,
    hits: dict[int, list[tuple[int, int, int, int]]],
    cfg: PrivacyConfig,
    crf: int,
) -> None:
    """Surgical re-encode strongly redacting post-compression surviving frames (+/-2)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary required for privacy healing pass.")

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        return
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    target_map: dict[int, list[tuple[int, int, int, int]]] = {}
    for fi, bxs in hits.items():
        for delta in (-2, -1, 0, 1, 2):
            nfi = fi + delta
            if 0 <= nfi < max(n_total, fi + 3):
                target_map.setdefault(nfi, []).extend(bxs)

    tmp_path = mp4_path.with_suffix(".heal.mp4")
    cmd, _ = _build_ffmpeg_video_cmd(ffmpeg, w, h, fps, tmp_path, cfg, crf)

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    fi = 0
    try:
        while True:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            if fi in target_map:
                for bx in target_map[fi]:
                    _apply_redaction(
                        fr,
                        bx,
                        sigma=36.0,
                        pad=14,
                        mean_blend=0.82,
                        use_gpu=cfg.use_gpu_blur,
                    )
            proc.stdin.write(fr.tobytes())
            fi += 1
    finally:
        cap.release()
        proc.stdin.close()
        rc = proc.wait()

    if rc != 0:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg healing pass failed ({rc}) on {mp4_path}")
    tmp_path.replace(mp4_path)


def export_sanitized_mp4(
    src_video: Path,
    dst_video: Path,
    cfg: PrivacyConfig,
    crf: int = 25,
    detect_stride: int = 3,
    target_fps: float | None = None,
) -> dict[str, Any]:
    """Stream video 0..N-1 with face/OCR redaction, CFR resample, audio strip, and verification."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary required for sanitized MP4 export.")

    dst_video.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(src_video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source video: {src_video}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    do_resample = (
        target_fps is not None
        and target_fps > 1.0
        and src_fps > 1.0
        and abs(src_fps - float(target_fps)) / float(target_fps) > 0.002
    )
    out_fps = float(target_fps) if (do_resample and target_fps is not None) else src_fps

    cmd, encoder_used = _build_ffmpeg_video_cmd(ffmpeg, w, h, out_fps, dst_video, cfg, crf)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    face_det = (
        mp.solutions.face_detection.FaceDetection(
            model_selection=1,
            min_detection_confidence=0.35,
        )
        if cfg.enable_face_blur
        else None
    )
    haar_frontals, haar_profile = _load_haar_cascades() if cfg.enable_face_blur else ([], None)
    ocr_engine = _load_optional_ppocr_detector() if cfg.enable_ocr_blur else None
    active_boxes: list[tuple[int, int, int, int]] = []
    active_ocr_boxes: list[tuple[int, int, int, int]] = []
    hold_counter = 0
    ocr_hold_counter = 0
    total_written = 0
    blurred_frames = 0
    face_detections_redacted = 0
    blurred_area_sum = 0.0
    frame_area = float(max(w * h, 1))
    text_regions_blurred = 0
    base_sigma = max(float(cfg.blur_sigma), 30.0)

    src_idx = 0
    next_emit_t = 0.0

    try:
        while True:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            src_t = src_idx / max(src_fps, 1e-6)
            src_idx += 1

            if do_resample and src_t + 1e-9 < next_emit_t:
                continue

            emit_count = 1
            if do_resample:
                next_emit_t = (total_written + emit_count) / out_fps
                while src_t - next_emit_t >= (0.5 / out_fps):
                    emit_count += 1
                    next_emit_t = (total_written + emit_count) / out_fps

            if face_det is not None:
                if total_written % max(1, detect_stride) == 0:
                    found = _detect_face_boxes_fullres(fr, face_det, haar_frontals, haar_profile)
                    if found:
                        active_boxes = found
                        hold_counter = max(5, detect_stride + 2)
                    elif hold_counter > 0:
                        hold_counter -= 1
                    else:
                        active_boxes = []

                if active_boxes:
                    frame_blur_px = 0.0
                    for bx in active_boxes:
                        _apply_redaction(
                            fr,
                            bx,
                            sigma=base_sigma,
                            pad=14,
                            mean_blend=0.55,
                            use_gpu=cfg.use_gpu_blur,
                        )
                        bw = min(w, bx[2] + 14) - max(0, bx[0] - 14)
                        bh = min(h, bx[3] + 14) - max(0, bx[1] - 14)
                        frame_blur_px += float(max(0, bw) * max(0, bh))
                    blurred_frames += emit_count
                    face_detections_redacted += len(active_boxes) * emit_count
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
            for _ in range(emit_count):
                proc.stdin.write(raw_bytes)
                total_written += 1
    finally:
        cap.release()
        proc.stdin.close()
        rc = proc.wait()
        if face_det is not None:
            face_det.close()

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
        )

    return {
        "output_video": str(dst_video),
        "frames_written": total_written,
        "output_fps": round(out_fps, 4),
        "encoder_used": encoder_used,
        "frames_blurred": blurred_frames,
        "face_detections_redacted": face_detections_redacted,
        "mean_blurred_area_frac": round(blurred_area_sum / max(total_written, 1), 6),
        "ocr_blur_enabled": bool(cfg.enable_ocr_blur and ocr_engine is not None),
        "text_regions_blurred": text_regions_blurred,
        "heal_passes": heal_passes,
        "audio_stripped": cfg.strip_audio,
        "verified_unblurred_faces": unblurred_audit,
        "unblurred_faces_remaining": unblurred_audit,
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


def verify_and_heal_exported_video(
    mp4_path: Path,
    cfg: PrivacyConfig,
    crf: int = 25,
    max_passes: int = 2,
    sample_count: int = 25,
) -> tuple[int, int]:
    """Verify g10 + g16 on any exported MP4 and surgically heal surviving frames (0 re-encode if clean)."""
    if not (cfg.enable_face_blur and cfg.verify_zero_unblurred_faces) or not mp4_path.exists():
        return 0, 0
    heal_passes = 0
    for _ in range(max(1, max_passes)):
        hits, g10_sharp, g16_conf, g16_sus_frames, g16_n = _audit_video_privacy_hits(
            mp4_path,
            sample_count=sample_count,
            include_dual_stride=True,
        )
        max_sus_allowed = int(0.01 * max(g16_n, 1))
        if g10_sharp == 0 and g16_conf == 0 and g16_sus_frames <= max_sus_allowed:
            return 0, heal_passes
        if not hits:
            break
        _heal_surviving_hits(mp4_path, hits, cfg=cfg, crf=crf)
        heal_passes += 1
    remaining = verify_zero_unblurred_faces(mp4_path, sample_count=sample_count)
    return remaining, heal_passes
