"""Commercial-safe v4 GPU backends: MoGe-2, DA3Metric, SAM 2.1, and Qwen3-VL (+ vLLM)."""

from __future__ import annotations

import base64
import gc
import inspect
import json
import re
import urllib.error
import urllib.request
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from src.egoannotate.gpu_backends import (
    _MODEL_CACHE,
    DepthAnythingV2SmallGPU,
    _cache_enabled,
    _move_inputs,
    _resolve_torch_dtype,
    sanitize_vla_caption,
)
from src.egoannotate.registry import register_backend

_JSON_BLOCK_RE = re.compile(r"\{.*\}", flags=re.DOTALL)


def is_constrained_vram_gpu(device: str) -> bool:
    """Return True on <=22 GB GPUs (e.g., Tesla T4 15 GB) where large VLMs must not stay resident."""
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return False
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0**3)
    return total_gb < 22.0


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(raw_text).strip(), flags=re.IGNORECASE | re.DOTALL).strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    m = _JSON_BLOCK_RE.search(text)
    if m:
        try:
            parsed = json.loads(m.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    recovered: dict[str, Any] = {}
    for key in ("task_goal", "environment_tag", "domain_taxonomy"):
        km = re.search(rf'"{key}"\s*:\s*"([^"]+)"', text)
        if km:
            recovered[key] = km.group(1).strip()
    lbl_matches = re.findall(r'"label"\s*:\s*"([^"]+)"', text)
    if lbl_matches:
        role_matches = re.findall(r'"role"\s*:\s*"([^"]+)"', text)
        objs = []
        for idx, lbl in enumerate(lbl_matches):
            role = role_matches[idx] if idx < len(role_matches) else "workpiece"
            objs.append({"label": lbl.strip().lower(), "role": role.strip().lower()})
        recovered["objects"] = objs
    return recovered


def _encode_bgr_jpeg_b64(bgr: np.ndarray, max_dim: int = 768, quality: int = 85) -> str:
    h, w = bgr.shape[:2]
    scale = min(1.0, float(max_dim) / max(float(max(h, w)), 1.0))
    resized = (
        cv2.resize(bgr, (max(1, round(w * scale)), max(1, round(h * scale))))
        if scale < 0.99
        else bgr
    )
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _compute_normals_from_depth(
    depth_m: np.ndarray,
    intrinsics_3x3: np.ndarray,
) -> np.ndarray:
    """Derive unit surface normals (H, W, 3) from a metric depth map and intrinsics."""
    h, w = depth_m.shape[:2]
    fx = max(float(intrinsics_3x3[0, 0]), 1.0)
    fy = max(float(intrinsics_3x3[1, 1]), 1.0)
    cx = float(intrinsics_3x3[0, 2])
    cy = float(intrinsics_3x3[1, 2])
    us, vs = np.meshgrid(
        np.arange(w, dtype=np.float32),
        np.arange(h, dtype=np.float32),
    )
    z = np.clip(depth_m.astype(np.float32), 0.05, 50.0)
    x = (us - cx) * z / fx
    y = (vs - cy) * z / fy
    pts = np.stack([x, y, z], axis=-1)
    dx = np.gradient(pts, axis=1)
    dy = np.gradient(pts, axis=0)
    normals = np.cross(dx, dy)
    norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = normals / np.maximum(norms, 1e-6)
    return normals.astype(np.float32)


def lift_box_to_3d_centroid(
    bbox_xyxy: list[float],
    depth_map_m: np.ndarray,
    intrinsics_3x3: np.ndarray,
    img_w: int,
    img_h: int,
) -> tuple[list[float], float]:
    """Lift a 2D pixel bounding box into a metric 3D camera-frame centroid (X, Y, Z)."""
    dh, dw = depth_map_m.shape[:2]
    sx = dw / max(float(img_w), 1.0)
    sy = dh / max(float(img_h), 1.0)
    x1 = max(0, min(dw - 1, round(bbox_xyxy[0] * sx)))
    y1 = max(0, min(dh - 1, round(bbox_xyxy[1] * sy)))
    x2 = max(x1 + 1, min(dw, round(bbox_xyxy[2] * sx)))
    y2 = max(y1 + 1, min(dh, round(bbox_xyxy[3] * sy)))
    patch = depth_map_m[y1:y2, x1:x2]
    finite = patch[np.isfinite(patch) & (patch > 0.05) & (patch < 20.0)]
    z_m = float(np.median(finite)) if finite.size > 0 else 0.75
    u_c = 0.5 * (bbox_xyxy[0] + bbox_xyxy[2])
    v_c = 0.5 * (bbox_xyxy[1] + bbox_xyxy[3])
    fx = max(float(intrinsics_3x3[0, 0]), 1.0)
    fy = max(float(intrinsics_3x3[1, 1]), 1.0)
    cx = float(intrinsics_3x3[0, 2])
    cy = float(intrinsics_3x3[1, 2])
    x_m = (u_c - cx) * z_m / fx
    y_m = (v_c - cy) * z_m / fy
    return [round(x_m, 4), round(y_m, 4), round(z_m, 4)], round(z_m, 4)


class MoGe2MetricDepthGPU:
    """MIT-licensed MoGe-2 metric depth, surface normals & intrinsics runner with safe fallback."""

    def __init__(
        self,
        model_id: str = "microsoft/moge-2-vitb-normal",
        device: str = "cuda",
        mixed_precision: str = "fp16",
    ) -> None:
        use_cuda = device == "cuda" and torch.cuda.is_available()
        self.device = device if use_cuda else "cpu"
        self.mixed_precision = mixed_precision
        self.dtype = _resolve_torch_dtype(mixed_precision, self.device)
        self.model_id = model_id
        self.backend_used = "moge2_mit"
        self._moge_model: Any | None = None
        self._fallback_depth: DepthAnythingV2SmallGPU | None = None

        cache_key = ("moge2", model_id, self.device, str(self.dtype))
        if _cache_enabled() and cache_key in _MODEL_CACHE:
            self._moge_model = _MODEL_CACHE[cache_key][0]
            return

        try:
            from moge.model.v2 import MoGeModel

            model = MoGeModel.from_pretrained(model_id).to(self.device)
            model.eval()
            self._moge_model = model
            if _cache_enabled():
                _MODEL_CACHE[cache_key] = (model, None)
        except (ImportError, RuntimeError, OSError, ValueError, AttributeError, TypeError):
            self.backend_used = "depth_anything_v2_small_fallback"
            self._fallback_depth = DepthAnythingV2SmallGPU(
                device=self.device,
                mixed_precision=mixed_precision,
            )

    def _infer_fallback(
        self,
        frames_bgr: list[np.ndarray],
        batch_size: int,
    ) -> list[dict[str, Any]]:
        if self._fallback_depth is None:
            self._fallback_depth = DepthAnythingV2SmallGPU(
                device=self.device,
                mixed_precision=self.mixed_precision,
            )
        self.backend_used = "depth_anything_v2_small_fallback"
        dmaps = self._fallback_depth.estimate_depth_batch(frames_bgr, batch_size=batch_size)
        results: list[dict[str, Any]] = []
        for bgr, dmap in zip(frames_bgr, dmaps):
            h, w = bgr.shape[:2]
            f_px = 0.85 * float(max(h, w))
            k_px = np.array(
                [[f_px, 0.0, w * 0.5], [0.0, f_px, h * 0.5], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            )
            normals = _compute_normals_from_depth(dmap, k_px)
            valid = np.isfinite(dmap) & (dmap > 0.05)
            med = float(np.median(dmap[valid])) if np.any(valid) else 1.0
            mean_n = normals[valid].mean(axis=0).tolist() if np.any(valid) else [0.0, 0.0, 1.0]
            results.append(
                {
                    "depth_m": dmap,
                    "normal_map": normals,
                    "valid_mask": valid,
                    "intrinsics_3x3": k_px,
                    "median_depth_m": round(med, 4),
                    "mean_normal": [round(float(v), 4) for v in mean_n],
                    "is_metric": False,
                    "backend": self.backend_used,
                }
            )
        return results

    def infer_batch(
        self,
        frames_bgr: list[np.ndarray],
        batch_size: int = 8,
    ) -> list[dict[str, Any]]:
        """Predict metric depth, surface normals, validity mask, and 3x3 intrinsics."""
        if not frames_bgr:
            return []
        results: list[dict[str, Any]] = []
        if self._moge_model is not None:
            use_amp = self.device == "cuda" and self.dtype != torch.float32
            try:
                for bgr in frames_bgr:
                    h, w = bgr.shape[:2]
                    sc_d = min(1.0, 768.0 / max(float(max(h, w)), 1.0))
                    bgr_in = (
                        cv2.resize(bgr, (max(32, round(w * sc_d)), max(32, round(h * sc_d))), interpolation=cv2.INTER_AREA)
                        if sc_d < 0.99
                        else bgr
                    )
                    rgb = cv2.cvtColor(bgr_in, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                    inp = (
                        torch.from_numpy(rgb)
                        .permute(2, 0, 1)
                        .to(device=self.device, dtype=torch.float32)
                    )
                    with (
                        torch.inference_mode(),
                        torch.amp.autocast("cuda", dtype=self.dtype, enabled=use_amp),
                    ):
                        out = self._moge_model.infer(inp)
                    depth_np = out["depth"].detach().float().cpu().numpy().astype(np.float32)
                    mask_np = (
                        out["mask"].detach().cpu().numpy().astype(bool)
                        if "mask" in out
                        else np.isfinite(depth_np)
                    )
                    k_norm = out["intrinsics"].detach().float().cpu().numpy().astype(np.float32)
                    k_px = np.array(
                        [
                            [float(k_norm[0, 0]) * w, 0.0, float(k_norm[0, 2]) * w],
                            [0.0, float(k_norm[1, 1]) * h, float(k_norm[1, 2]) * h],
                            [0.0, 0.0, 1.0],
                        ],
                        dtype=np.float32,
                    )
                    if "normal" in out and out["normal"] is not None:
                        normal_np = out["normal"].detach().float().cpu().numpy().astype(np.float32)
                    else:
                        dh_d, dw_d = depth_np.shape[:2]
                        k_depth = np.array(
                            [
                                [float(k_norm[0, 0]) * dw_d, 0.0, float(k_norm[0, 2]) * dw_d],
                                [0.0, float(k_norm[1, 1]) * dh_d, float(k_norm[1, 2]) * dh_d],
                                [0.0, 0.0, 1.0],
                            ],
                            dtype=np.float32,
                        )
                        normal_np = _compute_normals_from_depth(depth_np, k_depth)
                    valid_vals = depth_np[mask_np & np.isfinite(depth_np) & (depth_np > 0.05)]
                    med = float(np.median(valid_vals)) if valid_vals.size > 0 else 1.0
                    mean_n = (
                        normal_np[mask_np].mean(axis=0).tolist()
                        if np.any(mask_np)
                        else [0.0, 0.0, 1.0]
                    )
                    results.append(
                        {
                            "depth_m": depth_np,
                            "normal_map": normal_np,
                            "valid_mask": mask_np,
                            "intrinsics_3x3": k_px,
                            "median_depth_m": round(med, 4),
                            "mean_normal": [round(float(v), 4) for v in mean_n],
                            "is_metric": True,
                            "backend": self.backend_used,
                        }
                    )
                return results
            except (RuntimeError, ValueError, TypeError, AttributeError, KeyError) as exc:
                print(
                    f"[MoGe-2] Runtime fallback to Depth-Anything-V2-Small: {type(exc).__name__}: {exc}",
                    flush=True,
                )
                self._moge_model = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        return self._infer_fallback(frames_bgr, batch_size=batch_size)


class DA3MetricLargeGPU:
    """Apache-2.0 depth-anything/DA3METRIC-LARGE monocular depth runner. Fails loudly: there is no fallback model.

    The network predicts canonical depth for a 300 px focal length:
    depth = output * focal_px_at_processing_resolution / 300.
    Set ``calibrated_k`` to (fx, fy, cx, cy, width, height) of the frames passed to ``infer_batch``.
    Monocular DA3 outputs are strictly locked to ``is_metric=False`` even with ``calibrated_k``
    after Phase 7b physical validation failed (>20% scene-dependent drift on uncropped frames);
    verified metric depth requires calibrated external depth / stereo+IMU sensors.
    """

    CANONICAL_FOCAL_PX = 300.0

    def __init__(
        self,
        model_id: str = "depth-anything/DA3METRIC-LARGE",
        device: str = "cuda",
        mixed_precision: str = "fp16",
    ) -> None:
        use_cuda = device == "cuda" and torch.cuda.is_available()
        self.device = device if use_cuda else "cpu"
        self.dtype = _resolve_torch_dtype(mixed_precision, self.device)
        self.model_id = model_id
        self.backend_used = "da3_metric_large_apache"
        self.calibrated_k: tuple[float, float, float, float, int, int] | None = None
        self._da3_model: Any | None = None

        cache_key = ("da3_metric", model_id, self.device, str(self.dtype))
        if _cache_enabled() and cache_key in _MODEL_CACHE:
            self._da3_model = _MODEL_CACHE[cache_key][0]
            return

        try:
            from depth_anything_3.api import DepthAnything3

            model = DepthAnything3.from_pretrained(model_id).to(self.device)
            model.eval()
        except Exception as exc:
            raise RuntimeError(
                f"DA3 metric depth unavailable ({type(exc).__name__}: {exc}). "
                'Install with: pip install -e ".[gpu]"'
            ) from exc
        self._da3_model = model
        if _cache_enabled():
            _MODEL_CACHE[cache_key] = (model, None)

    def _intrinsics_for(self, w: int, h: int) -> np.ndarray:
        if self.calibrated_k is None:
            f_px = 0.85 * float(max(h, w))
            fx, fy, cx, cy = f_px, f_px, w * 0.5, h * 0.5
        else:
            fx, fy, cx, cy, cal_w, cal_h = self.calibrated_k
            sx, sy = w / float(cal_w), h / float(cal_h)
            if abs(sx / sy - 1.0) > 0.01:
                raise ValueError(f"Calibration is {cal_w}x{cal_h} but frames are {w}x{h}: aspect ratio differs")
            fx, fy, cx, cy = fx * sx, fy * sy, cx * sx, cy * sy
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)

    def infer_batch(
        self,
        frames_bgr: list[np.ndarray],
        batch_size: int = 8,
    ) -> list[dict[str, Any]]:
        if not frames_bgr:
            return []
        assert self._da3_model is not None
        out_list: list[dict[str, Any]] = []
        step = max(1, batch_size)
        for start in range(0, len(frames_bgr), step):
            chunk_bgr = frames_bgr[start : start + step]
            pred = self._da3_model.inference([Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in chunk_bgr])
            raw = np.asarray(pred.depth, dtype=np.float32)
            if raw.ndim != 3 or raw.shape[0] != len(chunk_bgr):
                raise RuntimeError(f"Unexpected DA3 depth shape {raw.shape} for {len(chunk_bgr)} frames")
            sky = getattr(pred, "sky", None)
            for idx, bgr in enumerate(chunk_bgr):
                h, w = bgr.shape[:2]
                proc_h, proc_w = raw[idx].shape
                k_px = self._intrinsics_for(w, h)
                focal_proc = 0.5 * (float(k_px[0, 0]) * proc_w / w + float(k_px[1, 1]) * proc_h / h)
                metres = raw[idx] * np.float32(focal_proc / self.CANONICAL_FOCAL_PX)
                dmap = cv2.resize(metres, (w, h), interpolation=cv2.INTER_LINEAR)
                normals = _compute_normals_from_depth(dmap, k_px)
                valid = np.isfinite(dmap) & (dmap > 0.05)
                if sky is not None:
                    sky_full = cv2.resize(np.asarray(sky[idx], dtype=np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                    valid &= sky_full == 0
                med = float(np.median(dmap[valid])) if np.any(valid) else 1.0
                mean_n = normals[valid].mean(axis=0).tolist() if np.any(valid) else [0.0, 0.0, 1.0]
                out_list.append(
                    {
                        "depth_m": dmap,
                        "normal_map": normals,
                        "valid_mask": valid,
                        "intrinsics_3x3": k_px,
                        "median_depth_m": round(med, 4),
                        "mean_normal": [round(float(v), 4) for v in mean_n],
                        "is_metric": False,
                        "backend": self.backend_used,
                    }
                )
        return out_list


def _mask_to_norm_polygon(mask_bool: np.ndarray, max_pts: int = 16) -> list[list[float]]:
    h, w = mask_bool.shape[:2]
    cnts, _ = cv2.findContours(
        mask_bool.astype(np.uint8) * 255,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not cnts:
        return []
    largest = max(cnts, key=cv2.contourArea)
    eps = 0.02 * cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, eps, True).reshape(-1, 2)
    step = max(1, len(approx) // max(1, max_pts))
    pts = approx[::step][:max_pts]
    return [[round(float(x) / max(w, 1), 4), round(float(y) / max(h, 1), 4)] for x, y in pts]


class SAM21MaskPropagatorGPU:
    """Apache-2.0 facebook/sam2.1-hiera-small mask predictor for hands/tools/workpieces."""

    def __init__(
        self,
        model_id: str = "facebook/sam2.1-hiera-small",
        device: str = "cuda",
        mixed_precision: str = "fp16",
    ) -> None:
        use_cuda = device == "cuda" and torch.cuda.is_available()
        self.device = device if use_cuda else "cpu"
        self.dtype = _resolve_torch_dtype(mixed_precision, self.device)
        self.model_id = model_id
        self.processor: Any | None = None
        self.model: Any | None = None
        self.available = False

        cache_key = ("sam21", model_id, self.device, str(self.dtype))
        if _cache_enabled() and cache_key in _MODEL_CACHE:
            self.processor, self.model = _MODEL_CACHE[cache_key]
            self.available = self.model is not None
            return

        try:
            from transformers import Sam2Model, Sam2Processor

            self.processor = Sam2Processor.from_pretrained(model_id)
            self.model = Sam2Model.from_pretrained(model_id).to(self.device)
            self.model.eval()
            self.available = True
            if _cache_enabled() and isinstance(self.model, torch.nn.Module):
                _MODEL_CACHE[cache_key] = (self.processor, self.model)
        except (ImportError, RuntimeError, OSError, ValueError):
            self.available = False

    def segment_boxes(
        self,
        bgr: np.ndarray,
        boxes_xyxy: list[list[float]],
    ) -> list[dict[str, Any]]:
        """Predict pixel-accurate binary masks, area fractions, and normalized polygons."""
        h, w = bgr.shape[:2]
        if not boxes_xyxy:
            return []

        if self.available and self.processor is not None and self.model is not None:
            try:
                pil_img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                raw_inputs = self.processor(
                    images=pil_img,
                    input_boxes=[boxes_xyxy],
                    return_tensors="pt",
                )
                orig_sizes = raw_inputs["original_sizes"]
                if isinstance(orig_sizes, torch.Tensor):
                    orig_sizes_cpu = orig_sizes.detach().cpu().tolist()
                else:
                    orig_sizes_cpu = orig_sizes
                inputs = _move_inputs(raw_inputs, self.device)
                use_amp = self.device == "cuda" and self.dtype != torch.float32
                with (
                    torch.inference_mode(),
                    torch.amp.autocast("cuda", dtype=self.dtype, enabled=use_amp),
                ):
                    outputs = self.model(**inputs)
                pred_masks_f32 = outputs.pred_masks.detach().float().cpu()
                masks_t = self.processor.post_process_masks(
                    pred_masks_f32,
                    orig_sizes_cpu,
                )[0]
                out_masks: list[dict[str, Any]] = []
                for idx in range(len(boxes_xyxy)):
                    m_slice = masks_t[idx, 0] if masks_t.ndim >= 4 else masks_t[idx]
                    m_arr = m_slice.detach().cpu().numpy() > 0.0
                    area_frac = float(np.mean(m_arr))
                    out_masks.append(
                        {
                            "mask": m_arr,
                            "area_frac": round(area_frac, 5),
                            "polygon_norm": _mask_to_norm_polygon(m_arr),
                            "backend": "sam21_apache",
                        }
                    )
                return out_masks
            except (RuntimeError, ValueError, TypeError, AttributeError, IndexError) as exc:
                self.available = False
                print(
                    f"[SAM2.1] Fallback to box mask: {type(exc).__name__}: {exc}",
                    flush=True,
                )

        fallback_out: list[dict[str, Any]] = []
        for box in boxes_xyxy:
            m = np.zeros((h, w), dtype=bool)
            x1 = max(0, min(w - 1, round(box[0])))
            y1 = max(0, min(h - 1, round(box[1])))
            x2 = max(x1 + 1, min(w, round(box[2])))
            y2 = max(y1 + 1, min(h, round(box[3])))
            m[y1:y2, x1:x2] = True
            fallback_out.append(
                {
                    "mask": m,
                    "area_frac": round(float(np.mean(m)), 5),
                    "polygon_norm": _mask_to_norm_polygon(m),
                    "backend": "box_mask_fallback",
                }
            )
        return fallback_out

    @staticmethod
    def compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
        inter = float(np.logical_and(mask_a, mask_b).sum())
        union = float(np.logical_or(mask_a, mask_b).sum())
        return round(inter / union, 4) if union > 0.0 else 0.0


class Qwen3VLFastAnnotator:
    """Apache-2.0 Qwen3-VL annotator supporting local transformers (T4 VRAM-safe) and self-hosted vLLM."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-VL-4B-Instruct",
        device: str = "cuda",
        mixed_precision: str = "fp16",
        vllm_base_url: str | None = None,
        vllm_api_key: str = "EMPTY",
    ) -> None:
        self.model_id = model_id
        self.vllm_base_url = vllm_base_url.rstrip("/") if vllm_base_url else None
        self.vllm_api_key = vllm_api_key
        use_cuda = device == "cuda" and torch.cuda.is_available()
        self.device = device if use_cuda else "cpu"
        self.dtype = _resolve_torch_dtype(mixed_precision, self.device)
        self.processor: Any | None = None
        self.model: Any | None = None
        self.generation_successes: int = 0
        self.generation_errors: int = 0
        self._ephemeral_vram = is_constrained_vram_gpu(self.device)

        if self.vllm_base_url is None:
            from transformers import AutoModelForImageTextToText, AutoProcessor

            cache_key = ("qwen3_vl", model_id, self.device, str(self.dtype))
            if (not self._ephemeral_vram) and _cache_enabled() and cache_key in _MODEL_CACHE:
                self.processor, self.model = _MODEL_CACHE[cache_key]
            else:
                self.processor = AutoProcessor.from_pretrained(model_id)
                load_sig = inspect.signature(AutoModelForImageTextToText.from_pretrained).parameters
                dtype_kw = "dtype" if "dtype" in load_sig else "torch_dtype"
                extra_kw: dict[str, Any] = {dtype_kw: self.dtype}
                if self.device.startswith("cuda"):
                    extra_kw["low_cpu_mem_usage"] = True
                self.model = AutoModelForImageTextToText.from_pretrained(
                    model_id,
                    **extra_kw,
                ).to(self.device)
                self.model.eval()
                if (
                    (not self._ephemeral_vram)
                    and _cache_enabled()
                    and isinstance(self.model, torch.nn.Module)
                ):
                    _MODEL_CACHE[cache_key] = (self.processor, self.model)

    def release_vram(self) -> None:
        """Unload large VLM weights from GPU/RAM on constrained GPUs (e.g., 15 GB T4)."""
        if self._ephemeral_vram and self.model is not None:
            del self.model
            self.model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _generate_vllm(
        self,
        frames_bgr: list[np.ndarray],
        prompt: str,
        max_new_tokens: int = 256,
    ) -> str:
        assert self.vllm_base_url is not None
        content: list[dict[str, Any]] = []
        for fr in frames_bgr:
            b64 = _encode_bgr_jpeg_b64(fr)
            if b64:
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                    }
                )
        content.append({"type": "text", "text": prompt})
        payload = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
            "max_tokens": int(max_new_tokens),
        }
        req = urllib.request.Request(
            url=f"{self.vllm_base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.vllm_api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices", [])
            if not choices:
                return ""
            out_vllm = str(choices[0].get("message", {}).get("content", "")).strip()
            if out_vllm:
                self.generation_successes += 1
            return out_vllm
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, OSError):
            self.generation_errors += 1
            return ""

    def _generate_local(
        self,
        frames_bgr: list[np.ndarray],
        prompt: str,
        max_new_tokens: int = 256,
    ) -> str:
        if self.processor is None or self.model is None:
            return ""
        pil_imgs: list[Image.Image] = []
        for fr in frames_bgr:
            h, w = fr.shape[:2]
            scale = min(1.0, 512.0 / max(float(max(h, w)), 1.0))
            resized = (
                cv2.resize(fr, (max(1, round(w * scale)), max(1, round(h * scale))))
                if scale < 0.99
                else fr
            )
            pil_imgs.append(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)))
        content: list[dict[str, Any]] = [{"type": "image"} for _ in pil_imgs]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        try:
            text_in = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            raw_inputs = self.processor(text=text_in, images=pil_imgs, return_tensors="pt")
            inputs = _move_inputs(raw_inputs, self.device, float_dtype=self.dtype)
            with torch.inference_mode():
                gen_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=False,
                )
            prompt_len = int(inputs["input_ids"].shape[-1])
            decoded = self.processor.batch_decode(
                gen_ids[:, prompt_len:],
                skip_special_tokens=True,
            )
            out_txt = str(decoded[0]).strip() if decoded else ""
            if out_txt:
                self.generation_successes += 1
            del raw_inputs, inputs, gen_ids
            return out_txt
        except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
            self.generation_errors += 1
            print(f"[Qwen3-VL] Generation skipped: {type(exc).__name__}: {exc}", flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return ""

    def generate(
        self,
        frames_bgr: list[np.ndarray],
        prompt: str,
        max_new_tokens: int = 256,
    ) -> str:
        if not frames_bgr:
            return ""
        if self.vllm_base_url is not None:
            return self._generate_vllm(frames_bgr, prompt, max_new_tokens=max_new_tokens)
        return self._generate_local(frames_bgr, prompt, max_new_tokens=max_new_tokens)

    def discover_scene_and_objects(
        self,
        keyframes_bgr: list[np.ndarray],
    ) -> dict[str, Any]:
        """Pass 1: Discover active tools, workpieces (0..1000 boxes), domain, and EHS metadata."""
        sample = keyframes_bgr[:4]
        prompt = (
            "Analyze these first-person manipulation frames and return ONLY compact valid JSON with keys: "
            '{"task_goal": str, "environment_tag": str, "domain_taxonomy": str, '
            '"operator_ehs_metadata": {"gloves_worn": bool, "ppe_visible": [str], "hazards": [str]}, '
            '"objects": [{"label": str, "role": "tool|workpiece|container|target_object"}]}. '
            "List 2 to 5 concrete foreground tools/objects being handled. Use snake_case for tags. "
            "Never mention a robot or camera in task_goal."
        )
        raw = self.generate(sample, prompt, max_new_tokens=360)
        parsed = _extract_json_object(raw)
        if not parsed.get("objects"):
            retry_prompt = (
                'Return ONLY JSON: {"task_goal": "short action goal", '
                '"objects": [{"label": "object name", "role": "tool|workpiece|container"}]}. '
                "List the main objects the hands touch."
            )
            retry_parsed = _extract_json_object(self.generate(sample[:2], retry_prompt, max_new_tokens=160))
            if retry_parsed.get("objects"):
                parsed["objects"] = retry_parsed["objects"]
            if not parsed.get("task_goal") and retry_parsed.get("task_goal"):
                parsed["task_goal"] = retry_parsed["task_goal"]
        objects_raw = parsed.get("objects", [])
        clean_objs: list[dict[str, Any]] = []
        if isinstance(objects_raw, list):
            for obj in objects_raw:
                if not isinstance(obj, dict):
                    continue
                lbl = str(obj.get("label", "")).strip().lower()
                if not lbl:
                    continue
                role = str(obj.get("role", "workpiece")).strip().lower()
                if role not in ("held_object", "target_object", "tool", "container", "workpiece"):
                    role = "workpiece"
                box = obj.get("bbox_1000")
                clean_box = (
                    [float(v) for v in box[:4]]
                    if isinstance(box, list) and len(box) >= 4
                    else None
                )
                clean_objs.append({"label": lbl, "role": role, "bbox_1000": clean_box})
        task_goal = sanitize_vla_caption(str(parsed.get("task_goal", "")), "manipulate")
        env_tag = re.sub(r"[^a-z0-9]+", "_", str(parsed.get("environment_tag", "industrial_workspace")).strip().lower()).strip("_") or "industrial_workspace"
        dom_tax = re.sub(r"[^a-z0-9]+", "_", str(parsed.get("domain_taxonomy", "industrial_manipulation")).strip().lower()).strip("_") or "industrial_manipulation"
        return {
            "task_goal": task_goal,
            "environment_tag": env_tag,
            "domain_taxonomy": dom_tax,
            "operator_ehs_metadata": (
                parsed.get("operator_ehs_metadata", {})
                if isinstance(parsed.get("operator_ehs_metadata"), dict)
                else {}
            ),
            "objects": clean_objs,
        }

    def describe_segment_keyframes(
        self,
        keyframes_bgr: list[np.ndarray],
        verb_hint: str,
        *,
        scene_objects: list[str] | None = None,
        task_goal: str | None = None,
    ) -> str:
        ctx_parts: list[str] = []
        if task_goal:
            ctx_parts.append(f"Task context: {task_goal}")
        if scene_objects:
            ctx_parts.append(f"Visible objects: {', '.join(scene_objects[:6])}")
        ctx_str = (" " + " | ".join(ctx_parts) + ".") if ctx_parts else ""
        prompt = (
            "Write one short imperative instruction describing the hand-object action "
            f"(verb hint: {verb_hint}).{ctx_str} "
            "Example: 'Place green fabric on board with both hands.' "
            "Name only the action, hand (left, right, or both), and an object/tool actually visible in the frames. "
            "Never invent unseen objects and never mention a robot, camera, person, or operator clothing."
        )
        raw = self.generate(keyframes_bgr[:2], prompt, max_new_tokens=48)
        return sanitize_vla_caption(raw, verb_hint) if raw else ""


@register_backend(
    stage="depth",
    name="moge2_mit",
    code_license="MIT",
    weights_license="CC-BY-NC-SA-4.0",
    requires_gpu=True,
    notes="Quarantined R&D-only backend: MIT code, CC-BY-NC-SA-4.0 non-commercial weights (clarified Dec 2026). Use da3_metric_large_apache commercially.",
    license_url="https://huggingface.co/microsoft/moge-2-vitb-normal",
)
def build_moge2_mit(model_id: str = "microsoft/moge-2-vitb-normal") -> dict[str, str]:
    return {"model_id": model_id, "license": "CC-BY-NC-SA-4.0", "runtime": "torch_cuda"}


@register_backend(
    stage="depth",
    name="da3_metric_large_apache",
    code_license="Apache-2.0",
    weights_license="Apache-2.0",
    requires_gpu=True,
    notes="Depth Anything 3 Metric-Large (Apache-2.0) monocular metric depth estimator.",
    license_url="https://huggingface.co/depth-anything/DA3METRIC-LARGE",
)
def build_da3_metric_large_apache(model_id: str = "depth-anything/DA3METRIC-LARGE") -> dict[str, str]:
    return {"model_id": model_id, "license": "Apache-2.0", "runtime": "torch_cuda"}
