"""Unified full-video EgoAnnotate v4 orchestrator (30Hz CFR, RTMW, MoGe-2, Qwen3-VL, SAM2.1, batched IK)."""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from src.egoannotate.behavior import (
    build_scene_graph_and_affordances,
    enrich_frames_with_gaze,
    extract_grasp_events,
    segment_atomic_actions,
)
from src.egoannotate.config import PipelineConfig, load_config
from src.egoannotate.exporters_v3 import export_all_formats
from src.egoannotate.gate_artifacts import (
    finalize_gate_reports_and_deliverables,
    prepare_annotations_and_retargeting,
)
from src.egoannotate.geometry_world import (
    MonocularWorldVO,
    register_hand_and_objects_to_world,
    register_objects_to_world,
)
from src.egoannotate.metric_sensors import (
    apply_hardware_imu_gravity_alignment,
    fuse_metric_depth_stream,
)
from src.egoannotate.perception_hands import (
    MediaPipeHandTracker,
    MediaPipeUpperBodyTracker,
)
from src.egoannotate.perception_hands_rtmw import (
    RTMWWholeBodyHandTracker,
    interpolate_gloved_hand_dropouts,
    release_rtmw_vram_session,
)
from src.egoannotate.perception_objects import OpenCVManipulatedObjectTracker
from src.egoannotate.quality import score_episode_quality
from src.egoannotate.replay_controller import export_robot_controller_bundle
from src.egoannotate.retargeting_v3 import retarget_all_configured_embodiments
from src.egoannotate.robot_contracts import (
    annotate_contact_and_tactile_events,
    enforce_gap_free_hierarchical_segments,
    populate_canonical_delta_actions,
)
from src.egoannotate.schemas import (
    AtomicActionSegment,
    EpisodeIR,
    FrameAnnotation,
    HierarchicalLanguage,
    ScaleProvenance,
)
from src.egoannotate.semantics import _verify_segment_against_geometry, annotate_semantics_grounded
from src.egoannotate.tactile import (
    ingest_external_tactile_stream,
    populate_rgb_tactile_proxies,
)
from src.egoannotate.video_io import VideoStreamReader, compute_frame_image_quality


def _hand_bbox_mask(fr: FrameAnnotation, width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=bool)
    for hand in (fr.left_hand, fr.right_hand):
        if not hand.detected or not hand.landmarks_2d_px:
            continue
        pts = np.asarray(hand.landmarks_2d_px, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] < 2:
            continue
        x1 = max(0, min(width - 1, round(float(np.min(pts[:, 0])) - 16.0)))
        y1 = max(0, min(height - 1, round(float(np.min(pts[:, 1])) - 16.0)))
        x2 = max(x1 + 1, min(width, round(float(np.max(pts[:, 0])) + 16.0)))
        y2 = max(y1 + 1, min(height, round(float(np.max(pts[:, 1])) + 16.0)))
        mask[y1:y2, x1:x2] = True
    return mask


class EgoAnnotateV3Pipeline:
    """End-to-end commercial egocentric video-to-VLA pipeline with full-video processing & stage caching."""

    def __init__(self, cfg: PipelineConfig | None = None, profile: str = "auto") -> None:
        self.cfg = cfg if cfg is not None else load_config(profile=profile)

    def _stage1_config_sig(self, video_path: Path | None = None) -> str:
        import hashlib

        cal = str(self.cfg.geometry.calibration_yaml or "")
        cal_j = str(self.cfg.geometry.calibration_json or "")
        md = str(self.cfg.geometry.metric_depth_path or "")
        imu_s = str(self.cfg.geometry.imu_path or "")
        sc_sig = ""
        if video_path is not None:
            vp = Path(video_path)
            for c in (
                vp.with_suffix(".egohand.npz"),
                vp.parent / f"{vp.stem}_egohand.npz",
                vp.with_suffix(".vipe_poses.npz"),
                vp.parent / f"{vp.stem}_vipe_poses.npz",
            ):
                if c.exists():
                    st = c.stat()
                    sc_sig += f"|{c.name}:{st.st_size}:{int(st.st_mtime)}"
        raw = (
            f"v5.1|{self.cfg.perception.hand_backend}|{self.cfg.perception.detector_backend}|"
            f"{self.cfg.perception.segmenter_backend}|{self.cfg.geometry.vo_backend}|"
            f"{self.cfg.geometry.assumed_palm_width_m:.4f}|{cal}|{cal_j}|{md}|{imu_s}{sc_sig}"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]

    def _stage1_cache_path(self, video_sha256: str, target_fps_tag: str = "", video_path: Path | None = None) -> Path:
        cache_dir = Path(self.cfg.runtime.cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        suffix = f"_{target_fps_tag}" if target_fps_tag else ""
        return cache_dir / f"stage1_{video_sha256[:16]}{suffix}_{self._stage1_config_sig(video_path)}.json"

    def _load_stage1_cache(
        self,
        video_sha256: str,
        expected_total: int,
        target_fps_tag: str = "",
        video_path: Path | None = None,
    ) -> tuple[list[FrameAnnotation], ScaleProvenance, list[list[float]], dict[str, Any]] | None:
        cfg_sig = self._stage1_config_sig(video_path)
        candidates = [
            self._stage1_cache_path(video_sha256, target_fps_tag, video_path=video_path),
        ]
        for cp in candidates:
            if not cp.exists():
                continue
            try:
                raw = json.loads(cp.read_text(encoding="utf-8"))
                if raw.get("stage1_config_sig") != cfg_sig:
                    continue
                total_cached = int(raw.get("total_frames", 0))
                if raw.get("video_sha256") == video_sha256 and abs(total_cached - expected_total) <= 3:
                    frames = [FrameAnnotation.model_validate(f) for f in raw["frames"]]
                    scale_prov = ScaleProvenance.model_validate(raw["scale_provenance"])
                    sparse_pts = raw.get("sparse_world_points", [])
                    meta = {
                        "hand_backend_used": raw.get("hand_backend_used", self.cfg.perception.hand_backend),
                        "slam_metrics": raw.get("slam_metrics", {"backend": "opencv_essential_vo", "pose_graph_applied": False}),
                    }
                    return frames, scale_prov, sparse_pts, meta
            except (OSError, ValueError, KeyError):
                continue
        return None

    def _sample_video_frames_by_idx(
        self,
        video_path: Path,
        frame_indices: list[int],
        fps_ratio: float = 1.0,
    ) -> dict[int, np.ndarray]:
        out: dict[int, np.ndarray] = {}
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return out
        total_src = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        try:
            cur_pos = 0
            for fi in sorted(set(frame_indices)):
                src_fi = max(0, min(total_src - 1, round(float(fi) * fps_ratio)))
                delta = src_fi - cur_pos
                if 0 <= delta <= 60:
                    for _ in range(delta):
                        if not cap.grab():
                            break
                else:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, src_fi)
                ok, bgr = cap.read()
                cur_pos = src_fi + 1
                if ok and bgr is not None:
                    out[int(fi)] = bgr
        finally:
            cap.release()
        return out

    def _run_gpu_enrichment(
        self,
        video_path: Path,
        frames: list[FrameAnnotation],
        segments: list[AtomicActionSegment],
        language: HierarchicalLanguage,
        scale_prov: ScaleProvenance,
        fps_ratio: float = 1.0,
        intrinsics: Any = None,
    ) -> dict[str, Any]:
        """Run cached, batched CUDA Qwen3-VL, Grounding DINO, SAM 2.1, and MoGe-2/DA3Metric."""
        use_vllm_remote = self.cfg.semantic.vlm_backend == "qwen3_vl_vllm" and bool(
            self.cfg.semantic.vllm_base_url
        )
        cuda_ok = self.cfg.runtime.device == "cuda" and torch.cuda.is_available()
        if not cuda_ok and not use_vllm_remote:
            return {"enabled": False, "device": self.cfg.runtime.device}

        from src.egoannotate.gpu_backends import (
            DepthAnythingV2SmallGPU,
            GroundingDINOGPUDetector,
            LocalOpenSourceVLMAnnotator,
        )
        from src.egoannotate.gpu_backends_v4 import (
            DA3MetricLargeGPU,
            MoGe2MetricDepthGPU,
            Qwen3VLFastAnnotator,
            SAM21MaskPropagatorGPU,
            lift_box_to_3d_centroid,
        )

        metrics: dict[str, Any] = {
            "enabled": True,
            "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else "remote_vllm",
            "mixed_precision": self.cfg.runtime.mixed_precision,
        }
        n = len(frames)
        if n == 0:
            return metrics

        from src.egoannotate.mask_propagation import select_adaptive_event_keyframes
        kf_indices = select_adaptive_event_keyframes(frames, base_stride=max(1, n // 48), max_keyframes=64)
        metrics["adaptive_event_keyframes"] = {"count": len(kf_indices), "sample_indices": kf_indices[:12], "drives_gpu_decode": True}
        kf_images = self._sample_video_frames_by_idx(video_path, kf_indices, fps_ratio=fps_ratio)
        kf_items = sorted(kf_images.items(), key=lambda kv: kv[0])
        kf_keys = [fi for fi, _ in kf_items]
        kf_bgrs = [bgr for _, bgr in kf_items]
        # Keyframes are decoded raw: undistort them like stage-1 frames before any pixel is lifted to 3D.
        calibrated = intrinsics is not None and intrinsics.source == "calibrated_yaml"
        if calibrated and any(abs(c) > 1e-6 for c in intrinsics.dist_coeffs):
            from src.egoannotate.video_io import undistort_frame_universal

            kf_bgrs = [undistort_frame_universal(b, intrinsics) for b in kf_bgrs]
        frames_by_idx = {f.frame_idx: f for f in frames}

        batch_scale = max(0.25, float(os.environ.get("EGOANNOTATE_BATCH_SCALE", "1.0")))
        dino_bs = max(1, round(min(8, self.cfg.perception.gpu_batch_size) * batch_scale))
        depth_bs = max(1, round(self.cfg.perception.gpu_batch_size * batch_scale))

        from src.egoannotate.gpu_backends import clear_gpu_model_cache
        from src.egoannotate.gpu_backends_v4 import is_constrained_vram_gpu

        constrained_vram = cuda_ok and is_constrained_vram_gpu("cuda")
        if constrained_vram:
            release_rtmw_vram_session()
            clear_gpu_model_cache()

        # Pass 1 + Pass 2 (back-to-back): Qwen3-VL Scene Discovery + Segment Captioning, then release VRAM on T4
        active_prompts = list(self.cfg.perception.open_vocab_prompts)
        discovered_roles: dict[str, str] = {}
        qwen_completed = False
        if self.cfg.semantic.vlm_backend in ("qwen3_vl_local", "qwen3_vl_vllm"):
            t0 = time.perf_counter()
            vllm_url = (
                self.cfg.semantic.vllm_base_url
                if self.cfg.semantic.vlm_backend == "qwen3_vl_vllm"
                else None
            )
            qwen_annotator = Qwen3VLFastAnnotator(
                model_id=self.cfg.semantic.model_id,
                device="cuda" if cuda_ok else "cpu",
                mixed_precision=self.cfg.runtime.mixed_precision,
                vllm_base_url=vllm_url,
                vllm_api_key=self.cfg.semantic.vllm_api_key,
            )
            try:
                from src.egoannotate.privacy_v3 import redact_frames_for_vlm

                stride_disc = max(1, len(kf_bgrs) // 4)
                disc_frames = redact_frames_for_vlm(
                    kf_bgrs[::stride_disc][:4],
                    enable_face_blur=self.cfg.privacy.enable_face_blur,
                )
                scene_info = qwen_annotator.discover_scene_and_objects(disc_frames)
                if scene_info.get("task_goal"):
                    language.task_goal = str(scene_info["task_goal"])
                language.environment_tag = str(
                    scene_info.get("environment_tag") or language.environment_tag
                )
                language.domain_taxonomy = str(
                    scene_info.get("domain_taxonomy") or language.domain_taxonomy
                )
                language.operator_ehs_metadata = dict(
                    scene_info.get("operator_ehs_metadata") or {}
                )
                disc_labels: list[str] = []
                for obj in scene_info.get("objects", []):
                    lbl = re.sub(r"[_\s]+", " ", str(obj["label"]).strip().lower()).strip()
                    if lbl and lbl not in disc_labels:
                        disc_labels.append(lbl)
                    if lbl and lbl not in active_prompts:
                        active_prompts.append(lbl)
                    if lbl:
                        discovered_roles[lbl.replace(" ", "_")] = str(obj.get("role", "workpiece"))
                language.discovered_objects = disc_labels
                metrics["qwen3_scene_discovery"] = {
                    "environment_tag": language.environment_tag,
                    "domain_taxonomy": language.domain_taxonomy,
                    "discovered_objects": disc_labels,
                    "wall_s": round(time.perf_counter() - t0, 2),
                }

                t_cap = time.perf_counter()
                import os as _os_cap

                max_vlm_segs = max(16, int(_os_cap.environ.get("EGOANNOTATE_MAX_VLM_SEGMENTS", "64")))
                non_idle = [s for s in segments if s.verb != "idle"]
                step = max(1, len(non_idle) // max_vlm_segs)
                chosen = non_idle[::step][:max_vlm_segs]
                seg_frame_pairs = [
                    (
                        s.start_frame + max(0, (s.end_frame - s.start_frame) // 4),
                        (s.start_frame + s.end_frame) // 2,
                    )
                    for s in chosen
                ]
                uniq_seg_idxs = sorted({fi for pair in seg_frame_pairs for fi in pair})
                seg_imgs_raw = self._sample_video_frames_by_idx(
                    video_path,
                    uniq_seg_idxs,
                    fps_ratio=fps_ratio,
                )
                if self.cfg.privacy.enable_face_blur and seg_imgs_raw:
                    from src.egoannotate.privacy_v3 import redact_frames_for_vlm

                    ks_raw = list(seg_imgs_raw.keys())
                    vs_red = redact_frames_for_vlm([seg_imgs_raw[k] for k in ks_raw], enable_face_blur=True)
                    seg_imgs = dict(zip(ks_raw, vs_red))
                else:
                    seg_imgs = seg_imgs_raw
                captioned = 0
                sample_captions: list[str] = []
                for seg, (efi, mfi) in zip(chosen, seg_frame_pairs):
                    seg_bgrs = [seg_imgs[k] for k in (efi, mfi) if k in seg_imgs]
                    if not seg_bgrs:
                        continue
                    if len(seg_bgrs) == 2 and efi == mfi:
                        seg_bgrs = seg_bgrs[:1]
                    cap_txt = qwen_annotator.describe_segment_keyframes(
                        seg_bgrs,
                        seg.verb,
                        scene_objects=disc_labels,
                        task_goal=language.task_goal,
                    )
                    if cap_txt:
                        seg.semantic_description = cap_txt
                        seg.geometry_agreement_score = _verify_segment_against_geometry(
                            seg, frames_by_idx
                        )
                        captioned += 1
                        if len(sample_captions) < 5:
                            sample_captions.append(cap_txt)
                qwen_errs = int(getattr(qwen_annotator, "generation_errors", 0))
                qwen_ok_n = int(getattr(qwen_annotator, "generation_successes", 0))
                vlm_produced = bool(captioned > 0 or disc_labels or scene_info.get("task_goal") or qwen_ok_n > 0)
                if vlm_produced:
                    language.vlm_backend = self.cfg.semantic.vlm_backend
                    language.model_id = self.cfg.semantic.model_id
                else:
                    language.vlm_backend = "qwen3_vl_runtime_failed" if qwen_errs > 0 else "geometric_grounded"
                metrics["local_vlm"] = {
                    "model_id": self.cfg.semantic.model_id,
                    "segments_captioned": captioned,
                    "total_non_idle_segments": len(non_idle),
                    "fallback_captioned_segments": max(0, len(non_idle) - captioned),
                    "generation_errors": qwen_errs,
                    "sample_captions": sample_captions,
                    "wall_s": round(time.perf_counter() - t_cap, 2),
                }
                all_vlm_caps = [s.semantic_description for s in chosen if s.semantic_description] or sample_captions
                if all_vlm_caps:
                    _stop_nouns = {
                        "target object", "object", "objects", "hand", "hands",
                        "left hand", "right hand", "both hands", "it", "them",
                        "position", "posture", "surface", "area", "workspace",
                    }
                    noun_counts: dict[str, int] = {}
                    for cap in all_vlm_caps:
                        m_obj = re.search(
                            r"^[A-Za-z]+(?:\s+(?:up|down|out|in|off|on|for|at|into|onto|toward|towards))?\s+(?:the\s+|a\s+|an\s+)?([a-z][a-z\s-]{1,28}?)(?:\s+(?:with|on|onto|into|to|from|using|against|across|over|under|by)\b|\.)",
                            cap.strip(),
                            flags=re.IGNORECASE,
                        )
                        if m_obj:
                            cand = re.sub(r"[_\s]+", " ", m_obj.group(1).strip().lower()).strip(" -")
                            cand = re.sub(r"^(?:for|at|to|of|in|on|into|onto|with|the|a|an)\s+", "", cand).strip(" -")
                            if len(cand) >= 3 and cand not in _stop_nouns:
                                noun_counts[cand] = noun_counts.get(cand, 0) + 1
                        m_tool = re.search(r"\busing\s+(?:the\s+|a\s+|an\s+)?([a-z][a-z\s-]{1,24}?)(?:\.|,|$)", cap.strip(), flags=re.IGNORECASE)
                        if m_tool:
                            tc = re.sub(r"[_\s]+", " ", m_tool.group(1).strip().lower()).strip(" -")
                            if tc and tc not in _stop_nouns:
                                noun_counts[tc] = noun_counts.get(tc, 0) + 2
                                discovered_roles.setdefault(tc.replace(" ", "_"), "tool")
                    ranked_mined = [k for k, _ in sorted(noun_counts.items(), key=lambda kv: kv[1], reverse=True)]
                    if not disc_labels and ranked_mined:
                        disc_labels = ranked_mined[:6]
                    else:
                        for cand in ranked_mined:
                            if noun_counts[cand] >= 2 and cand not in disc_labels and len(disc_labels) < 8:
                                disc_labels.append(cand)
                    if disc_labels:
                        language.discovered_objects = list(disc_labels)
                        metrics["qwen3_scene_discovery"]["discovered_objects"] = list(disc_labels)
                if language.task_goal == "Manipulate target object with hand." and language.discovered_objects:
                    language.task_goal = f"Manipulate {', '.join(language.discovered_objects[:3])} in {language.environment_tag.replace('_', ' ')}."
                if disc_labels:
                    active_prompts = [p.replace("_", " ").strip() for p in disc_labels if p.strip()]
                    if len(active_prompts) < 2:
                        active_prompts.extend([p for p in ("tool", "workpiece", "container") if p not in active_prompts])
                qwen_completed = True
            finally:
                qwen_annotator.release_vram()

        # 1. Batched Grounding DINO Detection on Keyframes (with VLM-discovered prompts merged)
        kf_labels: dict[int, str] = {}
        kf_boxes: dict[int, list[float]] = {}
        if cuda_ok and "grounding_dino" in str(self.cfg.perception.detector_backend):
            t0 = time.perf_counter()
            det = GroundingDINOGPUDetector(
                prompts=active_prompts,
                device="cuda",
                mixed_precision=self.cfg.runtime.mixed_precision,
            )
            label_counts: dict[str, int] = {}
            total_dets = 0
            from src.egoannotate.mask_propagation import associate_objects_hungarian_iou
            from src.egoannotate.schemas import ManipulatedObjectState
            batch_dets = det.detect_batch(kf_bgrs, batch_size=dino_bs)
            raw_kf_dets: dict[int, list[dict[str, Any]]] = {}
            for fi, dets in zip(kf_keys, batch_dets):
                total_dets += len(dets)
                canon_prompts = [re.sub(r"[_\s]+", " ", str(p).strip().lower()).strip() for p in active_prompts if str(p).strip()]
                _junk_tokens = {"for", "the", "a", "an", "of", "to", "in", "on", "at", "with", "and", "or"}
                norm_dets = []
                for d in dets:
                    raw_lbl = re.sub(r"[_\s]+", " ", str(d["label"]).strip().lower()).strip()
                    matched_canon = next((cp for cp in sorted(canon_prompts, key=len, reverse=True) if cp == raw_lbl), None)
                    if matched_canon is None:
                        hits_cp = [cp for cp in canon_prompts if cp and re.search(rf"\b{re.escape(cp)}\b", raw_lbl)]
                        if hits_cp:
                            matched_canon = max(hits_cp, key=len)
                    if matched_canon is not None:
                        lbl_d = matched_canon.replace(" ", "_")
                    else:
                        toks = [t for t in raw_lbl.split() if t not in _junk_tokens]
                        if not toks:
                            continue
                        lbl_d = "_".join(toks[:3])
                    norm_dets.append({"label": lbl_d, "score": float(d["score"]), "bbox_xyxy": [float(v) for v in d["bbox_xyxy"]]})
                    label_counts[lbl_d] = label_counts.get(lbl_d, 0) + 1
                raw_kf_dets[fi] = norm_dets
            tracked_kf_dets = associate_objects_hungarian_iou(raw_kf_dets, max_tracks=3)
            for fi, tdets in tracked_kf_dets.items():
                if tdets:
                    kf_labels[fi] = str(tdets[0]["label"])
                    kf_boxes[fi] = list(tdets[0]["bbox_xyxy"])

            if tracked_kf_dets:
                sorted_kfs = sorted(k for k, v in tracked_kf_dets.items() if v)
                if sorted_kfs:
                    for fr in frames:
                        nearest = min(sorted_kfs, key=lambda k: abs(k - fr.frame_idx))
                        if abs(nearest - fr.frame_idx) <= 120:
                            tdets = tracked_kf_dets[nearest]
                            for idx_o, td in enumerate(tdets):
                                lbl = str(td["label"])
                                role_val = discovered_roles.get(lbl, "workpiece")
                                role_clean = role_val if role_val in ("held_object", "target_object", "tool", "container", "workpiece") else "workpiece"
                                if idx_o < len(fr.objects):
                                    fr.objects[idx_o].track_id = int(td["track_id"])
                                    fr.objects[idx_o].label = lbl
                                    fr.objects[idx_o].score = max(float(fr.objects[idx_o].score), float(td["score"]))
                                    fr.objects[idx_o].bbox_xyxy = list(td["bbox_xyxy"])
                                    fr.objects[idx_o].role = role_clean  # type: ignore[assignment]
                                else:
                                    fr.objects.append(ManipulatedObjectState(
                                        track_id=int(td["track_id"]), label=lbl, score=float(td["score"]),
                                        bbox_xyxy=list(td["bbox_xyxy"]), role=role_clean,  # type: ignore[arg-type]
                                    ))

            _top_labels = sorted(label_counts.items(), key=lambda kv: kv[1], reverse=True)[:8]
            metrics["grounding_dino"] = {
                "keyframes": len(kf_bgrs),
                "total_frames": len(frames),
                "keyframe_coverage_ratio": round(len(kf_bgrs) / max(len(frames), 1), 4),
                "batch_size": dino_bs,
                "prompts_used": list(active_prompts),
                "total_detections": total_dets,
                "vlm_proposed_objects": list(language.discovered_objects),
                "dino_verified_objects": [k for k, _ in sorted(label_counts.items(), key=lambda kv: kv[1], reverse=True)[:10]],
                "top_labels": dict(sorted(label_counts.items(), key=lambda kv: kv[1], reverse=True)[:10]),
                "wall_s": round(time.perf_counter() - t0, 2),
            }
            import os as _os

            import torch as _th
            _pin_vram = _os.environ.get("EGOANNOTATE_STAGE_MAJOR_PIN_MODELS") == "1" and _th.cuda.is_available() and _th.cuda.get_device_properties(0).total_memory >= 20 * (1024 ** 3)
            if constrained_vram and not _pin_vram:
                del det
                clear_gpu_model_cache()

        # 2. SAM 2.1 Pixel Masks + Hand-Object Mask IoU
        kf_obj_masks: dict[int, np.ndarray] = {}
        if cuda_ok and self.cfg.perception.segmenter_backend == "sam21_apache" and kf_boxes:
            t0 = time.perf_counter()
            sam21 = SAM21MaskPropagatorGPU(
                device="cuda",
                mixed_precision=self.cfg.runtime.mixed_precision,
            )
            kf_mask_info: dict[int, tuple[float, float, list[list[float]]]] = {}
            sam21_fallback_seen = False
            for fi, box in kf_boxes.items():
                bgr = kf_images.get(fi)
                fr_opt = frames_by_idx.get(fi)
                if bgr is None or fr_opt is None:
                    continue
                h_im, w_im = bgr.shape[:2]
                seg_res = sam21.segment_boxes(bgr, [box])
                if not seg_res:
                    continue
                if seg_res[0].get("backend") == "box_mask_fallback":
                    sam21_fallback_seen = True
                m_obj = seg_res[0]["mask"]
                kf_obj_masks[fi] = np.asarray(m_obj, dtype=bool)
                h_mask = _hand_bbox_mask(fr_opt, w_im, h_im)
                iou_val = sam21.compute_mask_iou(m_obj, h_mask)
                kf_mask_info[fi] = (
                    float(seg_res[0]["area_frac"]),
                    float(iou_val),
                    list(seg_res[0]["polygon_norm"]),
                )
            prop_stats: dict[str, Any] = {"propagation_mode": "none", "frames_propagated": 0, "coverage_ratio": 0.0}
            if kf_mask_info:
                from src.egoannotate.mask_propagation import propagate_masks_dense_30hz
                prop_stats = propagate_masks_dense_30hz(
                    frames, kf_mask_info, video_path=video_path, fps_ratio=fps_ratio,
                    max_propagate_gap=150, img_width=int(w_im), img_height=int(h_im),
                )
            metrics["sam21"] = {
                "available": bool(sam21.available and not sam21_fallback_seen),
                "runtime_fallback": sam21_fallback_seen,
                "keyframes_segmented": len(kf_mask_info),
                **prop_stats,
                "wall_s": round(time.perf_counter() - t0, 2),
            }
            import os as _os

            import torch as _th
            _pin_vram = _os.environ.get("EGOANNOTATE_STAGE_MAJOR_PIN_MODELS") == "1" and _th.cuda.is_available() and _th.cuda.get_device_properties(0).total_memory >= 20 * (1024 ** 3)
            if constrained_vram and not _pin_vram:
                del sam21
                clear_gpu_model_cache()

        # 3. Metric 3D Depth, Surface Normals, Intrinsics & 3D Object Centroid Lifting
        depth_backend = str(self.cfg.geometry.depth_backend)
        if cuda_ok and depth_backend in (
            "moge2_mit",
            "da3_metric_large_apache",
            "depth_anything_v2_small_apache",
        ):
            t0 = time.perf_counter()
            if depth_backend == "moge2_mit":
                moge_runner = MoGe2MetricDepthGPU(
                    device="cuda",
                    mixed_precision=self.cfg.runtime.mixed_precision,
                )
                depth_outs = moge_runner.infer_batch(kf_bgrs, batch_size=depth_bs)
                actual_backend = moge_runner.backend_used
            elif depth_backend == "da3_metric_large_apache":
                da3_runner = DA3MetricLargeGPU(
                    device="cuda",
                    mixed_precision=self.cfg.runtime.mixed_precision,
                )
                # Fisheye/equirectangular undistortion yields a new K we do not track, so treat as uncalibrated.
                if calibrated and intrinsics.lens_type in ("pinhole", "wide_fov"):
                    da3_runner.calibrated_k = (
                        intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy,
                        intrinsics.width, intrinsics.height,
                    )
                depth_outs = da3_runner.infer_batch(kf_bgrs, batch_size=depth_bs)
                actual_backend = da3_runner.backend_used
            else:
                dav2 = DepthAnythingV2SmallGPU(
                    device="cuda",
                    mixed_precision=self.cfg.runtime.mixed_precision,
                )
                dmaps = dav2.estimate_depth_batch(kf_bgrs, batch_size=depth_bs)
                depth_outs = [
                    {
                        "depth_m": dm,
                        "mean_normal": [0.0, 0.0, 1.0],
                        "intrinsics_3x3": np.array(
                            [
                                [0.85 * max(b.shape[:2]), 0.0, b.shape[1] * 0.5],
                                [0.0, 0.85 * max(b.shape[:2]), b.shape[0] * 0.5],
                                [0.0, 0.0, 1.0],
                            ],
                            dtype=np.float32,
                        ),
                        "median_depth_m": round(float(np.median(dm)), 4),
                        "is_metric": False,
                        "backend": "depth_anything_v2_small_apache",
                    }
                    for b, dm in zip(kf_bgrs, dmaps)
                ]
                actual_backend = "depth_anything_v2_small_apache"

            med_depths = [float(o["median_depth_m"]) for o in depth_outs]
            is_metric = bool(depth_outs) and all(bool(o.get("is_metric", False)) for o in depth_outs)
            if depth_outs:
                k_mean = np.mean([o["intrinsics_3x3"] for o in depth_outs], axis=0)
                scale_prov.estimated_intrinsics_3x3 = [
                    [round(float(v), 3) for v in row] for row in k_mean.tolist()
                ]
            kf_normals: dict[int, list[float]] = {}
            kf_obj_world_by_tid: dict[int, list[tuple[int, np.ndarray]]] = {}
            for fi, bgr, dout in zip(kf_keys, kf_bgrs, depth_outs):
                kf_normals[fi] = [float(v) for v in dout["mean_normal"]]
                fr_opt = frames_by_idx.get(fi)
                box_opt = kf_boxes.get(fi)
                if fr_opt is not None and fr_opt.objects:
                    h_im, w_im = bgr.shape[:2]
                    from scipy.spatial.transform import Rotation as _Rot
                    r_wc = _Rot.from_quat(fr_opt.camera_pose.quat_xyzw_world).as_matrix()
                    t_wc = np.asarray(fr_opt.camera_pose.pos_world_m, dtype=np.float64)
                    for idx_obj, obj_st in enumerate(fr_opt.objects[:3]):
                        b_lift = obj_st.bbox_xyxy if len(obj_st.bbox_xyxy) == 4 else (box_opt if idx_obj == 0 else None)
                        if b_lift is None:
                            continue
                        xyz_cam, _ = lift_box_to_3d_centroid(b_lift, dout["depth_m"], dout["intrinsics_3x3"], w_im, h_im)
                        xyz_w = (r_wc @ np.asarray(xyz_cam, dtype=np.float64)) + t_wc
                        obj_st.pos_world_m = [round(float(v), 5) for v in xyz_w]
                        kf_obj_world_by_tid.setdefault(int(obj_st.track_id), []).append((int(fi), xyz_w))

            if kf_obj_world_by_tid:
                for pts_list in kf_obj_world_by_tid.values():
                    pts_list.sort(key=lambda t: t[0])
                prev_obj_world: dict[int, tuple[float, np.ndarray]] = {}
                for fr in frames:
                    for obj_st in fr.objects[:3]:
                        tid_i = int(obj_st.track_id)
                        pts_opt = kf_obj_world_by_tid.get(tid_i)
                        if not pts_opt:
                            continue
                        if len(pts_opt) == 1:
                            interp_w = pts_opt[0][1]
                        else:
                            xs = np.asarray([p[0] for p in pts_opt], dtype=np.float64)
                            ys = np.stack([p[1] for p in pts_opt], axis=0)
                            interp_w = np.asarray(
                                [np.interp(float(fr.frame_idx), xs, ys[:, ax]) for ax in range(3)],
                                dtype=np.float64,
                            )
                        obj_st.pos_world_m = [round(float(v), 5) for v in interp_w]
                        vel_w = np.zeros(3, dtype=np.float64)
                        if tid_i in prev_obj_world:
                            prev_ts, prev_p = prev_obj_world[tid_i]
                            dt_obj = max(float(fr.timestamp_s) - prev_ts, 1e-4)
                            vel_w = (interp_w - prev_p) / dt_obj
                            spd_o = float(np.linalg.norm(vel_w))
                            if spd_o > 4.5:
                                vel_w = vel_w * (4.5 / spd_o)
                        prev_obj_world[tid_i] = (float(fr.timestamp_s), interp_w)
                        obj_st.vel_world_mps = [round(float(v), 4) for v in vel_w]

            if kf_obj_masks and depth_outs:
                from src.egoannotate.perception_hands_egohand import compute_3d_hand_mesh_contact_distance_m
                from src.egoannotate.schemas import CameraIntrinsicsModel

                mesh_hits_by_fi: dict[int, dict[str, float]] = {}
                mesh_checked = 0
                mesh_contacts = 0
                for fi, bgr, dout in zip(kf_keys, kf_bgrs, depth_outs):
                    obj_mask_kf = kf_obj_masks.get(fi)
                    fr_opt = frames_by_idx.get(fi)
                    if obj_mask_kf is None or fr_opt is None:
                        continue
                    dmap = dout["depth_m"]
                    k_mat = np.asarray(dout["intrinsics_3x3"], dtype=np.float64)
                    dh_m, dw_m = dmap.shape[:2]
                    h_im, w_im = bgr.shape[:2]
                    sx, sy = float(dw_m) / float(max(w_im, 1)), float(dh_m) / float(max(h_im, 1))
                    intr_d = CameraIntrinsicsModel(
                        fx=max(float(k_mat[0, 0]) * sx, 10.0),
                        fy=max(float(k_mat[1, 1]) * sy, 10.0),
                        cx=float(k_mat[0, 2]) * sx,
                        cy=float(k_mat[1, 2]) * sy,
                        width=dw_m,
                        height=dh_m,
                        fov_horizontal_deg=70.0,
                    )
                    for side, hd in (("left", fr_opt.left_hand), ("right", fr_opt.right_hand)):
                        if not hd.detected or len(hd.landmarks_3d_cam_m) != 21:
                            continue
                        pts_c = np.asarray(hd.landmarks_3d_cam_m, dtype=np.float64)
                        if len(hd.landmarks_2d_px) == 21:
                            z_ratios = []
                            for j_i in (0, 5, 9, 13, 17):
                                px_u = round(hd.landmarks_2d_px[j_i][0] * sx)
                                px_v = round(hd.landmarks_2d_px[j_i][1] * sy)
                                if 0 <= px_u < dw_m and 0 <= px_v < dh_m:
                                    zm = float(dmap[px_v, px_u])
                                    zh = float(pts_c[j_i, 2])
                                    if np.isfinite(zm) and 0.15 <= zm <= 1.8 and zh > 0.08:
                                        z_ratios.append(zm / zh)
                            if z_ratios:
                                pts_c = pts_c * float(np.clip(np.median(z_ratios), 0.55, 1.45))
                        cres = compute_3d_hand_mesh_contact_distance_m(pts_c, dmap, obj_mask_kf, intr_d)
                        mesh_checked += 1
                        cp = float(cres["contact_prob"])
                        if cp >= 0.45:
                            mesh_contacts += 1
                            mesh_hits_by_fi.setdefault(fi, {})[side] = cp
                            if float(cres["min_distance_m"]) <= 0.065 and fr_opt.objects:
                                cur_ih = fr_opt.objects[0].in_hand
                                if cur_ih == "none":
                                    fr_opt.objects[0].in_hand = side  # type: ignore[assignment]
                                elif cur_ih != side:
                                    fr_opt.objects[0].in_hand = "both"
                if mesh_hits_by_fi:
                    metrics["_mesh_contact_probs"] = mesh_hits_by_fi
                metrics["mesh_3d_contact"] = {
                    "hand_keyframes_checked": mesh_checked,
                    "contact_keyframes": mesh_contacts,
                }

            if kf_normals:
                sorted_nkfs = sorted(kf_normals.keys())
                for fr in frames:
                    nearest = min(sorted_nkfs, key=lambda k: abs(k - fr.frame_idx))
                    fr.depth_surface_normal_mean = kf_normals[nearest]

            scale_prov.scale_source = (
                "calibrated_intrinsics_and_metric_depth"
                if scale_prov.is_calibrated_metric
                else "metric_depth_and_palm_prior"
            )
            scale_prov.depth_provenance = (
                "calibrated_stereo_imu"
                if scale_prov.is_calibrated_metric
                else "estimated_metric_monocular"
            )
            if len(med_depths) >= 4:
                md_arr = np.asarray(med_depths, dtype=np.float64)
                md_med = max(float(np.median(md_arr)), 0.1)
                rel_iqr_pct = float((np.percentile(md_arr, 75) - np.percentile(md_arr, 25)) / md_med * 100.0)
            else:
                rel_iqr_pct = 6.0
            if scale_prov.is_calibrated_metric:
                emp_unc = float(np.clip(2.0 + 0.15 * rel_iqr_pct, 1.5, 8.0))
            elif is_metric:
                emp_unc = float(np.clip(7.0 + 0.35 * rel_iqr_pct, 5.5, 25.0))
            else:
                emp_unc = float(np.clip(10.0 + 0.40 * rel_iqr_pct, 8.0, 30.0))
            scale_prov.scale_uncertainty_pct = round(emp_unc, 2)
            depth_metric_entry = {
                "backend_used": actual_backend,
                "is_monocular_metric_estimate": bool(is_metric),
                "is_calibrated_metric": bool(scale_prov.is_calibrated_metric),
                "keyframes": len(med_depths),
                "batch_size": depth_bs,
                "median_depth_mean": round(float(np.mean(med_depths)), 4) if med_depths else 0.0,
                "median_depth_iqr_pct": round(rel_iqr_pct, 2),
                "wall_s": round(time.perf_counter() - t0, 2),
            }
            metrics["metric_depth"] = depth_metric_entry
            if actual_backend == "depth_anything_v2_small_apache":
                metrics["depth_anything_v2_small"] = depth_metric_entry

        # 4. Legacy Local Apache-2.0 VLM Segment Captioning (SmolVLM2 / Qwen2.5-VL)
        if (not qwen_completed) and self.cfg.semantic.vlm_backend in (
            "smolvlm2_local",
            "qwen25_vl_local",
        ):
            t0 = time.perf_counter()
            vlm_runner: Any = LocalOpenSourceVLMAnnotator(
                model_id=self.cfg.semantic.model_id,
                device="cuda",
                mixed_precision=self.cfg.runtime.mixed_precision,
            )
            non_idle = [s for s in segments if s.verb != "idle"]
            step = max(1, len(non_idle) // 16)
            chosen = non_idle[::step][:16]
            mid_idxs = [(s.start_frame + s.end_frame) // 2 for s in chosen]
            seg_imgs = self._sample_video_frames_by_idx(
                video_path,
                mid_idxs,
                fps_ratio=fps_ratio,
            )
            captioned = 0
            sample_captions = []
            for seg, mfi in zip(chosen, mid_idxs):
                seg_bgr = seg_imgs.get(mfi)
                if seg_bgr is None:
                    continue
                cap_txt = vlm_runner.describe_segment_keyframes([seg_bgr], seg.verb)
                if cap_txt:
                    seg.semantic_description = cap_txt
                    seg.geometry_agreement_score = _verify_segment_against_geometry(
                        seg, frames_by_idx
                    )
                    captioned += 1
                    if len(sample_captions) < 5:
                        sample_captions.append(cap_txt)
            language.vlm_backend = self.cfg.semantic.vlm_backend
            language.model_id = self.cfg.semantic.model_id
            metrics["local_vlm"] = {
                "model_id": self.cfg.semantic.model_id,
                "segments_captioned": captioned,
                "sample_captions": sample_captions,
                "wall_s": round(time.perf_counter() - t0, 2),
            }

        if constrained_vram:
            clear_gpu_model_cache()
        return metrics

    def run_video(
        self,
        video_path: Path,
        output_dir: Path,
        *,
        episode_id: str | None = None,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Run all stages end-to-end on the COMPLETE video (frame 0..N-1)."""
        t_start = time.perf_counter()
        v_path = Path(video_path)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ep_id = episode_id or v_path.stem

        cal_path = (
            Path(self.cfg.geometry.calibration_yaml)
            if self.cfg.geometry.calibration_yaml
            else None
        )
        reader = VideoStreamReader(
            v_path,
            calibration_yaml=cal_path,
            estimate_distortion=self.cfg.geometry.estimate_distortion,
            target_fps=self.cfg.runtime.target_fps,
            normalize_fps_cfr=self.cfg.runtime.normalize_fps_cfr,
            use_nvdec=self.cfg.runtime.use_nvdec,
        )
        fps_ratio = float(reader.source_fps) / max(float(reader.processing_fps), 1e-6)
        if self.cfg.runtime.normalize_fps_cfr and abs(reader.source_fps - reader.processing_fps) > 1e-3:
            expected_total = max(1, round(float(reader.probe["duration_s"]) * float(reader.processing_fps)))
        else:
            expected_total = int(reader.probe["nb_frames"])
        dt_s = 1.0 / max(float(reader.processing_fps), 1.0)
        fps_tag = f"fps{reader.processing_fps:.3f}"

        stage_timings: dict[str, float] = {}
        t1 = time.perf_counter()
        cached = (
            self._load_stage1_cache(reader.sha256, expected_total, target_fps_tag=fps_tag, video_path=v_path)
            if use_cache
            else None
        )
        cache_hit = cached is not None
        gloved_filled = 0
        slam_metrics: dict[str, Any] = {"backend": "opencv_essential_vo", "pose_graph_applied": False}
        hand_backend_used = self.cfg.perception.hand_backend

        if cached is not None:
            frames, scale_prov, sparse_pts, _cmeta = cached
            hand_backend_used = str(_cmeta.get("hand_backend_used", hand_backend_used))
            slam_metrics = dict(_cmeta.get("slam_metrics") or slam_metrics)
        else:
            use_egohand = self.cfg.perception.hand_backend == "egohand_soma_apache"
            use_rtmw = self.cfg.perception.hand_backend == "rtmw_133_apache"
            egohand_tracker: Any | None = None
            if use_egohand:
                from src.egoannotate.perception_hands_egohand import EgoHandSOMAHandTracker

                ego_sc = next(
                    (c for c in (v_path.with_suffix(".egohand.npz"), v_path.parent / f"{v_path.stem}_egohand.npz") if c.exists()),
                    None,
                )
                egohand_tracker = EgoHandSOMAHandTracker(
                    self.cfg.perception,
                    reader.intrinsics,
                    self.cfg.geometry.assumed_palm_width_m,
                    device=self.cfg.runtime.device,
                    sidecar_npz=ego_sc,
                    calibration_json=self.cfg.geometry.calibration_json,
                )
                hand_backend_used = egohand_tracker.backend_used
            rtmw_tracker: RTMWWholeBodyHandTracker | None = (
                RTMWWholeBodyHandTracker(
                    self.cfg.perception,
                    reader.intrinsics,
                    self.cfg.geometry.assumed_palm_width_m,
                    device=self.cfg.runtime.device,
                )
                if use_rtmw
                else None
            )
            if rtmw_tracker is not None:
                hand_backend_used = rtmw_tracker.backend_used
            hand_tracker = (
                None
                if (use_rtmw or use_egohand)
                else MediaPipeHandTracker(
                    self.cfg.perception,
                    reader.intrinsics,
                    self.cfg.geometry.assumed_palm_width_m,
                )
            )
            body_tracker = (
                None
                if use_rtmw
                else (
                    MediaPipeUpperBodyTracker()
                    if self.cfg.perception.enable_upper_body
                    else None
                )
            )
            obj_tracker = OpenCVManipulatedObjectTracker(reader.intrinsics)
            vo = MonocularWorldVO(self.cfg.geometry, reader.intrinsics)

            frames = []
            seen: set[int] = set()
            prev_l: np.ndarray | None = None
            prev_r: np.ndarray | None = None
            prev_objs: dict[int, np.ndarray] = {}

            try:
                for chunk in reader.iter_chunks(
                    chunk_size=self.cfg.runtime.chunk_size_frames,
                    overlap=self.cfg.runtime.chunk_overlap_frames,
                ):
                    for fi, ts, fr in zip(chunk.frame_indices, chunk.timestamps_s, chunk.frames):
                        if fi in seen:
                            continue
                        seen.add(fi)
                        sharp, luma = compute_frame_image_quality(fr)
                        from src.egoannotate.geometry_world import build_dynamic_hand_mask
                        dyn_mask = build_dynamic_hand_mask((int(fr.shape[0]), int(fr.shape[1])), frames[-1].left_hand, frames[-1].right_hand) if frames else None
                        cam_pose = vo.step(fr, fi, chunk.chunk_id, dt_s, dynamic_mask=dyn_mask)
                        if egohand_tracker is not None:
                            lh, rh = egohand_tracker.process_frame(fr, ts)
                            body = (
                                body_tracker.process_frame(fr)
                                if (
                                    body_tracker is not None
                                    and fi % self.cfg.perception.body_sample_stride == 0
                                )
                                else None
                            )
                        elif rtmw_tracker is not None:
                            lh, rh, body = rtmw_tracker.process_frame(fr, ts)
                        else:
                            assert hand_tracker is not None
                            lh, rh = hand_tracker.process_frame(fr, ts)
                            body = (
                                body_tracker.process_frame(fr)
                                if (
                                    body_tracker is not None
                                    and fi % self.cfg.perception.body_sample_stride == 0
                                )
                                else None
                            )
                        objs = obj_tracker.process_frame(fr, fi, lh, rh)
                        prev_l = register_hand_and_objects_to_world(cam_pose, lh, prev_l, dt_s)
                        prev_r = register_hand_and_objects_to_world(cam_pose, rh, prev_r, dt_s)
                        register_objects_to_world(cam_pose, objs, prev_objs, dt_s)

                        kwargs: dict[str, Any] = {
                            "frame_idx": fi,
                            "timestamp_s": round(ts, 6),
                            "sharpness_laplacian": round(sharp, 3),
                            "mean_luma": round(luma, 3),
                            "camera_pose": cam_pose,
                            "left_hand": lh,
                            "right_hand": rh,
                            "objects": objs,
                        }
                        if body is not None:
                            kwargs["upper_body"] = body
                        frames.append(FrameAnnotation(**kwargs))
                        if len(frames) % 1000 == 0:
                            elapsed_s1 = max(time.perf_counter() - t1, 1e-3)
                            print(
                                f"[{ep_id}] Stage 1: {len(frames)}/{expected_total} frames "
                                f"({len(frames) / elapsed_s1:.1f} fps, hand={hand_backend_used})",
                                flush=True,
                            )
            finally:
                if egohand_tracker is not None:
                    egohand_tracker.close()
                if rtmw_tracker is not None:
                    rtmw_tracker.close()
                if hand_tracker is not None:
                    hand_tracker.close()
                if body_tracker is not None:
                    body_tracker.close()

            from src.egoannotate.perception_hands import stabilize_hand_chirality_tracks
            stabilize_hand_chirality_tracks(frames, img_width=reader.intrinsics.width, img_height=reader.intrinsics.height, dt_s=dt_s)
            gloved_filled = interpolate_gloved_hand_dropouts(frames, max_gap_frames=18)
            stabilize_hand_chirality_tracks(frames, img_width=reader.intrinsics.width, img_height=reader.intrinsics.height, dt_s=dt_s)
            scale_prov = vo.build_scale_provenance(
                reader.intrinsics,
                self.cfg.geometry.depth_backend,
            )
            from src.egoannotate.slam_gpu import LoopClosureEdge, run_gpu_metric_slam_or_pgo
            lc_edges = [LoopClosureEdge(src_frame=s_i, dst_frame=d_i, rel_pos_world_m=rel_p) for s_i, d_i, rel_p in getattr(vo, "loop_closure_edges", [])]
            vipe_sc = next((c for c in (v_path.with_suffix(".vipe.npz"), v_path.parent / f"{v_path.stem}_vipe.npz") if c.exists()), None)
            slam_metrics = run_gpu_metric_slam_or_pgo(frames, scale_prov, lc_edges, requested_backend=str(self.cfg.geometry.vo_backend), dt_s=dt_s, vipe_pose_sidecar=vipe_sc, video_path=v_path)
            if self.cfg.geometry.metric_depth_path:
                fuse_metric_depth_stream(
                    frames,
                    scale_prov,
                    Path(self.cfg.geometry.metric_depth_path),
                    has_calibrated_intrinsics=bool(self.cfg.geometry.calibration_yaml),
                    img_width=reader.intrinsics.width,
                    img_height=reader.intrinsics.height,
                )
            if self.cfg.geometry.imu_path:
                apply_hardware_imu_gravity_alignment(
                    frames,
                    scale_prov,
                    Path(self.cfg.geometry.imu_path),
                )
            sparse_pts = vo.sparse_world_points[:500]
            if use_cache and os.environ.get("EGOANNOTATE_SKIP_STAGE1_CACHE", "0") != "1":
                cp = self._stage1_cache_path(reader.sha256, target_fps_tag=fps_tag, video_path=v_path)
                cp.write_text(
                    json.dumps(
                        {
                            "video_sha256": reader.sha256,
                            "stage1_config_sig": self._stage1_config_sig(v_path),
                            "hand_backend_used": hand_backend_used,
                            "slam_metrics": slam_metrics,
                            "video_path": str(v_path),
                            "total_frames": len(frames),
                            "scale_provenance": scale_prov.model_dump(),
                            "sparse_world_points": sparse_pts,
                            "frames": [f.model_dump() for f in frames],
                        }
                    ),
                    encoding="utf-8",
                )
                try:
                    max_cache_bytes = int(os.environ.get("EGOANNOTATE_MAX_CACHE_MB", "2048")) * 1024 * 1024
                    cache_files = sorted(
                        cp.parent.glob("stage1_*.json"),
                        key=lambda pf: pf.stat().st_mtime,
                    )
                    total_c = sum(pf.stat().st_size for pf in cache_files)
                    while total_c > max_cache_bytes and len(cache_files) > 1:
                        victim = cache_files.pop(0)
                        if victim == cp:
                            continue
                        total_c -= victim.stat().st_size
                        victim.unlink(missing_ok=True)
                except OSError:
                    pass
        stage_timings["stage1_perception_geometry_s"] = round(time.perf_counter() - t1, 3)
        print(f"[{ep_id}] Stage 1 done: {len(frames)} frames in {stage_timings['stage1_perception_geometry_s']}s (hand={hand_backend_used})", flush=True)

        # Stage 2: Gaze, Tactile, Behavior, Semantics, GPU Enrichment, Canonical Contracts & Quality
        t2 = time.perf_counter()
        enrich_frames_with_gaze(frames)
        populate_rgb_tactile_proxies(frames, self.cfg.tactile)
        ext_tactile_info: dict[str, Any] | None = None
        if self.cfg.tactile.external_tactile_path:
            ext_tactile_info = ingest_external_tactile_stream(
                frames,
                Path(self.cfg.tactile.external_tactile_path),
            )

        grasps = extract_grasp_events(frames, self.cfg.behavior)
        segments = segment_atomic_actions(frames, grasps, self.cfg.behavior)
        language = annotate_semantics_grounded(frames, segments, self.cfg.semantic)
        scene_graph = build_scene_graph_and_affordances(frames, grasps, sparse_pts)

        t_gpu = time.perf_counter()
        gpu_metrics = self._run_gpu_enrichment(
            v_path,
            frames,
            segments,
            language,
            scale_prov,
            fps_ratio=fps_ratio,
            intrinsics=reader.intrinsics,
        )
        stage_timings["stage2b_gpu_enrichment_s"] = round(time.perf_counter() - t_gpu, 3)

        if self.cfg.geometry.depth_provenance != "auto":
            scale_prov.depth_provenance = self.cfg.geometry.depth_provenance
        elif scale_prov.is_calibrated_metric:
            scale_prov.depth_provenance = "calibrated_stereo_imu"

        from src.egoannotate.mask_propagation import compute_velocity_coherent_contacts
        vel_coherent_contacts = compute_velocity_coherent_contacts(frames)
        if ext_tactile_info is None:
            populate_rgb_tactile_proxies(frames, self.cfg.tactile)
        mesh_hits = gpu_metrics.pop("_mesh_contact_probs", None)
        if isinstance(mesh_hits, dict) and mesh_hits:
            hit_kfs = sorted(int(k) for k in mesh_hits)
            for fr_ann in frames:
                nearest = min(hit_kfs, key=lambda k: abs(k - fr_ann.frame_idx))
                if abs(nearest - fr_ann.frame_idx) <= 10:
                    side_map = mesh_hits.get(nearest) or {}
                    if "left" in side_map and fr_ann.left_hand.detected:
                        fr_ann.tactile_left.contact_prob = round(max(float(fr_ann.tactile_left.contact_prob), float(side_map["left"])), 4)
                    if "right" in side_map and fr_ann.right_hand.detected:
                        fr_ann.tactile_right.contact_prob = round(max(float(fr_ann.tactile_right.contact_prob), float(side_map["right"])), 4)
        if vel_coherent_contacts > 0:
            compute_velocity_coherent_contacts(frames)
        grasps = extract_grasp_events(frames, self.cfg.behavior)
        if grasps:
            for seg in segments:
                overlapping = [
                    g for g in grasps
                    if g.release_frame >= seg.start_frame and g.onset_frame <= seg.end_frame
                ]
                if overlapping:
                    seg.grasp_type = getattr(overlapping[0], 'feix_taxonomy', 'unknown')
        scene_graph = build_scene_graph_and_affordances(frames, grasps, sparse_pts)
        contact_counts = annotate_contact_and_tactile_events(frames)
        populate_canonical_delta_actions(frames)
        segments = enforce_gap_free_hierarchical_segments(frames, segments, language)

        quality = score_episode_quality(frames, segments, scale_prov, self.cfg.quality)
        stage_timings["stage2_behavior_tactile_quality_s"] = round(time.perf_counter() - t2, 3)

        # Stage 3: Vectorized Batched GPU/CPU Multi-Embodiment Retargeting
        t3 = time.perf_counter()
        retargeted = retarget_all_configured_embodiments(frames, segments, self.cfg.retargeting)
        retargeting_summary = {name: traj.metrics for name, traj in retargeted.items()}
        stage_timings["stage3_retargeting_s"] = round(time.perf_counter() - t3, 3)

        backends_cfg = {
            "hand_pose": self.cfg.perception.hand_backend,
            "vo_slam": self.cfg.geometry.vo_backend,
            "depth": self.cfg.geometry.depth_backend,
            "object_detector": self.cfg.perception.detector_backend,
            "object_segmenter": self.cfg.perception.segmenter_backend,
            "vlm": self.cfg.semantic.vlm_backend,
        }
        backends_exec = {
            "hand_pose": hand_backend_used,
            "vo_slam": str(slam_metrics.get("backend", "opencv_essential_vo")),
            "depth": (
                gpu_metrics.get("metric_depth", {}).get("backend_used")
                or ("hardware_metric_depth" if self.cfg.geometry.metric_depth_path else "none")
            ),
            "object_detector": (
                "grounding_dino_apache" if "grounding_dino" in gpu_metrics else "opencv_motion_roi"
            ),
            "object_segmenter": (
                "sam21_apache" if (gpu_metrics.get("sam21", {}).get("available") or ("grounding_dino" in gpu_metrics and int(gpu_metrics["grounding_dino"].get("total_detections", 0)) == 0)) else "opencv_roi_mask"
            ),
            "vlm": language.vlm_backend,
        }
        degradations: list[dict[str, str]] = []
        for stage_k, cfg_v in backends_cfg.items():
            exec_v = str(backends_exec.get(stage_k, ""))
            if str(cfg_v) not in ("", "none", "auto", "disabled") and exec_v != str(cfg_v) and not (str(cfg_v) == "opencv_essential_vo" and exec_v == "opencv_essential_vo_pgo"):
                degradations.append({
                    "stage": stage_k,
                    "configured": str(cfg_v),
                    "executed": exec_v,
                    "severity": "warn",
                    "reason": "backend_fallback_or_cpu_profile",
                })
        if hand_backend_used == "rtmw_133_apache":
            degradations.append({
                "stage": "commercial_ip_notice",
                "configured": "rtmw_133_apache",
                "executed": "rtmw_133_apache",
                "severity": "info",
                "reason": "mixed_training_data_cocktail14_use_gpu_prod_strict_clean_for_single_vendor_ip",
            })
        warn_degs = [d for d in degradations if d.get("severity") == "warn"]
        if bool(getattr(self.cfg.runtime, "fail_on_degradation", False)) and warn_degs:
            summary_deg = "; ".join(f"{d['stage']}:{d['configured']}->{d['executed']}" for d in warn_degs)
            raise RuntimeError(f"StrictNoFallbackViolation (--strict-no-fallback): {summary_deg}")
        video_meta = reader.build_metadata(processed_frames=len(frames))
        ir = EpisodeIR(
            schema_version="4.0.0",
            episode_id=ep_id,
            created_utc=datetime.now(timezone.utc).isoformat(),
            profile_used=self.cfg.runtime.profile,
            device_used=self.cfg.runtime.device,
            video=video_meta,
            scale_provenance=scale_prov,
            frames=frames,
            grasp_events=grasps,
            segments=segments,
            language=language,
            scene_graph=scene_graph,
            quality=quality,
            retargeting_summary=retargeting_summary,
            provenance={
                "stage1_cache_hit": cache_hit,
                "hand_backend_used": hand_backend_used,
                "backends_configured": backends_cfg,
                "backends_executed": backends_exec,
                "degradations": degradations,
                "gloved_hand_dropouts_filled": gloved_filled,
                "contact_events": contact_counts,
                "velocity_coherent_contacts": vel_coherent_contacts,
                "depth_provenance": scale_prov.depth_provenance,
                "external_tactile": ext_tactile_info,
                "stage_timings_s": stage_timings,
                "gpu_enrichment": gpu_metrics,
            },
        )

        # Stage 4: Gate-compliant annotations/retargeting -> Exports -> Robot Replay -> Synchronized Reports
        t4 = time.perf_counter()
        t4a = time.perf_counter()
        prepared_gate = (
            prepare_annotations_and_retargeting(ir, out_dir)
            if self.cfg.export.emit_gate_artifacts
            else None
        )
        stage_timings["stage4a_gate_prep_s"] = round(time.perf_counter() - t4a, 3)

        t4b = time.perf_counter()
        export_summary = export_all_formats(ir, retargeted, v_path, out_dir, self.cfg)
        stage_timings["stage4b_format_exports_s"] = round(time.perf_counter() - t4b, 3)

        t4c = time.perf_counter()
        if self.cfg.export.export_robot_replay:
            export_summary["robot_replay"] = export_robot_controller_bundle(ir, retargeted, out_dir, self.cfg)
        stage_timings["stage4c_robot_replay_s"] = round(time.perf_counter() - t4c, 3)

        # Gate final episode quality verdict on privacy & physics replay (G01-clean assignment)
        base_perception_verdict = str(ir.quality.verdict)
        priv_pass_ok = bool(
            ir.privacy_audit.get("privacy_pass", True)
            and int(ir.privacy_audit.get("verified_unblurred_faces", 0)) == 0
        )
        replay_ok = bool(
            export_summary.get("robot_replay", {}).get("sim_replay_ready", False)
            if self.cfg.export.export_robot_replay
            else True
        )
        gated_verdict: Any = base_perception_verdict
        if not priv_pass_ok:
            gated_verdict = "QUARANTINE"
            if "privacy_gate_failed" not in ir.quality.flags:
                ir.quality.flags.append("privacy_gate_failed")
        elif not replay_ok:
            if base_perception_verdict == "PASS":
                gated_verdict = "WARN"
            if "physics_replay_not_ready" not in ir.quality.flags:
                ir.quality.flags.append("physics_replay_not_ready")
        ir.quality.verdict = gated_verdict

        t4d = time.perf_counter()
        if prepared_gate is not None and "lerobot_v3" in export_summary:
            consent_p = (
                Path(self.cfg.privacy.consent_manifest_path)
                if self.cfg.privacy.consent_manifest_path
                else None
            )
            export_summary["gate_artifacts"] = finalize_gate_reports_and_deliverables(
                ir=ir,
                prepared=prepared_gate,
                src_video=v_path,
                out_dir=out_dir,
                lerobot_summary=export_summary["lerobot_v3"],
                cfg=self.cfg,
                consent_manifest_path=consent_p,
            )
        stage_timings["stage4d_gate_deliverables_s"] = round(time.perf_counter() - t4d, 3)
        stage_timings["stage4_export_s"] = round(time.perf_counter() - t4, 3)
        stage_timings["total_wall_s"] = round(time.perf_counter() - t_start, 3)
        print(f"[{ep_id}] Timings: S1={stage_timings['stage1_perception_geometry_s']}s S2b_GPU={stage_timings['stage2b_gpu_enrichment_s']}s S3_IK={stage_timings['stage3_retargeting_s']}s S4_Export={stage_timings['stage4_export_s']}s Total={stage_timings['total_wall_s']}s", flush=True)

        run_report = {
            "episode_id": ep_id,
            "schema_version": ir.schema_version,
            "video": video_meta.model_dump(),
            "depth_provenance": scale_prov.depth_provenance,
            "hand_backend_used": hand_backend_used,
            "backends_configured": ir.provenance.get("backends_configured", {}),
            "backends_executed": ir.provenance.get("backends_executed", {}),
            "gloved_hand_dropouts_filled": gloved_filled,
            "hand_stats": {
                "left_valid_ratio": round(float(np.mean([1.0 if f.left_hand.detected else 0.0 for f in frames])) if frames else 0.0, 4),
                "right_valid_ratio": round(float(np.mean([1.0 if f.right_hand.detected else 0.0 for f in frames])) if frames else 0.0, 4),
                "any_hand_valid_ratio": round(float(np.mean([1.0 if (f.left_hand.detected or f.right_hand.detected) else 0.0 for f in frames])) if frames else 0.0, 4),
                "bimanual_valid_ratio": round(float(np.mean([1.0 if (f.left_hand.detected and f.right_hand.detected) else 0.0 for f in frames])) if frames else 0.0, 4),
                "gloved_dropouts_interpolated": int(gloved_filled),
                "interpolated_hand_frame_ratio": round(float(gloved_filled) / max(len(frames) * 2, 1), 4),
            },
            "contact_events": contact_counts,
            "contact_event_units": {
                "grasp_onset": "events",
                "release": "events",
                "sustained_contact": "hand_frames",
                "tool_workpiece_contact": "hand_frames",
                "sustained_contact_ratio_of_valid_hand_frames": round(
                    float(contact_counts.get("sustained_contact", 0))
                    / max(sum((1 if f.left_hand.detected else 0) + (1 if f.right_hand.detected else 0) for f in frames), 1),
                    4,
                ),
            },
            "language": {
                "task_goal": language.task_goal,
                "environment_tag": language.environment_tag,
                "domain_taxonomy": language.domain_taxonomy,
                "subtasks_count": len(language.subtasks),
                "segments_count": len(segments),
                "discovered_objects": language.discovered_objects,
                "vlm_captioned_segments": gpu_metrics.get("local_vlm", {}).get("segments_captioned", 0),
                "total_non_idle_segments": sum(1 for s in segments if s.verb != "idle"),
            },
            "robot_replay": {
                "vla_training_ready": bool(
                    priv_pass_ok
                    and ir.quality.dimensions.hand_visibility >= 0.25
                    and replay_ok
                ),
                "sim_replay_ready": export_summary.get("robot_replay", {}).get("sim_replay_ready", False),
                "all_embodiments_sim_replay_ready": export_summary.get("robot_replay", {}).get("all_embodiments_sim_replay_ready", False),
                "sim_replay_passed_embodiments": export_summary.get("robot_replay", {}).get("sim_replay_passed_embodiments", []),
                "sim_replay_failed_embodiments": export_summary.get("robot_replay", {}).get("sim_replay_failed_embodiments", []),
                "hardware_replay_ready": export_summary.get("robot_replay", {}).get("hardware_replay_ready", False),
                "replay_blockers": export_summary.get("robot_replay", {}).get("replay_blockers", []),
                "certificate_path": export_summary.get("robot_replay", {}).get("certificate_path"),
            },
            "quality": {
                "robot_readiness_score": ir.quality.robot_readiness_score,
                "verdict": ir.quality.verdict,
                "base_perception_verdict": base_perception_verdict,
                "flags": quality.flags,
                "dimensions": quality.dimensions.model_dump(),
            },
            "retargeting": retargeting_summary,
            "exports": export_summary,
            "privacy_audit": ir.privacy_audit,
            "consent_audit": {
                "consent_manifest_configured": bool(self.cfg.privacy.consent_manifest_path),
                "consent_manifest_path": self.cfg.privacy.consent_manifest_path,
                "status": (
                    export_summary.get("gate_artifacts", {}).get("consent_status")
                    or ("manifest_provided" if self.cfg.privacy.consent_manifest_path else "unconfigured_external_required")
                ),
            },
            "timings_s": stage_timings,
            "degradations": degradations,
            "slam_refinement": slam_metrics,
            "gpu_enrichment": gpu_metrics,
        }
        (out_dir / "run_report.json").write_text(json.dumps(run_report, indent=2), encoding="utf-8")
        return run_report
