"""Unit tests for EgoAnnotate v5.0 SOTA upgrades (EgoHand+SOMA-X, ViPE-Long, export tiers, privacy)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.egoannotate.config import PipelineConfig, apply_export_tier, load_config
from src.egoannotate.perception_hands_egohand import (
    EgoHandSOMAHandTracker,
    compute_3d_hand_mesh_contact_distance_m,
    evaluate_hand_3d_qc,
    load_calibrated_intrinsics_json,
    soma25_to_mp21_landmarks,
)
from src.egoannotate.privacy_v3 import _detect_head_boxes_grounding_dino
from src.egoannotate.registry import CommercialLicenseError
from src.egoannotate.schemas import CameraIntrinsicsModel


def _synthetic_soma25_hand(z_m: float = 0.45) -> np.ndarray:
    pts = np.zeros((25, 3), dtype=np.float64)
    pts[0] = [0.0, 0.0, z_m]
    # Thumb 1..4
    for i in range(1, 5):
        pts[i] = [-0.02 - 0.01 * i, -0.015 * i, z_m]
    # 4 fingers (metacarpal + 4 joints each)
    for fi, x_off in enumerate((-0.04, -0.013, 0.013, 0.04)):
        base = 5 + fi * 5
        pts[base] = [x_off * 0.6, -0.04, z_m]
        for j in range(1, 5):
            pts[base + j] = [x_off, -0.08 - 0.02 * (j - 1), z_m]
    return pts


def test_v5_sota_profile_and_firewall() -> None:
    cfg = load_config(profile="gpu_v5_sota")
    assert cfg.runtime.profile == "gpu_v5_sota"
    assert cfg.perception.hand_backend == "egohand_soma_apache"
    assert cfg.perception.max_num_hands == 4
    assert cfg.geometry.vo_backend == "vipe_apache"
    assert cfg.privacy.enable_gpu_head_blur is False
    assert cfg.privacy.enable_ocr_blur is False
    assert cfg.export.render_qa_overlay is False

    with pytest.raises(CommercialLicenseError):
        PipelineConfig.model_validate({"geometry": {"depth_backend": "unik3d_vitl"}})


def test_export_tier_train_only_disables_heavy_renders() -> None:
    cfg = PipelineConfig()
    apply_export_tier(cfg, "train_only")
    assert cfg.export.formats == ["lerobot_v3"]
    assert cfg.export.render_qa_overlay is False
    assert cfg.export.export_3d_viewer is False
    assert cfg.export.generate_html_report is False
    assert cfg.export.export_robot_replay is False
    assert cfg.export.generate_dataset_card is True


def test_soma25_to_mp21_and_3d_qc() -> None:
    intr = CameraIntrinsicsModel(fx=600.0, fy=600.0, cx=320.0, cy=180.0, width=640, height=360, fov_horizontal_deg=70.0)
    soma25 = _synthetic_soma25_hand(0.45)
    mp21 = soma25_to_mp21_landmarks(soma25)
    assert mp21.shape == (21, 3)
    assert np.allclose(mp21[0], soma25[0])
    assert np.allclose(mp21[5], soma25[6])
    assert np.allclose(mp21[17], soma25[21])

    qc = evaluate_hand_3d_qc(mp21, intrinsics=intr)
    assert qc["qc_passed"] is True
    assert 0.44 <= qc["wrist_depth_m"] <= 0.46

    bad = mp21.copy()
    bad[:, 2] = 4.5
    assert evaluate_hand_3d_qc(bad, intrinsics=intr)["qc_passed"] is False


def test_egohand_sidecar_fusion_and_calibration_json(tmp_path: Path) -> None:
    cal_p = tmp_path / "intrinsics.json"
    cal_p.write_text(
        json.dumps({"fx": 620.0, "fy": 620.0, "cx": 640.0, "cy": 360.0, "width": 1280, "height": 720, "camera_model": "fisheye"}),
        encoding="utf-8",
    )
    cal = load_calibrated_intrinsics_json(cal_p)
    assert cal.camera_model == "fisheye" and cal.width == 1280

    sc_p = tmp_path / "clip.egohand.npz"
    r_hand = _synthetic_soma25_hand(0.42)
    l_hand = _synthetic_soma25_hand(0.48)
    np.savez(
        sc_p,
        left_joints_3d_cam_m=np.stack([l_hand, l_hand], axis=0),
        right_joints_3d_cam_m=np.stack([r_hand, r_hand], axis=0),
        left_confidence=np.array([0.95, 0.94]),
        right_confidence=np.array([0.97, 0.96]),
    )
    cfg = PipelineConfig()
    intr = CameraIntrinsicsModel(fx=620.0, fy=620.0, cx=640.0, cy=360.0, width=1280, height=720, fov_horizontal_deg=90.0)
    tracker = EgoHandSOMAHandTracker(cfg.perception, intr, device="cpu", sidecar_npz=sc_p, calibration_json=str(cal_p))
    assert tracker.backend_used == "egohand_soma_apache"
    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    lh, rh = tracker.process_frame(dummy, 0.0)
    tracker.close()
    assert lh.detected is True and rh.detected is True
    assert len(lh.landmarks_2d_px) == 21 and len(lh.landmarks_3d_cam_m) == 21
    assert len(rh.landmarks_2d_px) == 21 and len(rh.landmarks_3d_cam_m) == 21
    assert rh.gripper_aperture_m > 0.0 and rh.visibility > 0.9
    assert abs(rh.wrist_pos_cam_m[2] - 0.42) < 0.02
    assert tracker.qc_stats["passed"] == 2


def test_3d_hand_mesh_contact_distance_metric() -> None:
    intr = CameraIntrinsicsModel(fx=500.0, fy=500.0, cx=100.0, cy=100.0, width=200, height=200, fov_horizontal_deg=60.0)
    mp21 = soma25_to_mp21_landmarks(_synthetic_soma25_hand(0.50))
    depth_near = np.full((200, 200), 0.50, dtype=np.float32)
    mask = np.zeros((200, 200), dtype=bool)
    mask[50:120, 60:140] = True
    near_res = compute_3d_hand_mesh_contact_distance_m(mp21, depth_near, mask, intr)
    assert near_res["min_distance_m"] < 0.05
    assert near_res["contact_prob"] > 0.5

    depth_far = np.full((200, 200), 1.80, dtype=np.float32)
    far_res = compute_3d_hand_mesh_contact_distance_m(mp21, depth_far, mask, intr)
    assert far_res["min_distance_m"] > 1.0
    assert far_res["contact_prob"] < 0.05


def test_gpu_head_blur_grounding_dino_hook() -> None:
    class _FakeDino:
        def detect_batch(self, frames: list[np.ndarray], batch_size: int = 1) -> list[list[dict[str, object]]]:
            return [[{"bbox_xyxy": [40.0, 20.0, 120.0, 110.0], "label": "person head", "score": 0.85}]]

    dummy = np.zeros((360, 640, 3), dtype=np.uint8)
    boxes = _detect_head_boxes_grounding_dino(dummy, _FakeDino())
    assert boxes == [(40, 20, 120, 110)]
    class _HugeFakeDino:
        def detect_batch(self, frames: list[np.ndarray], batch_size: int = 1) -> list[list[dict[str, object]]]:
            return [[{"bbox_xyxy": [10.0, 10.0, 500.0, 320.0], "label": "human face", "score": 0.90}]]
    assert _detect_head_boxes_grounding_dino(dummy, _HugeFakeDino()) == []
