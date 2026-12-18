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


def test_stabilize_hand_chirality_prevents_dropout_and_midclip_swaps() -> None:
    from src.egoannotate.perception_hands import stabilize_hand_chirality_tracks
    from src.egoannotate.schemas import FrameAnnotation, HandState

    def _mk_hand(side: str, x_px: float, y_px: float) -> HandState:
        lm2 = [[x_px + (i % 5) * 2.0, y_px - (i // 5) * 4.0] for i in range(21)]
        lm3 = [[(x_px - 512.0) * 0.0008, (y_px - 288.0) * 0.0008, 0.45] for _ in range(21)]
        return HandState(
            handedness=side,  # type: ignore[arg-type]
            detected=True,
            confidence=0.9,
            visibility=1.0,
            landmarks_2d_px=lm2,
            landmarks_3d_cam_m=lm3,
            wrist_pos_cam_m=lm3[0],
        )

    f0 = FrameAnnotation(frame_idx=0, timestamp_s=0.0, left_hand=_mk_hand("left", 435.0, 440.0), right_hand=_mk_hand("right", 580.0, 240.0))
    # Frame 1: right hand drops out and left hand is misclassified as right
    f1 = FrameAnnotation(frame_idx=1, timestamp_s=1.0 / 30.0, left_hand=HandState(handedness="left"), right_hand=_mk_hand("right", 436.0, 438.0))
    # Frame 2: both hands visible but swapped
    f2 = FrameAnnotation(frame_idx=2, timestamp_s=2.0 / 30.0, left_hand=_mk_hand("left", 575.0, 245.0), right_hand=_mk_hand("right", 437.0, 439.0))
    frames = [f0, f1, f2]
    fixed = stabilize_hand_chirality_tracks(frames, img_width=1024, img_height=576)
    assert fixed == 2
    assert frames[1].left_hand.detected is True and frames[1].right_hand.detected is False
    assert abs(frames[1].left_hand.landmarks_2d_px[0][0] - 436.0) < 1.0
    assert abs(frames[2].left_hand.landmarks_2d_px[0][0] - 437.0) < 1.0
    assert abs(frames[2].right_hand.landmarks_2d_px[0][0] - 575.0) < 1.0


def test_s0_moge2_blocked_and_a2_world_frame_invariance() -> None:
    from scipy.spatial.transform import Rotation

    from src.egoannotate.geometry_world import register_hand_and_objects_to_world
    from src.egoannotate.perception_hands_egohand import _hand_state_from_cam3d
    from src.egoannotate.schemas import CameraWorldPose

    cfg = load_config(profile="gpu_v5_sota")
    assert cfg.geometry.depth_backend == "da3_metric_large_apache"
    with pytest.raises(CommercialLicenseError):
        PipelineConfig.model_validate({"geometry": {"depth_backend": "moge2_mit"}})

    # A2 frame-invariance test: rotating camera by R_delta while counter-rotating cam landmarks keeps world pose invariant
    intr = CameraIntrinsicsModel(fx=600.0, fy=600.0, cx=320.0, cy=180.0, width=640, height=360, fov_horizontal_deg=70.0)
    mp21_a = soma25_to_mp21_landmarks(_synthetic_soma25_hand(0.50))
    r_delta = Rotation.from_euler("xyz", [20.0, -35.0, 15.0], degrees=True).as_matrix()
    mp21_b = mp21_a @ r_delta  # R_delta^T @ p_a

    h_a = _hand_state_from_cam3d("right", mp21_a, intr, 0.95, None, 0.0)
    h_b = _hand_state_from_cam3d("right", mp21_b, intr, 0.95, None, 0.0)
    assert h_a.wrist_quat_xyzw_world == [0.0, 0.0, 0.0, 1.0]

    pose_a = CameraWorldPose(pos_world_m=[0.0, 0.0, 0.0], quat_xyzw_world=[0.0, 0.0, 0.0, 1.0], tracking_ok=True)
    pose_b = CameraWorldPose(pos_world_m=[0.0, 0.0, 0.0], quat_xyzw_world=Rotation.from_matrix(r_delta).as_quat().tolist(), tracking_ok=True)
    register_hand_and_objects_to_world(pose_a, h_a, None, 1.0 / 30.0)
    register_hand_and_objects_to_world(pose_b, h_b, None, 1.0 / 30.0)

    assert np.allclose(h_a.wrist_pos_world_m, h_b.wrist_pos_world_m, atol=1e-4)
    assert np.allclose(h_a.landmarks_3d_world_m, h_b.landmarks_3d_world_m, atol=1e-4)
    qa, qb = np.asarray(h_a.wrist_quat_xyzw_world), np.asarray(h_b.wrist_quat_xyzw_world)
    assert abs(float(np.dot(qa, qb))) > 0.9999
