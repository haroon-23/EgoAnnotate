"""Block A verification: universal media ingest, dynamic-masked VO, 3-frame ego-gravity, clean-IP ViPE & zero-bias perception."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.egoannotate.config import load_config
from src.egoannotate.geometry_world import (
    MonocularWorldVO,
    build_dynamic_hand_mask,
    compute_ego_gravity_frame_pose,
    estimate_worksurface_plane_z,
)
from src.egoannotate.mask_propagation import compute_velocity_coherent_contacts, select_adaptive_event_keyframes
from src.egoannotate.registry import CommercialLicenseError
from src.egoannotate.schemas import (
    CameraIntrinsicsModel,
    FrameAnnotation,
    HandState,
    ManipulatedObjectState,
)
from src.egoannotate.slam_gpu import assert_vipe_commercial_clean, load_vipe_pose_sidecar
from src.egoannotate.video_io import (
    normalize_frame_orientation_and_sdr,
    probe_gpu_video_decoders,
    probe_packet_pts_jitter,
    probe_video_ffprobe,
    split_long_video_lossless,
    undistort_frame_universal,
)


def test_a1_universal_packet_pts_hdr_fisheye_and_splitter(tmp_path: Path) -> None:
    vp = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30:duration=2.0",
         "-c:v", "libx264", "-g", "15", "-keyint_min", "15", "-sc_threshold", "0", "-pix_fmt", "yuv420p", str(vp)],
        check=True,
    )
    pr = probe_video_ffprobe(vp)
    assert pr["pix_fmt"] == "yuv420p" and pr["is_hdr"] is False
    pts = probe_packet_pts_jitter(vp)
    assert pts["available"] is True and pts["monotonic"] is True and pts["packet_count"] >= 50 and pts["max_jitter_s"] < 0.01
    img = np.full((120, 160, 3), 200, dtype=np.uint8)
    rot90 = normalize_frame_orientation_and_sdr(img, rotation_deg=90, is_hdr=True)
    assert rot90.shape == (160, 120, 3) and rot90.dtype == np.uint8
    intr = CameraIntrinsicsModel(width=160, height=120, fx=110.0, fy=110.0, cx=80.0, cy=60.0, dist_coeffs=[-0.12, 0.02, 0.0, 0.0], fov_horizontal_deg=120.0, lens_type="fisheye")
    und = undistort_frame_universal(img, intr)
    assert und.shape == img.shape
    assert isinstance(probe_gpu_video_decoders()["ffmpeg_cuda_nvdec"], bool)
    parts = split_long_video_lossless(vp, tmp_path / "parts", max_segment_s=1.0)
    assert len(parts) >= 2


def test_a2_dynamic_hand_masked_vo_3frame_and_worksurface() -> None:
    intr = CameraIntrinsicsModel(width=320, height=240, fx=260.0, fy=260.0, cx=160.0, cy=120.0, fov_horizontal_deg=65.0)
    cfg = load_config(profile="cpu_smoke").geometry
    vo = MonocularWorldVO(cfg, intr)
    rng = np.random.default_rng(7)
    bg = rng.integers(30, 220, size=(240, 320, 3), dtype=np.uint8)
    lh = HandState(handedness="left", detected=True, landmarks_2d_px=[[120.0, 120.0], [200.0, 190.0]], wrist_pos_cam_m=[0.1, 0.0, 0.4], wrist_pos_world_m=[0.4, -0.1, 0.0])
    dmask = build_dynamic_hand_mask(bg.shape[:2], lh, None)
    assert dmask is not None and int(np.count_nonzero(dmask)) > 0
    # Stationary background with a huge moving foreground square inside the masked hand box
    p0 = vo.step(bg, 0, 0, 1 / 30.0)
    f1 = bg.copy(); cv2.rectangle(f1, (110, 110), (210, 200), (255, 0, 0), -1)
    p1 = vo.step(f1, 1, 0, 1 / 30.0, dynamic_mask=dmask)
    assert p0.tracking_ok and p1.tracking_ok and float(np.linalg.norm(p1.pos_world_m)) < 0.02
    frames3 = compute_ego_gravity_frame_pose(p1, lh)
    assert len(frames3["ego_gravity_frame_m"]) == 3
    z_plane = estimate_worksurface_plane_z([[0.3, 0.0, 0.02 + 0.005 * i] for i in range(25)])
    assert z_plane is not None and 0.0 <= z_plane <= 0.15


def test_a3_vipe_commercial_firewall_and_sidecar(tmp_path: Path) -> None:
    assert assert_vipe_commercial_clean("da3_metric_large_apache") == "da3_metric_large_apache"
    with pytest.raises(CommercialLicenseError):
        assert_vipe_commercial_clean("unik3d")
    with pytest.raises(CommercialLicenseError):
        assert_vipe_commercial_clean("moge2_mit")
    poses = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], 5, axis=0)
    poses[:, 0, 3] = np.linspace(0.0, 0.4, 5)
    npz_p = tmp_path / "vipe_poses.npz"
    np.savez(npz_p, data=poses)
    frames = [FrameAnnotation(frame_idx=i, timestamp_s=i / 30.0) for i in range(5)]
    res = load_vipe_pose_sidecar(frames, npz_p)
    assert res["backend"] == "vipe_apache" and res["frames_fused"] == 5 and abs(frames[-1].camera_pose.pos_world_m[0] - 0.4) < 1e-4


def test_a4_zero_bias_prompts_event_keyframes_and_velocity_contact() -> None:
    cfg = load_config(profile="gpu_prod")
    for biased in ("sewing machine", "welding torch", "trowel", "concrete roller"):
        assert biased not in cfg.perception.open_vocab_prompts
    frames = []
    for i in range(60):
        vel = [0.6, 0.0, 0.0] if 20 <= i <= 26 else [0.0, 0.0, 0.0]
        ap = 0.02 if 20 <= i <= 26 else 0.09
        frames.append(FrameAnnotation(
            frame_idx=i, timestamp_s=i / 30.0,
            right_hand=HandState(handedness="right", detected=True, wrist_pos_world_m=[0.3, 0.0, 0.3], wrist_vel_world_mps=vel, gripper_aperture_m=ap),
            objects=[ManipulatedObjectState(track_id=1, label="tool", score=0.9, bbox_xyxy=[10, 10, 50, 50], pos_world_m=[0.34, 0.0, 0.3], vel_world_mps=vel)],
        ))
    kfs = select_adaptive_event_keyframes(frames, base_stride=30, max_keyframes=25)
    assert any(19 <= k <= 27 for k in kfs)
    hits = compute_velocity_coherent_contacts(frames)
    assert hits >= 5 and frames[22].tactile_right.contact_prob >= 0.80


def test_a5_license_audit_includes_vipe_with_url() -> None:
    lic = json.loads(subprocess.check_output([sys.executable, "-m", "src.egoannotate.cli", "audit-licenses"], text=True))
    by_name = {b["name"]: b for b in lic["backends"]}
    assert "vipe_apache" in by_name and by_name["vipe_apache"]["license_url"].startswith("https://")
    assert all(str(b.get("license_url", "")).startswith("https://") for b in lic["backends"])
