"""Clean top-level Python API for embedding EgoAnnotate v3 inside customer robotics pipelines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.egoannotate.config import PipelineConfig, load_config
from src.egoannotate.observability import (
    export_interactive_3d_viewer_html,
    generate_html_qa_report,
    render_full_qa_overlay_video,
)
from src.egoannotate.pipeline_v3 import EgoAnnotateV3Pipeline
from src.egoannotate.policy_train_v3 import run_policy_training_smoke
from src.egoannotate.replay_controller import replay_episode_zero_shot
from src.egoannotate.schemas import EpisodeIR


def annotate_video(
    video_path: str | Path,
    output_dir: str | Path,
    *,
    profile: str = "auto",
    config_path: str | Path | None = None,
    external_tactile_path: str | Path | None = None,
    calibration_yaml: str | Path | None = None,
    metric_depth_path: str | Path | None = None,
    imu_path: str | Path | None = None,
    consent_manifest_path: str | Path | None = None,
    episode_id: str | None = None,
    generate_qa_artifacts: bool = True,
) -> dict[str, Any]:
    """Run EgoAnnotate v3 end-to-end on a complete video and optionally render QA HTML, 3D viewer & overlay."""
    overrides: dict[str, Any] = {}
    if external_tactile_path is not None:
        overrides.setdefault("tactile", {})["external_tactile_path"] = str(external_tactile_path)
    if calibration_yaml is not None:
        overrides.setdefault("geometry", {})["calibration_yaml"] = str(calibration_yaml)
    if metric_depth_path is not None:
        overrides.setdefault("geometry", {})["metric_depth_path"] = str(metric_depth_path)
    if imu_path is not None:
        overrides.setdefault("geometry", {})["imu_path"] = str(imu_path)
    if consent_manifest_path is not None:
        overrides.setdefault("privacy", {})["consent_manifest_path"] = str(consent_manifest_path)

    cfg: PipelineConfig = load_config(
        config_path=Path(config_path) if config_path else None,
        profile=profile,
        overrides=overrides or None,
    )
    qa_enabled_in_profile = any(
        bool(getattr(cfg.export, flag, False))
        for flag in (
            "render_qa_overlay",
            "export_3d_viewer",
            "generate_html_report",
            "export_robot_replay",
        )
    )
    if generate_qa_artifacts and qa_enabled_in_profile and "parquet_json" not in cfg.export.formats:
        raise ValueError(
            "QA artifact export requested (profile QA flag enabled), "
            "but 'parquet_json' is not in cfg.export.formats; "
            "add 'parquet_json' to export.formats or disable profile QA flags / pass --no-qa."
        )

    pipe = EgoAnnotateV3Pipeline(cfg=cfg)
    out_p = Path(output_dir)
    report = pipe.run_video(Path(video_path), out_p, episode_id=episode_id)

    if generate_qa_artifacts:
        if not qa_enabled_in_profile:
            report["qa_artifacts"] = {"skipped": "qa_disabled_in_profile"}
        else:
            report["qa_artifacts"] = export_qa_artifacts(
                out_p,
                render_overlay=cfg.export.render_qa_overlay,
                privacy_cfg=cfg.privacy,
            )
        run_report_path = out_p / "run_report.json"
        if run_report_path.exists():
            persisted = json.loads(run_report_path.read_text(encoding="utf-8"))
            if isinstance(persisted, dict):
                persisted["qa_artifacts"] = report["qa_artifacts"]
                run_report_path.write_text(json.dumps(persisted, indent=2), encoding="utf-8")
    return report


def export_qa_artifacts(run_dir: str | Path, *, render_overlay: bool = True, privacy_cfg: Any | None = None) -> dict[str, Any]:
    """Generate qa_report.html, interactive offline viewer_3d.html, and full-video qa_overlay.mp4 from a run directory."""
    r_dir = Path(run_dir)
    ir_path = r_dir / "parquet_json" / "episode_ir.json"
    if not ir_path.exists():
        raise FileNotFoundError(f"Episode IR not found: {ir_path}")
    ir = EpisodeIR.model_validate_json(ir_path.read_text(encoding="utf-8"))

    out: dict[str, Any] = {}
    qa_html = generate_html_qa_report(ir, r_dir / "qa_report.html")
    out["qa_report_html"] = str(qa_html)
    viewer_html = export_interactive_3d_viewer_html(ir, r_dir / "viewer_3d.html")
    out["viewer_3d_html"] = str(viewer_html)

    sanitized_mp4 = r_dir / "lerobot_v3" / "videos" / "observation.images.ego" / "chunk-000" / "file-000.mp4"
    if render_overlay and sanitized_mp4.exists():
        out["overlay"] = render_full_qa_overlay_video(ir, sanitized_mp4, r_dir / "qa_overlay.mp4", privacy_cfg=privacy_cfg)
    return out


def verify_policy_training(lerobot_dir: str | Path, epochs: int = 6) -> dict[str, Any]:
    """Run CPU PyTorch policy-training smoke check over an exported LeRobot v3 directory."""
    return run_policy_training_smoke(Path(lerobot_dir), epochs=epochs)


def validate_robot_replay(
    run_dir: str | Path,
    *,
    embodiment: str = "franka_panda",
    control_hz: float = 100.0,
    live_object_xyz: tuple[float, float, float] | None = None,
    live_object_rpy_deg: tuple[float, float, float] | None = None,
    allow_uncalibrated_sim: bool = False,
    export_npz: str | Path | None = None,
) -> dict[str, Any]:
    """Validate 240 Hz PyBullet physics & optional live object-pose zero-shot warp on an episode."""
    return replay_episode_zero_shot(
        Path(run_dir),
        embodiment=embodiment,
        control_hz=control_hz,
        live_object_xyz=live_object_xyz,
        live_object_rpy_deg=live_object_rpy_deg,
        allow_uncalibrated_sim=allow_uncalibrated_sim,
        export_npz=Path(export_npz) if export_npz is not None else None,
    )
