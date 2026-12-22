"""Regression tests for fail-fast QA export guard and run_report.json persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from src.egoannotate import api


def _install_fake_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    init_calls: list[dict[str, Any]] = []
    run_calls: list[dict[str, Any]] = []
    qa_calls: list[dict[str, Any]] = []

    class _FakePipeline:
        def __init__(self, cfg: Any) -> None:
            self.cfg = cfg
            init_calls.append({"cfg": cfg})

        def run_video(
            self,
            video_path: Path,
            output_dir: Path,
            episode_id: str | None = None,
        ) -> dict[str, Any]:
            output_dir.mkdir(parents=True, exist_ok=True)
            report = {
                "video": str(video_path),
                "output_dir": str(output_dir),
                "episode_id": episode_id or "ep_test",
            }
            (output_dir / "run_report.json").write_text(
                json.dumps(report, indent=2),
                encoding="utf-8",
            )
            run_calls.append({"video_path": video_path, "output_dir": output_dir})
            return report

    def _fake_export_qa(
        run_dir: str | Path,
        *,
        render_overlay: bool = True,
        privacy_cfg: Any | None = None,
    ) -> dict[str, Any]:
        qa_calls.append(
            {
                "run_dir": Path(run_dir),
                "render_overlay": render_overlay,
                "privacy_cfg": privacy_cfg,
            }
        )
        return {"qa_report_html": str(Path(run_dir) / "qa_report.html")}

    monkeypatch.setattr(api, "EgoAnnotateV3Pipeline", _FakePipeline)
    monkeypatch.setattr(api, "export_qa_artifacts", _fake_export_qa)
    return init_calls, run_calls, qa_calls


def test_v5_sota_skips_qa_cleanly_and_persists_skip_to_run_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    init_calls, run_calls, qa_calls = _install_fake_pipeline(monkeypatch)
    out_dir = tmp_path / "out_v5"
    report = api.annotate_video(
        tmp_path / "clip.mp4",
        out_dir,
        profile="gpu_v5_sota",
        episode_id="v5_clip0",
        generate_qa_artifacts=True,
    )
    assert len(init_calls) == 1
    assert len(run_calls) == 1
    assert qa_calls == []
    assert report["qa_artifacts"] == {"skipped": "qa_disabled_in_profile"}

    persisted = json.loads((out_dir / "run_report.json").read_text(encoding="utf-8"))
    assert persisted["qa_artifacts"] == {"skipped": "qa_disabled_in_profile"}


@pytest.mark.parametrize(
    "qa_flag",
    [
        "render_qa_overlay",
        "export_3d_viewer",
        "generate_html_report",
        "export_robot_replay",
    ],
)
def test_qa_enabled_without_parquet_json_fails_fast_before_pipeline_runs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    qa_flag: str,
) -> None:
    init_calls, run_calls, qa_calls = _install_fake_pipeline(monkeypatch)
    v5_cfg = yaml.safe_load(Path("configs/profiles/gpu_v5_sota.yaml").read_text(encoding="utf-8"))
    v5_cfg["export"]["formats"] = ["lerobot_v3"]
    v5_cfg["export"][qa_flag] = True
    bad_cfg_path = tmp_path / f"bad_{qa_flag}.yaml"
    bad_cfg_path.write_text(yaml.safe_dump(v5_cfg), encoding="utf-8")

    with pytest.raises(ValueError, match="parquet_json"):
        api.annotate_video(
            tmp_path / "clip.mp4",
            tmp_path / f"out_{qa_flag}",
            config_path=bad_cfg_path,
            generate_qa_artifacts=True,
        )
    assert init_calls == []
    assert run_calls == []
    assert qa_calls == []


def test_t4_strict_clean_runs_qa_export_and_persists_to_run_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    init_calls, run_calls, qa_calls = _install_fake_pipeline(monkeypatch)
    out_dir = tmp_path / "out_t4"
    report = api.annotate_video(
        tmp_path / "clip.mp4",
        out_dir,
        profile="gpu_t4_strict_clean",
        episode_id="t4_clip0",
        generate_qa_artifacts=True,
    )
    assert len(init_calls) == 1
    assert len(run_calls) == 1
    assert len(qa_calls) == 1
    assert qa_calls[0]["run_dir"] == out_dir
    assert qa_calls[0]["render_overlay"] is True
    assert report["qa_artifacts"]["qa_report_html"] == str(out_dir / "qa_report.html")

    persisted = json.loads((out_dir / "run_report.json").read_text(encoding="utf-8"))
    assert persisted["qa_artifacts"] == report["qa_artifacts"]


def test_no_qa_flag_skips_even_when_profile_qa_enabled_without_parquet_json(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    init_calls, run_calls, qa_calls = _install_fake_pipeline(monkeypatch)
    v5_cfg = yaml.safe_load(Path("configs/profiles/gpu_v5_sota.yaml").read_text(encoding="utf-8"))
    v5_cfg["export"]["formats"] = ["lerobot_v3"]
    v5_cfg["export"]["render_qa_overlay"] = True
    cfg_path = tmp_path / "no_qa_ok.yaml"
    cfg_path.write_text(yaml.safe_dump(v5_cfg), encoding="utf-8")

    out_dir = tmp_path / "out_no_qa"
    report = api.annotate_video(
        tmp_path / "clip.mp4",
        out_dir,
        config_path=cfg_path,
        generate_qa_artifacts=False,
    )
    assert len(init_calls) == 1
    assert len(run_calls) == 1
    assert qa_calls == []
    assert "qa_artifacts" not in report
    persisted = json.loads((out_dir / "run_report.json").read_text(encoding="utf-8"))
    assert "qa_artifacts" not in persisted


def test_export_qa_artifacts_raises_loudly_when_ir_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Episode IR not found"):
        api.export_qa_artifacts(tmp_path)
