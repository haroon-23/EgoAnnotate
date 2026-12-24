"""DA3METRIC conversion contract (CPU, fake network) and monocular non-metric lock."""

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from src.egoannotate import gpu_backends_v4 as gb4
from src.egoannotate.config import load_config
from src.egoannotate.geometry_world import MonocularWorldVO
from src.egoannotate.video_io import estimate_camera_intrinsics

W, H, PW, PH = 1920, 1080, 504, 280  # DA3 processing size for 1080p (long side 504, multiple of 14)
FX, FY, Z = 1400.0, 1410.0, 0.75


def _install_fake(monkeypatch, sky=None, load_error=None):
    canonical = Z * 300.0 / (0.5 * (FX * PW / W + FY * PH / H))

    class Fake:
        @classmethod
        def from_pretrained(cls, _model_id):
            if load_error:
                raise load_error
            return cls()

        def to(self, _device):
            return self

        def eval(self):
            return self

        def inference(self, images):
            n = len(images)
            s = None if sky is None else np.repeat(sky[None], n, axis=0)
            return types.SimpleNamespace(depth=np.full((n, PH, PW), canonical, np.float32), sky=s)

    api = types.ModuleType("depth_anything_3.api")
    api.DepthAnything3 = Fake
    monkeypatch.setitem(sys.modules, "depth_anything_3", types.ModuleType("depth_anything_3"))
    monkeypatch.setitem(sys.modules, "depth_anything_3.api", api)
    monkeypatch.setattr(gb4, "_cache_enabled", lambda: False)


def _run(k, size=(W, H), n=1):
    runner = gb4.DA3MetricLargeGPU(device="cpu")
    runner.calibrated_k = k
    return runner.infer_batch([np.zeros((size[1], size[0], 3), np.uint8)] * n, batch_size=2)


def test_calibrated_depth_scales_full_frame_and_stays_non_metric(monkeypatch):
    _install_fake(monkeypatch)
    outs = _run((FX, FY, W / 2, H / 2, W, H), n=3)
    assert len(outs) == 3
    for o in outs:
        assert o["is_metric"] is False
        assert o["depth_m"].shape == (H, W)
        np.testing.assert_allclose(o["depth_m"], Z, rtol=1e-5)


def test_calibration_at_other_resolution_is_rescaled(monkeypatch):
    _install_fake(monkeypatch)
    out = _run((FX * 2, FY * 2, W, H, W * 2, H * 2))[0]
    assert out["is_metric"] is False
    np.testing.assert_allclose(out["depth_m"], Z, rtol=1e-5)


def test_uncalibrated_is_never_metric(monkeypatch):
    _install_fake(monkeypatch)
    assert _run(None)[0]["is_metric"] is False


@pytest.mark.parametrize("depth_backend", ["da3_metric_large_apache", "depth_anything_v2_small_apache", "none"])
def test_calibrated_yaml_alone_cannot_set_is_metric_on_monocular(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    depth_backend: str,
) -> None:
    _install_fake(monkeypatch)
    cal_yaml = tmp_path / "cam_calibrated.yaml"
    cal_yaml.write_text(
        f"fx: {FX}\nfy: {FY}\ncx: {W / 2}\ncy: {H / 2}\ndist_coeffs: [0.0, 0.0, 0.0, 0.0, 0.0]\n",
        encoding="utf-8",
    )
    intr = estimate_camera_intrinsics(W, H, sample_frames=None, calibration_yaml=cal_yaml)
    assert intr.source == "calibrated_yaml"

    # 1. DA3 runner with calibrated_k stays strictly non-metric
    da3_out = _run((intr.fx, intr.fy, intr.cx, intr.cy, W, H))[0]
    assert da3_out["is_metric"] is False

    # 2. MonocularWorldVO scale provenance with calibrated_yaml stays strictly non-metric
    cfg = load_config(profile="cpu_smoke")
    vo = MonocularWorldVO(cfg.geometry, intr)
    prov = vo.build_scale_provenance(intr, depth_backend)
    assert prov.is_calibrated_metric is False
    assert prov.scale_source != "calibrated_intrinsics_and_metric_depth"


def test_aspect_mismatch_raises(monkeypatch):
    _install_fake(monkeypatch)
    with pytest.raises(ValueError, match="aspect"):
        _run((FX, FY, 720.0, 540.0, 1440, 1080))


def test_sky_is_excluded(monkeypatch):
    sky = np.zeros((PH, PW), dtype=bool)
    sky[: PH // 2] = True
    _install_fake(monkeypatch, sky=sky)
    out = _run((FX, FY, W / 2, H / 2, W, H))[0]
    assert not out["valid_mask"][: H // 3].any()
    assert out["valid_mask"][-H // 3 :].all()


@pytest.mark.parametrize("err", [OSError("no weights"), RuntimeError("CUDA OOM")])
def test_load_failure_is_loud(monkeypatch, err):
    _install_fake(monkeypatch, load_error=err)
    with pytest.raises(RuntimeError, match="DA3 metric depth unavailable"):
        gb4.DA3MetricLargeGPU(device="cpu")


def test_missing_package_is_loud(monkeypatch):
    monkeypatch.setitem(sys.modules, "depth_anything_3.api", None)
    monkeypatch.setattr(gb4, "_cache_enabled", lambda: False)
    with pytest.raises(RuntimeError, match="DA3 metric depth unavailable"):
        gb4.DA3MetricLargeGPU(device="cpu")
