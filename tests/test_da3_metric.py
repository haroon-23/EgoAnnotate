"""DA3METRIC conversion contract (CPU, fake network). Proves the maths, not the weights: see tests/gpu."""

import sys
import types

import numpy as np
import pytest

from src.egoannotate import gpu_backends_v4 as gb4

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


def test_calibrated_depth_is_metric_and_full_frame(monkeypatch):
    _install_fake(monkeypatch)
    outs = _run((FX, FY, W / 2, H / 2, W, H), n=3)
    assert len(outs) == 3
    for o in outs:
        assert o["is_metric"] is True
        assert o["depth_m"].shape == (H, W)
        np.testing.assert_allclose(o["depth_m"], Z, rtol=1e-5)


def test_calibration_at_other_resolution_is_rescaled(monkeypatch):
    _install_fake(monkeypatch)
    out = _run((FX * 2, FY * 2, W, H, W * 2, H * 2))[0]
    np.testing.assert_allclose(out["depth_m"], Z, rtol=1e-5)


def test_uncalibrated_is_never_metric(monkeypatch):
    _install_fake(monkeypatch)
    assert _run(None)[0]["is_metric"] is False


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
