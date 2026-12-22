"""Physical proof: real weights against a tape-measured flat, textured target filling the image centre.

DA3_REAL_DIR holds shots.json: [{"image": "a.png", "distance_m": 0.50, "fx": .., "fy": .., "cx": .., "cy": ..}, ...]
Images must be undistorted and match the calibration. Skipped unless DA3_REAL_DIR is set.
"""

import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = os.environ.get("DA3_REAL_DIR")
pytestmark = pytest.mark.skipif(not ROOT, reason="set DA3_REAL_DIR to run on a GPU with real weights")


def test_real_distance_within_10_percent():
    from src.egoannotate.gpu_backends_v4 import DA3MetricLargeGPU

    shots = json.loads((Path(ROOT) / "shots.json").read_text())
    assert len({s["distance_m"] for s in shots}) >= 3, "need at least three distances"
    runner = DA3MetricLargeGPU(device="cuda")
    errors = {}
    for s in shots:
        img = cv2.imread(str(Path(ROOT) / s["image"]))
        assert img is not None, s["image"]
        h, w = img.shape[:2]
        runner.calibrated_k = (s["fx"], s["fy"], s["cx"], s["cy"], w, h)
        depth = runner.infer_batch([img])[0]["depth_m"]
        centre = depth[2 * h // 5 : 3 * h // 5, 2 * w // 5 : 3 * w // 5]
        errors[s["image"]] = float(np.median(centre)) / s["distance_m"] - 1.0
    print(errors)
    assert max(abs(e) for e in errors.values()) <= 0.10, errors
