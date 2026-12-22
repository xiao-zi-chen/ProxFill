import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from run_ucn import corrupt
from proxfill.corruption import build_shape_bank
from classical import make_variants


def test_manifest_alignment():
    groups = json.loads((ROOT / "experiments/splits.json").read_text(encoding="utf-8"))
    for name, n in (("arid10", 120), ("ocid200", 200), ("osd", 111)):
        assert len({r["path"] for r in groups[name]}) == n == len(groups[name])
    assert all(r["path"].startswith("ARID10/") for r in groups["arid10"])
    assert all(r["path"].startswith(("ARID20/", "YCB10/")) for r in groups["ocid200"])


def test_only_newly_removed_points_are_zeroed():
    arr = np.ones((3, 48, 64), dtype=np.float32)
    arr[:, 1, 1] = [9, 8, 0]
    source = np.ones_like(arr[2])
    source[3:9, 3:9] = 0
    bank = build_shape_bank([source])
    identical, _ = corrupt(arr, bank, 820, None, 0, 12)
    np.testing.assert_equal(arr, identical)
    altered, mask = corrupt(arr, bank, 820, None, .2, 12)
    assert mask.any() and not mask[1, 1]
    np.testing.assert_equal(altered[:, mask], 0)
    np.testing.assert_equal(altered[:, ~mask], arr[:, ~mask])


def test_classical_variants_share_the_same_target_gate():
    y, x = np.indices((48, 64))
    a = np.stack([(x - 32) / 60, (y - 24) / 60, np.ones_like(x)]).astype(np.float32)
    bgr = np.zeros((48, 64, 3), dtype=np.uint8)
    a[:, 10:36, 20:46] = 0
    samples, info = make_variants(bgr, a)
    assert 0 < info["gated_fill"] < info["invalid"]
    for name in ("nearest_ray", "telea_gate", "rgb_guided_gate"):
        np.testing.assert_equal(samples[name][2] > 0, samples["proxfill"][2] > 0)
