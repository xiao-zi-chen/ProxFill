"""Recompute the four-pair material and geometry check on the original ClearGrasp files."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

DIR = Path(__file__).resolve().parents[1] / "evidence/controls"


def read_depth(path):
    import cv2
    data = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    if data is None:
        raise ValueError("An OpenCV build with OpenEXR support is required")
    if data.ndim == 3:
        for c in (1, 2):
            np.testing.assert_equal(data[:, :, 0], data[:, :, c])
        data = data[:, :, 0]
    return np.where(np.isfinite(data) & (data > 0), data, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="ClearGrasp data/sample_dataset/real-val/d435")
    args = parser.parse_args()
    meta = json.loads((DIR / "transparent_inputs.json").read_text(encoding="utf-8"))
    expected = json.loads((DIR / "verified_material_pairs.json").read_text(encoding="utf-8"))
    for name, sha in meta["file_sha256"].items():
        if hashlib.sha256((args.folder / name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Input file changed: {name}")
    # Only decode the exact, hash-checked EXRs of the specified upstream revision.
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    from inputs import prepare
    from proxfill import proxfill
    from proxfill.corruption import apply_sensor_missing
    bank, _, _ = prepare("ocid200", "arid10")
    cam = meta["camera"]
    for ref in expected["rows"]:
        frame = ref["frame"]
        transparent = read_depth(args.folder / (frame + "-transparent-depth-img.exr"))
        opaque = read_depth(args.folder / (frame + "-opaque-depth-img.exr"))
        valid = opaque > 0
        real = valid & (transparent == 0)
        fraction = real.sum() / valid.sum()
        synthetic = apply_sensor_missing(opaque, bank, fraction,
                                          np.random.default_rng(20260831 + int(frame)),
                                          tries_per_shape=1200)
        generated = valid & (synthetic <= 0)
        with Image.open(args.folder / (frame + "-mask.png")) as im:
            obj = np.asarray(im) != 0
        if obj.ndim == 3:
            obj = obj[:, :, 0]
        yy, xx = np.indices(transparent.shape, dtype=np.float32)
        xyz = np.stack([(xx - cam["cx"]) * transparent / cam["fx"],
                        (yy - cam["cy"]) * transparent / cam["fy"], transparent])
        filled = proxfill(xyz, 8)[2]
        target = obj & real
        scores = {}
        for label, region in (("whole", valid), ("object", valid & obj), ("outside", valid & ~obj)):
            scores["observed_" + label] = real[region].mean()
            scores["generated_" + label] = generated[region].mean()
        scores.update(eligible_fraction=(filled[target] > 0).mean(),
                      zero_mae_m=opaque[target].astype(float).mean(),
                      prox_mae_m=np.abs(filled[target].astype(float) - opaque[target]).mean())
        for key, value in scores.items():
            np.testing.assert_allclose(value, ref[key], atol=1e-9, rtol=0, err_msg=frame + " " + key)
        print(f"{frame}  observed {scores['observed_object']:.2%}  generated {scores['generated_object']:.2%}")
    print("PASS: all four real-validation pairs")


if __name__ == "__main__":
    main()
